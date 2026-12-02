import io
import queue
import re
import tempfile
import threading
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import soundfile
from mlx_audio.tts.utils import load_model

ENGINES = {
    "qwen3": "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit",
}
ENGINE_LANGUAGE = {
    "qwen3": {"fr": "french", "pt": "portuguese"},
}
REFERENCE_SECONDS = 8
REFERENCE_CANDIDATES = 3
INPUT_RATE = 16000
QWEN3_STREAM_INTERVAL = 0.4
NORMAL_BACKLOG = 1.5
MAX_BACKLOG = 4.0
MAX_SPEED = 1.2
MIN_SPEED = 0.85
STRETCH_WINDOW = 1024
STRETCH_SEARCH = 256
SEED = 7
SENTENCE_END_WAIT = 1.2
FR_PT_LENGTH_RATIO = 1.1
SLOWDOWN_MARGIN = 1.0
WORDS_WITHOUT_PERIOD = 30
SENTENCE_END = re.compile(r"[.!?…][»\"”)]*\s*$")

models = {}
settings = {"engine": "off"}
references = {"pt": None, "fr": None}
collecting = {"pt": np.zeros(0, dtype=np.float32), "fr": np.zeros(0, dtype=np.float32)}
candidates = {"pt": [], "fr": []}
quality_scorer = {}
speech_rate = {"letters_per_second": 14.0}
reference_file = Path(tempfile.gettempdir()) / "translation_reference.wav"
requests = queue.Queue()
ready = threading.Event()
playback_clock = {"end": 0.0, "language": None}


def start_voice_worker(on_audio):
    threading.Thread(target=run_voice_worker, args=(on_audio,), daemon=True).start()


def run_voice_worker(on_audio):
    for name, repo in ENGINES.items():
        models[name] = load_model(repo)
        warm_up_model(models[name], ENGINE_LANGUAGE[name]["fr"])
    ready.set()
    pending = None
    while True:
        try:
            request = requests.get(timeout=0.2 if pending else None)
        except queue.Empty:
            if time.time() - pending[6] >= SENTENCE_END_WAIT:
                speak_text(on_audio, *pending[:6])
                pending = None
            continue
        text, source, target, speech_end, first, target_seconds, arrival = request
        if pending and pending[2] == target:
            text = pending[0] + " " + text
            first = first or pending[4]
            target_seconds += pending[5]
        elif pending:
            speak_text(on_audio, *pending[:6])
        pending = None
        if not SENTENCE_END.search(text) and len(text.split()) < WORDS_WITHOUT_PERIOD:
            pending = (text, source, target, speech_end, first, target_seconds, arrival)
            continue
        if requests.qsize() > 6:
            continue
        speak_text(on_audio, text, source, target, speech_end, first, target_seconds)


def speak_text(on_audio, text, source, target, speech_end, first, target_seconds):
    if not re.search(r"\w", text):
        return
    try:
        backlog = max(0.0, playback_clock["end"] - time.time())
        speed = compute_speed(backlog)
        estimated = len(text) / speech_rate["letters_per_second"]
        if speed == 1.0 and backlog < SLOWDOWN_MARGIN and target_seconds > estimated:
            speed = max(MIN_SPEED, estimated / target_seconds)
        original_seconds = 0.0
        started = time.time()
        played_seconds = 0.0
        gaps = 0
        for index, (audio, rate) in enumerate(generate_speech(text, source, target)):
            queued = max(0.0, playback_clock["end"] - time.time())
            if index > 0 and queued <= 0:
                gaps += 1
            original_seconds += len(audio) / rate
            audio = stretch_audio(audio, speed)
            played_seconds += len(audio) / rate
            playback_clock["end"] = time.time() + queued + len(audio) / rate
            playback_clock["language"] = target
            on_audio(target, encode_wav(audio, rate))
            if first and index == 0:
                print(f"    voice {settings['engine']}: started {time.time() - speech_end:.1f}s after speech", flush=True)
        if original_seconds > 0.3:
            speech_rate["letters_per_second"] = 0.8 * speech_rate["letters_per_second"] + 0.2 * len(text) / original_seconds
        if played_seconds:
            print(f"    voice: {played_seconds:.1f}s of audio in {time.time() - started:.1f}s, speed {speed:.2f}x, gaps {gaps}", flush=True)
    except Exception as error:
        print(f"[voice failed: {error}]", flush=True)


def warm_up_model(model, language):
    noise = (np.random.default_rng(0).standard_normal(INPUT_RATE * 3) * 0.05).astype(np.float32)
    soundfile.write(reference_file, noise, INPUT_RATE)
    for _ in model.generate(text="Bonjour à tous.", ref_audio=str(reference_file), lang_code=language, stream=True, streaming_interval=QWEN3_STREAM_INTERVAL):
        pass


def is_voice_enabled():
    return settings["engine"] in models


def request_speech(text, source, target, speech_end, first, target_seconds):
    if is_voice_enabled():
        requests.put((text, source, target, speech_end, first, target_seconds, time.time()))


def score_audio_quality(audio):
    import torch
    from torchaudio.pipelines import SQUIM_OBJECTIVE

    if "model" not in quality_scorer:
        quality_scorer["model"] = SQUIM_OBJECTIVE.get_model()
    with torch.no_grad():
        return float(quality_scorer["model"](torch.from_numpy(audio).unsqueeze(0))[1])


def collect_reference(source, segment):
    if references[source] is not None:
        return
    size = REFERENCE_SECONDS * INPUT_RATE
    collecting[source] = np.concatenate([collecting[source], segment])
    if len(collecting[source]) < size:
        return
    window, collecting[source] = collecting[source][:size], np.zeros(0, dtype=np.float32)
    candidates[source].append((score_audio_quality(window), window))
    if len(candidates[source]) >= REFERENCE_CANDIDATES:
        best = max(candidates[source], key=lambda c: c[0])
        references[source] = best[1]
        print(f"    voice: reference recording chosen ({source}, score {best[0]:.2f})", flush=True)


def compute_speed(backlog):
    if backlog <= NORMAL_BACKLOG:
        return 1.0
    return min(MAX_SPEED, 1.0 + (MAX_SPEED - 1.0) * (backlog - NORMAL_BACKLOG) / (MAX_BACKLOG - NORMAL_BACKLOG))


def stretch_audio(audio, speed):
    if abs(speed - 1) < 0.01 or len(audio) < STRETCH_WINDOW * 3:
        return audio
    hop = STRETCH_WINDOW // 2
    window = np.hanning(STRETCH_WINDOW).astype(np.float32)
    output = np.zeros(int(len(audio) / speed) + STRETCH_WINDOW * 2, dtype=np.float32)
    weight = np.zeros_like(output)
    output[:STRETCH_WINDOW] += audio[:STRETCH_WINDOW] * window
    weight[:STRETCH_WINDOW] += window
    chosen = 0
    output_position = hop
    while True:
        target = int(output_position * speed)
        natural = audio[chosen + hop : chosen + hop + STRETCH_WINDOW]
        if target + STRETCH_SEARCH + STRETCH_WINDOW >= len(audio) or len(natural) < STRETCH_WINDOW or output_position + STRETCH_WINDOW > len(output):
            break
        start = max(0, target - STRETCH_SEARCH)
        region = audio[start : target + STRETCH_SEARCH + STRETCH_WINDOW]
        correlation = np.correlate(region, natural, mode="valid")
        energy = np.sqrt(np.convolve(region * region, np.ones(STRETCH_WINDOW, dtype=np.float32), mode="valid")) + 1e-6
        chosen = start + int(np.argmax(correlation / energy))
        output[output_position : output_position + STRETCH_WINDOW] += audio[chosen : chosen + STRETCH_WINDOW] * window
        weight[output_position : output_position + STRETCH_WINDOW] += window
        output_position += hop
    weight[weight < 1e-3] = 1.0
    stretched = (output / weight)[: output_position + hop]
    rest = audio[chosen + STRETCH_WINDOW :]
    if len(rest) < hop:
        return stretched[: output_position + hop]
    fade = np.linspace(0, 1, hop, dtype=np.float32)
    stretched[output_position:] = stretched[output_position:] * (1 - fade) + rest[:hop] * fade
    return np.concatenate([stretched, rest[hop:]])


def encode_wav(audio, rate):
    buffer = io.BytesIO()
    soundfile.write(buffer, audio, rate, format="WAV")
    return buffer.getvalue()


def generate_speech(text, source, target):
    engine = settings["engine"]
    if engine not in models or references[source] is None:
        return
    soundfile.write(reference_file, references[source], INPUT_RATE)
    mx.random.seed(SEED)
    for result in models[engine].generate(text=text, ref_audio=str(reference_file), lang_code=ENGINE_LANGUAGE[engine][target], stream=True, streaming_interval=QWEN3_STREAM_INTERVAL):
        yield np.array(result.audio, dtype=np.float32).reshape(-1), result.sample_rate
