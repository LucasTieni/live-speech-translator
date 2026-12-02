import argparse
import collections
import os
import queue
import subprocess
import threading
import time

import mlx.core as mx
import numpy as np
from mlx_whisper import transcribe
from mlx_whisper.audio import N_FRAMES, N_SAMPLES, load_audio, log_mel_spectrogram, pad_or_trim
from mlx_whisper.transcribe import ModelHolder

import server
import translator
import voice

WHISPER_REPO = "mlx-community/whisper-large-v3-turbo"
SAMPLE_RATE = 16000
FRAME_SIZE = 480
SILENCE_TO_CUT = 0.35
MIN_SPEECH = 0.6
MAX_SEGMENT = 5.0
PRE_SPEECH_FRAMES = 10
OTHER_LANGUAGE = {"pt": "fr", "fr": "pt"}

parser = argparse.ArgumentParser()
parser.add_argument("--file")
parser.add_argument("--microphone", type=int, nargs="?", const=-1)
parser.add_argument("--browser", action="store_true")
parser.add_argument("--port", type=int, default=8000)
parser.add_argument("--speed", type=float, default=1.0)
args = parser.parse_args()
if args.file is None and args.microphone is None and not args.browser:
    parser.error("use --file AUDIO, --microphone [DEVICE_NUMBER] or --browser")

subprocess.Popen(["caffeinate", "-dimsu", "-w", str(os.getpid())])

whisper = ModelHolder.get_model(WHISPER_REPO, mx.float16)
translator.load_translation_model()
server.voice_engine["on_change"] = lambda name: voice.settings.update(engine=name)
server.cut_mode["on_change"] = lambda name: translator.settings.update(cut_mode=name)
transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), path_or_hf_repo=WHISPER_REPO, language="pt")

segments = queue.Queue()


def detect_language(segment):
    mel = log_mel_spectrogram(segment, n_mels=whisper.dims.n_mels, padding=N_SAMPLES)
    mel = pad_or_trim(mel, N_FRAMES, axis=-2).astype(mx.float16)
    _, probabilities = whisper.detect_language(mel)
    return "pt" if probabilities.get("pt", 0) >= probabilities.get("fr", 0) else "fr"


def process_segments():
    history = {"pt": [], "fr": []}
    delays = []
    while True:
        item = segments.get()
        if item is None:
            break
        pieces = [item[0]]
        speech_end = item[1]
        finished = False
        while not segments.empty():
            following = segments.get_nowait()
            if following is None:
                finished = True
                break
            pieces.append(following[0])
            speech_end = following[1]
        segment = np.concatenate(pieces)
        source = detect_language(segment)
        if args.browser and source == voice.playback_clock["language"] and voice.playback_clock["end"] + 1.0 > speech_end - len(segment) / SAMPLE_RATE:
            print(f"[{source} | skipped: looks like the translation voice itself]", flush=True)
            if finished:
                break
            continue
        previous = history[source][-1][0] if history[source] else None
        text = translator.clean_text(transcribe(segment, path_or_hf_repo=WHISPER_REPO, language=source, condition_on_previous_text=False, initial_prompt=previous)["text"])
        if len(text) < 2:
            if finished:
                break
            continue
        voice.collect_reference(source, segment)
        parts = []
        for part in translator.stream_translation(text, source, history[source]):
            voice.request_speech(part, source, OTHER_LANGUAGE[source], speech_end, not parts, len(segment) / SAMPLE_RATE * len(part) / max(1, len(text) * voice.FR_PT_LENGTH_RATIO))
            parts.append(part)
        translation = " ".join(parts)
        history[source].append((text, translation))
        history[source] = history[source][-translator.HISTORY_SIZE :]
        server.publish_message({"source": source, source: text, OTHER_LANGUAGE[source]: translation})
        delay = time.time() - speech_end
        delays.append(delay)
        print(f"[{source} | text {delay:.1f}s] {text}\n    -> {' | '.join(parts)}\n", flush=True)
        if finished:
            break
    if delays:
        print(f"mean delay {np.mean(delays):.1f}s | p90 {np.percentile(delays, 90):.1f}s | max {max(delays):.1f}s", flush=True)


def read_file_frames(path, speed):
    audio = np.array(load_audio(path), dtype=np.float32)
    start = time.time()
    for i in range(len(audio) // FRAME_SIZE):
        wait = start + (i + 1) * FRAME_SIZE / SAMPLE_RATE / speed - time.time()
        if wait > 0:
            time.sleep(wait)
        yield audio[i * FRAME_SIZE : (i + 1) * FRAME_SIZE]


def read_microphone_frames(device):
    import sounddevice

    frames = queue.Queue()
    with sounddevice.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=FRAME_SIZE, device=None if device < 0 else device, callback=lambda data, *_: frames.put(data[:, 0].copy())):
        while True:
            yield frames.get()


def read_browser_frames():
    leftover = np.zeros(0, dtype=np.float32)
    while True:
        leftover = np.concatenate([leftover, server.browser_audio.get()])
        while len(leftover) >= FRAME_SIZE:
            yield leftover[:FRAME_SIZE]
            leftover = leftover[FRAME_SIZE:]


worker = threading.Thread(target=process_segments)
worker.start()
voice.start_voice_worker(server.publish_voice_clip)
voice.ready.wait()

try:
    server.start_server(args.port)
except OSError:
    print(f"Port {args.port} is already in use. The translator may already run in another terminal, or use --port 8001.", flush=True)
    os._exit(1)

if args.file:
    frames = read_file_frames(args.file, args.speed)
elif args.browser:
    print(f"YouTube test: open http://localhost:{args.port}/test in Chrome", flush=True)
    frames = read_browser_frames()
else:
    frames = read_microphone_frames(args.microphone)
energies = collections.deque(maxlen=1000)
before_speech = collections.deque(maxlen=PRE_SPEECH_FRAMES)
threshold = 0.005
current = []
speech = 0.0
silence = 0.0
try:
    for n, frame in enumerate(frames):
        energy = float(np.sqrt(np.mean(frame**2)))
        energies.append(energy)
        if n % 100 == 0:
            threshold = max(float(np.percentile(energies, 20)) * 3, 0.005)
        speaking = energy > threshold
        if not current and not speaking:
            before_speech.append(frame)
            continue
        if not current:
            current.extend(before_speech)
            before_speech.clear()
        current.append(frame)
        if speaking:
            speech += FRAME_SIZE / SAMPLE_RATE
            silence = 0.0
        else:
            silence += FRAME_SIZE / SAMPLE_RATE
        duration = len(current) * FRAME_SIZE / SAMPLE_RATE
        if (silence >= SILENCE_TO_CUT and speech >= MIN_SPEECH) or duration >= MAX_SEGMENT:
            segments.put((np.concatenate(current), time.time()))
            current, speech, silence = [], 0.0, 0.0
        elif silence >= SILENCE_TO_CUT:
            before_speech.extend(current[-PRE_SPEECH_FRAMES:])
            current, speech, silence = [], 0.0, 0.0
except KeyboardInterrupt:
    pass

if current and speech >= MIN_SPEECH:
    segments.put((np.concatenate(current), time.time()))
segments.put(None)
worker.join()
