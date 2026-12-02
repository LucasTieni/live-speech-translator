# Live speech translator

Live Portuguese and French speech translation that runs fully on one Mac with Apple Silicon. No cloud service and no API key are needed.

A speaker talks into the microphone. A few seconds later, people in the room read the translation on their phones and can also hear it as a voice.

## How it works

1. `live.py` reads the microphone and cuts the speech at short pauses.
2. Whisper (`whisper-large-v3-turbo`) turns each piece into text and detects the language.
3. A local Qwen model translates the text. It keeps the last few lines as context, so a sentence cut in half still reads well.
4. Qwen3-TTS reads the translation aloud. It copies the general tone of the speaker's voice from the first seconds of speech.
5. `server.py` sends text and voice to every phone on the same Wi-Fi. It also shows a QR code for a screen in the room.

All models run on the GPU of the Mac through [MLX](https://github.com/ml-explore/mlx).

## Requirements

- A Mac with Apple Silicon. It was built and measured on an M4 Max with 128 GB.
- Python 3.12.
- An audio input. A separate mixer channel with only the speaker's microphone gives the best result.
- Disk space for the models. They download on the first run, from about 10 GB to 30 GB depending on the translation model.

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

List the audio devices and find your input:

```bash
python -c "import sounddevice; print(sounddevice.query_devices())"
```

Start the translator with that device number:

```bash
python live.py --microphone 1
```

The terminal prints the address of the phone page and of the QR page. The voice starts turned off. Turn it on from the test page (`/test`) or with:

```bash
curl -X POST "http://localhost:8000/voice-engine?name=qwen3"
```

Other options:

| Option | Use |
|---|---|
| `--microphone N` | Live input from audio device N |
| `--file FILE` | Replay a recording in real time, for tests |
| `--browser` | Capture a YouTube video in Chrome from `/test` |
| `--port N` | Use another port (default 8000) |
| `--speed X` | Replay a `--file` faster or slower |

## Choosing the translation model

Set the model with the `TRANSLATOR_MODEL` environment variable:

```bash
TRANSLATOR_MODEL=mlx-community/Qwen3.6-35B-A3B-4bit python live.py --microphone 1
```

The default is `mlx-community/Qwen3.8-27B-8bit`. It translates well, but with the voice turned on the GPU cannot keep up, and the voice falls far behind.

I measured the models on the same 10-minute recording of a talk, replayed in real time with the voice on:

| Model | Text delay, mean / max | Voice delay, mean / max | Speech parts with gaps | Serious errors in 67 lines |
|---|---|---|---|---|
| Qwen3.8-27B-8bit | 7.1 s / 12.2 s | 30.6 s / 49.9 s | 41 of 44 | 2 |
| Qwen3-14B-4bit | 1.8 s / 3.3 s | 2.8 s / 12.8 s | 9 of 155 | 7 |
| Qwen3.6-35B-A3B-4bit | 1.1 s / 1.6 s | 1.4 s / 2.8 s | 2 of 155 | 3 |
| gemma-4-26b-a4b-it-4bit | not measured | not measured | not measured | 3 |

The quality column comes from one blind review by one person. Treat it as a rough guide. Qwen3.6-35B-A3B is a mixture-of-experts model. It uses only about 3B parameters per word, so it is fast and still close to the 27B in quality.

## Adapting the translation to your event

Put a `context.json` file next to `translator.py` to replace the default instruction. Every key is optional:

```json
{
  "event": "at a medical conference",
  "fixed_names": "Acme, Dr. Silva",
  "rules": {
    "pt": "Rules for French:\n- Use \"vous\" for the audience.",
    "fr": "Rules for Brazilian Portuguese:\n- Use \"vocês\" for the audience."
  },
  "target_language": {"pt": "French", "fr": "Brazilian Portuguese"},
  "instruction_template": "You are a live interpreter {event}. ...",
  "names_template": "Keep these names untranslated: {names}.\n"
}
```

`instruction_template` takes `{event}`, `{target}`, `{names}` and `{rules}`. You can write it in another language. In a small test with Portuguese speech, an instruction written in Portuguese made slightly fewer mistakes than the English one.

`context.json` is not part of the repository, so your own rules and names stay private.

## Security

The server has no login. Anyone on the same network can open the test page, change the voice settings and send audio to it. Use it only on a network you trust.

Do not put the server on the internet as it is. If people outside the room must follow, put a proxy in front of it that allows only `GET /`, `GET /events` and `GET /voice/<n>.wav`, and blocks everything else.

## Privacy

This repository holds only code. Recordings, voice samples and translation logs are not included, because they contain the voices and words of real people.

## License

MIT
