import io
import json
import queue
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import qrcode
import qrcode.image.svg

PHONE_PAGE = Path(__file__).parent / "page.html"
TEST_PAGE = Path(__file__).parent / "test.html"
AUDIO_FOLDER = Path(__file__).parent / "audio"
AUDIO_TYPES = {".wav": "audio/wav", ".m4a": "audio/mp4", ".mp3": "audio/mpeg"}
INITIAL_HISTORY = 30
KEPT_VOICE_CLIPS = 300

browser_audio = queue.Queue()
messages = []
voice_clips = {}
voice_engine = {"current": "off", "on_change": None}
cut_mode = {"current": "sentence", "on_change": None}
condition = threading.Condition()
address = {"url": ""}


def find_local_ip():
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.connect(("10.255.255.255", 1))
        return probe.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        probe.close()


def publish_message(item):
    with condition:
        item["id"] = len(messages)
        messages.append(item)
        condition.notify_all()
        return item["id"]


def publish_voice_clip(language, audio):
    with condition:
        number = len(voice_clips) and max(voice_clips) + 1
        voice_clips[number] = audio
        for old in [k for k in voice_clips if k < number - KEPT_VOICE_CLIPS]:
            del voice_clips[old]
    publish_message({"type": "voice", "language": language, "url": f"/voice/{number}.wav"})


def render_qr_page():
    buffer = io.BytesIO()
    qrcode.make(address["url"], image_factory=qrcode.image.svg.SvgPathImage, box_size=20).save(buffer)
    svg = buffer.getvalue().decode()
    return f"<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>QR</title><style>body{{margin:0;min-height:100vh;display:flex;flex-direction:column;align-items:center;justify-content:center;background:#fff;color:#111;font-family:-apple-system,system-ui,sans-serif;gap:24px}}svg{{width:min(70vh,80vw);height:auto}}p{{font-size:clamp(18px,3vw,32px);margin:0;text-align:center}}</style></head><body>{svg}<p>Tradução ao vivo · Traduction en direct</p><p>{address['url']}</p></body></html>".encode()


class RequestHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_body(self, body, content_type):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, data):
        self.send_body(json.dumps(data).encode(), "application/json")

    def do_GET(self):
        if self.path == "/events":
            self.stream_events()
        elif self.path == "/qr":
            self.send_body(render_qr_page(), "text/html; charset=utf-8")
        elif self.path == "/test":
            self.send_body(TEST_PAGE.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/voice-engine":
            self.send_json({"engine": voice_engine["current"]})
        elif self.path == "/cut-mode":
            self.send_json({"mode": cut_mode["current"]})
        elif self.path == "/files":
            names = sorted(f.name for f in AUDIO_FOLDER.iterdir() if f.suffix in AUDIO_TYPES) if AUDIO_FOLDER.is_dir() else []
            self.send_json(names)
        elif self.path.startswith("/file/"):
            self.send_audio_file(AUDIO_FOLDER / Path(self.path[6:]).name)
        elif self.path.startswith("/voice/"):
            number = self.path[7:].split(".")[0]
            audio = voice_clips.get(int(number) if number.isdigit() else -1)
            if audio is None:
                self.send_error(404)
            else:
                self.send_body(audio, "audio/wav")
        else:
            self.send_body(PHONE_PAGE.read_bytes(), "text/html; charset=utf-8")

    def send_audio_file(self, path):
        if not path.is_file() or path.suffix not in AUDIO_TYPES:
            self.send_error(404)
            return
        size = path.stat().st_size
        start, end = 0, size - 1
        byte_range = self.headers.get("Range", "")
        if byte_range.startswith("bytes="):
            first, _, last = byte_range[6:].split(",")[0].partition("-")
            start = int(first) if first else max(0, size - int(last))
            end = int(last) if first and last else size - 1
            end = min(end, size - 1)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", AUDIO_TYPES[path.suffix])
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        with path.open("rb") as file:
            file.seek(start)
            remaining = end - start + 1
            while remaining > 0:
                block = file.read(min(1 << 20, remaining))
                if not block:
                    break
                try:
                    self.wfile.write(block)
                except (BrokenPipeError, ConnectionResetError):
                    return
                remaining -= len(block)

    def do_POST(self):
        if self.path.startswith("/cut-mode?mode="):
            self.apply_setting(cut_mode)
            self.send_json({"mode": cut_mode["current"]})
            return
        if self.path.startswith("/voice-engine?name="):
            self.apply_setting(voice_engine)
            self.send_json({"engine": voice_engine["current"]})
            return
        if self.path != "/audio":
            self.send_error(404)
            return
        data = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        browser_audio.put(np.frombuffer(data, dtype=np.float32).copy())
        self.send_response(204)
        self.end_headers()

    def apply_setting(self, setting):
        setting["current"] = self.path.split("=", 1)[1]
        if setting["on_change"]:
            setting["on_change"](setting["current"])

    def stream_events(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        with condition:
            next_index = max(0, len(messages) - INITIAL_HISTORY)
        try:
            while True:
                with condition:
                    condition.wait_for(lambda: len(messages) > next_index, timeout=15)
                    new_items = messages[next_index:]
                    next_index = len(messages)
                if new_items:
                    for item in new_items:
                        self.wfile.write(f"data: {json.dumps(item, ensure_ascii=False)}\n\n".encode())
                else:
                    self.wfile.write(b": ping\n\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            return


def start_server(port):
    http_server = ThreadingHTTPServer(("0.0.0.0", port), RequestHandler)
    http_server.daemon_threads = True
    threading.Thread(target=http_server.serve_forever, daemon=True).start()
    address["url"] = f"http://{find_local_ip()}:{port}"
    qr = qrcode.QRCode(border=1)
    qr.add_data(address["url"])
    qr.print_ascii(invert=True)
    print(f"Page: {address['url']}   QR for the room screen: {address['url']}/qr", flush=True)
