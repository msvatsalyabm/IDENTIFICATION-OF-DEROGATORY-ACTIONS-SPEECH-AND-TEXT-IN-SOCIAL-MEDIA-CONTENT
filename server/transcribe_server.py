"""Local helper: video/audio -> text using YOUR ffmpeg + faster-whisper (works offline).

Run:   python server/transcribe_server.py            (optional: --model base --port 8765)
Then in the web page pick "Local helper" in the speech-model list on tab 2.
Needs:  pip install faster-whisper     and ffmpeg on PATH.
"""
import argparse, json, os, shutil, subprocess, tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="base")
ap.add_argument("--port", type=int, default=8765)
args = ap.parse_args()

if not shutil.which("ffmpeg"):
    raise SystemExit("ffmpeg was not found on PATH. Add it to PATH and try again.")

_model = None
def get_model():
    global _model
    if _model is None:
        from faster_whisper import WhisperModel
        print(f"Loading Whisper '{args.model}' (first run downloads it)...")
        _model = WhisperModel(args.model, device="cpu", compute_type="int8")
    return _model

def transcribe(path):
    wav = path + ".wav"
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-vn", "-ac", "1", "-ar", "16000", wav],
                       capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(wav):
        raise RuntimeError("ffmpeg could not read audio from this file: " + r.stderr.strip()[-300:])
    try:
        segs, _ = get_model().transcribe(wav, word_timestamps=True)
        out = [{"start": s.start, "end": s.end, "text": s.text.strip(),
                 "words": [{"word": w.word.strip(), "start": w.start, "end": w.end} for w in (s.words or [])]}
                for s in segs if s.text.strip()]
    finally:
        os.remove(wav)
    return {"text": " ".join(s["text"] for s in out), "segments": out}

class H(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        for k, v in {"Content-Type": "application/json", "Content-Length": str(len(b)),
                     "Access-Control-Allow-Origin": "*", "Access-Control-Allow-Headers": "*"}.items():
            self.send_header(k, v)
        self.end_headers(); self.wfile.write(b)
    def do_OPTIONS(self): self._send(204, {})
    def do_GET(self): self._send(200, {"ok": True, "model": args.model})
    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        fd, path = tempfile.mkstemp(suffix=".media"); 
        try:
            with os.fdopen(fd, "wb") as f:
                left = n
                while left > 0:
                    chunk = self.rfile.read(min(1 << 20, left))
                    if not chunk: break
                    f.write(chunk); left -= len(chunk)
            self._send(200, transcribe(path))
        except Exception as e:
            self._send(500, {"error": str(e)})
        finally:
            if os.path.exists(path): os.remove(path)
    def log_message(self, *a): pass

print(f"Local transcription helper on http://127.0.0.1:{args.port}  (Ctrl+C to stop)")
ThreadingHTTPServer(("127.0.0.1", args.port), H).serve_forever()
