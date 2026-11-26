"""Queue compressed field recordings offline and score them via a local HTTP API."""

import argparse
import base64
import hashlib
import json
import sqlite3
import subprocess
import tempfile
import threading
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from audit_reading import correct_words, events, words
from speech import decode, load_whisper, prepare_audio

LOOPBACK = "127.0.0.1"
MAX_BODY = 250_000
LANGUAGES = {"en", "hi", "mr"}


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def encode_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def atomic_write(path, contents):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp.write(contents)
    Path(temp.name).replace(path)


def enqueue(spool, audio, language, passage):
    wav, seconds = prepare_audio(audio.read_bytes())
    compressed = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", "pipe:0", "-c:a", "libopus", "-b:a",
         "20k", "-application", "voip", "-f", "ogg", "pipe:1"],
        input=wav, capture_output=True, check=True, timeout=12,
    ).stdout
    payload = encode_json({"schema": 1, "language": language, "passage": passage,
                           "audio": base64.b64encode(compressed).decode("ascii")})
    job_id = digest(payload)
    pending = spool / "pending"
    pending.mkdir(parents=True, exist_ok=True)
    atomic_write(pending / f"{job_id}.json", payload)
    return {"job_id": job_id, "seconds": seconds, "pcm_bytes": len(wav), "opus_bytes": len(compressed),
            "upload_bytes": len(payload)}


def flush(spool, port, timeout):
    pending = spool / "pending"
    completed = spool / "completed"
    completed.mkdir(parents=True, exist_ok=True)
    sent = 0
    for task in sorted(pending.glob("*.json")):
        payload = task.read_bytes()
        request = Request(f"http://{LOOPBACK}:{port}/readings", data=payload,
                          headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urlopen(request, timeout=timeout) as response:
                result = response.read()
        except (URLError, TimeoutError):
            continue
        if json.loads(result).get("job_id") != task.stem:
            raise ValueError("response did not match the pending job")
        atomic_write(completed / task.name, result)
        task.unlink(missing_ok=True)
        sent += 1
    return {"sent": sent, "pending": len(list(pending.glob("*.json")))}


def score(model, clip, language, passage):
    wav, seconds = prepare_audio(clip)
    with tempfile.NamedTemporaryFile(suffix=".wav") as truncated:
        truncated.write(wav)
        truncated.flush()
        transcript = decode(model, Path(truncated.name), language)
    detections = events(passage, transcript["text"])
    target_words = len(words(passage))
    correct = correct_words(passage, detections)
    review = not transcript["segments"] or any(segment["avg_logprob"] < -1 for segment in transcript["segments"])
    return {"transcript": transcript, "miscues": detections, "duration_seconds": seconds,
            "target_words": target_words, "correct_target_words": correct,
            "estimated_accuracy": correct / target_words, "estimated_wcpm": correct * 60 / seconds,
            "review_suggested": review}


def serve(port, database, compute):
    database.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.execute("CREATE TABLE IF NOT EXISTS results (job_id TEXT PRIMARY KEY, payload BLOB NOT NULL)")
    model = load_whisper(compute)
    work_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def send_json(self, code, value):
            payload = encode_json(value)
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path == "/health":
                self.send_json(200, {"ready": True})
            else:
                self.send_json(404, {"error": "unknown path"})

        def do_POST(self):
            if self.path != "/readings":
                self.send_json(404, {"error": "unknown path"})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= MAX_BODY:
                    raise ValueError("upload size out of range")
                payload = self.rfile.read(size)
                job_id = digest(payload)
                parcel = json.loads(payload)
                language, passage = parcel["language"], parcel["passage"]
                if parcel["schema"] != 1 or language not in LANGUAGES or not words(passage) or len(passage) > 500:
                    raise ValueError("unsupported request")
                clip = base64.b64decode(parcel["audio"], validate=True)
                if not clip.startswith(b"OggS"):
                    raise ValueError("expected Ogg audio")
                with work_lock, closing(sqlite3.connect(database)) as connection, connection:
                    cached = connection.execute("SELECT payload FROM results WHERE job_id = ?", (job_id,)).fetchone()
                    if cached:
                        result = json.loads(cached[0])
                    else:
                        result = {"job_id": job_id, "model_compute": compute, **score(model, clip, language, passage)}
                        connection.execute("INSERT INTO results VALUES (?, ?)", (job_id, encode_json(result)))
            except (KeyError, TypeError, AttributeError, ValueError, subprocess.SubprocessError):
                self.send_json(422, {"error": "invalid audio or reading request"})
                return
            self.send_json(200, {**result, "cached": bool(cached)})

    with ThreadingHTTPServer((LOOPBACK, port), Handler) as server:
        print(f"Listening on http://{LOOPBACK}:{server.server_port}", flush=True)
        server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    queue = stages.add_parser("enqueue")
    queue.add_argument("audio", type=Path)
    queue.add_argument("--language", required=True, choices=sorted(LANGUAGES))
    queue.add_argument("--passage", required=True)
    queue.add_argument("--spool", type=Path, default=Path(".work/spool"))
    client = stages.add_parser("flush")
    client.add_argument("--port", type=int, default=8765)
    client.add_argument("--timeout", type=float, default=20)
    client.add_argument("--spool", type=Path, default=Path(".work/spool"))
    server = stages.add_parser("serve")
    server.add_argument("--port", type=int, default=8765)
    server.add_argument("--database", type=Path, default=Path(".work/reading.sqlite"))
    server.add_argument("--compute", choices=("int8", "float32"), default="int8")
    args = parser.parse_args()
    if args.stage == "serve":
        serve(args.port, args.database, args.compute)
    elif args.stage == "enqueue":
        if not words(args.passage) or len(args.passage) > 500:
            parser.error("passage must contain words and contain up to 500 characters")
        print(json.dumps(enqueue(args.spool, args.audio, args.language, args.passage)))
    else:
        status = flush(args.spool, args.port, args.timeout)
        print(json.dumps(status))
        raise SystemExit(1 if status["pending"] else 0)


if __name__ == "__main__":
    main()
