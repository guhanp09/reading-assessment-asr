"""Exercise the offline queue, reconnect, and idempotent server delivery."""

import argparse
import json
import socket
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from reading_queue import LOOPBACK, enqueue, flush


def available_port():
    with socket.socket() as address:
        address.bind((LOOPBACK, 0))
        return address.getsockname()[1]


def await_server(process, port):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"server exited with code {process.returncode}")
        try:
            with urlopen(f"http://{LOOPBACK}:{port}/health", timeout=1) as response:
                if json.load(response).get("ready"):
                    return
        except (URLError, TimeoutError):
            time.sleep(0.1)
    raise RuntimeError("server did not become ready")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, default=Path(".work/probe/en-omission.wav"))
    parser.add_argument("--work", type=Path, default=Path(".work/queue-check"))
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    spool, database = args.work / "spool", args.work / "reading.sqlite"
    port = available_port()
    clip = enqueue(spool, args.audio, "en", "Nila left the bright scarf beside the door.")
    body = (spool / "pending" / f"{clip['job_id']}.json").read_bytes()
    offline = flush(spool, port, timeout=1)
    if offline != {"sent": 0, "pending": 1}:
        raise RuntimeError("offline flush did not retain the pending job")

    with (args.work / "server.log").open("w") as logs:
        cmd = [sys.executable, str(Path(__file__).with_name("reading_queue.py")), "serve", "--port",
               str(port), "--database", str(database)]
        with subprocess.Popen(cmd, stdout=logs, stderr=logs) as server:
            try:
                await_server(server, port)
                reconnected = flush(spool, port, timeout=20)
                if reconnected != {"sent": 1, "pending": 0}:
                    raise RuntimeError("the queued recording did not upload on reconnect")
                first = json.loads((spool / "completed" / f"{clip['job_id']}.json").read_bytes())
            finally:
                server.terminate()

        with subprocess.Popen(cmd, stdout=logs, stderr=logs) as server:
            try:
                await_server(server, port)
                request = Request(f"http://{LOOPBACK}:{port}/readings", data=body,
                                  headers={"Content-Type": "application/json"}, method="POST")
                with urlopen(request, timeout=20) as response:
                    retry = json.load(response)
            finally:
                server.terminate()

    with closing(sqlite3.connect(database)) as connection:
        result_rows = connection.execute("SELECT COUNT(*) FROM results WHERE job_id = ?", (clip["job_id"],)).fetchone()[0]
    if result_rows != 1 or not retry.pop("cached") or first.pop("cached") or retry != first:
        raise RuntimeError("replayed upload created or returned a different result")
    report = {**clip, "offline_flush": offline, "reconnected_flush": reconnected,
              "replay_after_server_restart_cached": True, "result_rows": result_rows,
              "upload_saving_fraction": 1 - clip["upload_bytes"] / clip["pcm_bytes"],
              "transcript": first["transcript"]["text"], "miscues": first["miscues"],
              "estimated_wcpm": first["estimated_wcpm"]}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
