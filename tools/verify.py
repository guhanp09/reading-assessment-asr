"""Verify the public evidence and reproduce the model-free portfolio examples."""

import copy
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECTS = ROOT / "projects"
sys.path.insert(0, str(PROJECTS / "reading-reliability"))
from audit import Policy, audit, parse_rows  # noqa: E402
from simulate import demo_rows  # noqa: E402


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_metrics():
    hindi = PROJECTS / "hindi-asr" / "evidence"
    reading = PROJECTS / "offline-reading" / "evidence"
    ctc, whisper = (load(hindi / file) for file in ("ctc.json", "whisper.json"))
    for report in (ctc, whisper):
        chosen = report["selected_epoch"]
        assert report["history"][chosen]["validation"]["cer"] == min(
            record["validation"]["cer"] for record in report["history"]
        )
        assert report["last_epoch_weight_delta_l2"] > 0
        assert 0 < report["training_hours"] < 10
    assert ctc["selected"]["test"]["wer"] < ctc["baseline"]["test"]["wer"]

    cpu, turbo = (load(reading / file) for file in ("readnet_cpu.json", "readnet_turbo.json"))
    for report in (*cpu["runs"].values(), turbo["results"]):
        totals = report["overall"]
        assert totals["clips"] == 48
        assert tuple(row["clips"] for row in report["languages"].values()) == (24, 24)
        assert math.isclose(totals["wer"], totals["word_edits"] / totals["words"])
        assert math.isclose(totals["cer"], totals["character_edits"] / totals["characters"])

    queue = load(reading / "queue_check.json")
    assert queue["offline_flush"] == {"sent": 0, "pending": 1}
    assert queue["reconnected_flush"] == {"sent": 1, "pending": 0}
    assert queue["result_rows"] == 1 and queue["replay_after_server_restart_cached"]
    assert math.isclose(queue["upload_saving_fraction"], 1 - queue["upload_bytes"] / queue["pcm_bytes"])


def check_reliability():
    project = PROJECTS / "reading-reliability"
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory)
        subprocess.run([sys.executable, str(project / "audit.py"), "--demo", "--output", directory], check=True)
        assert load(output / "report.json") == load(project / "evidence" / "report.json")
        assert (output / "report.md").read_bytes() == (project / "evidence" / "report.md").read_bytes()
        report = load(output / "report.json")
        assert report["aggregate_gate"]["status"] == "pass"
        assert report["release_decision"] == "review"
        noisy_marathi = next(item for item in report["slices"] if item["slice"] == {
            "language": "mr", "noise": "classroom",
        })
        assert noisy_marathi["release_gate"]["status"] == "review"
        assert noisy_marathi["metrics"]["speakers"] == 25

    rows = demo_rows()[:4]
    policy = Policy(min_speakers=1, min_miscues=1, required_language_noise=(("hi", "unknown"),))
    result = audit(parse_rows(rows), policy)
    assert result["missing_required_slices"] == [("hi", "unknown")]
    assert result["release_decision"] == "review"

    broken = copy.deepcopy(rows[0])
    broken["prediction"]["word_onsets"] = {}
    result = audit(parse_rows([broken]), Policy(min_speakers=1, min_miscues=1))
    assert result["overall"]["alignment"]["within_tolerance_of_reference"] == 0


def check_demos():
    for path in (PROJECTS / "offline-reading" / "audit_reading.py",
                 ROOT / "case-studies" / "narration-alignment" / "ctc_demo.py",
                 ROOT / "case-studies" / "caption-quality" / "frame_demo.py"):
        completed = subprocess.run([sys.executable, str(path)], check=True, capture_output=True, text=True)
        assert json.loads(completed.stdout)


def main():
    check_metrics()
    check_reliability()
    check_demos()
    print("Training receipts, child-speech metrics, reconnect receipt and reproducible demos verified.")


if __name__ == "__main__":
    main()
