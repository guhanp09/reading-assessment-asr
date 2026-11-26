"""Build the browser demo dataset from the committed aggregate and synthetic evidence."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECTS = ROOT / "projects"
OFFLINE = PROJECTS / "offline-reading"
DESTINATION = ROOT / "docs" / "demo-data.json"

sys.path.insert(0, str(OFFLINE))
from audit_reading import correct_words, events, words  # noqa: E402


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def observation(passage, transcript):
    miscues = events(passage, transcript)
    return {"text": transcript, "events": miscues, "correct": correct_words(passage, miscues)}


def reading_cases():
    report = load(OFFLINE / "evidence" / "paired_probe.json")
    chosen = {"en-omission": "Omission", "en-repetition": "Repetition", "en-substitution": "Substitution"}
    examples = {}
    for row in report["arms"]["unprompted"]["cases"]:
        if row["id"] not in chosen:
            continue
        passage = row["passage"]
        cases = {
            "id": row["id"], "label": chosen[row["id"]], "passage": passage,
            "word_count": len(words(passage)), "reference": observation(passage, row["verbatim"]),
            "raw": observation(passage, row["hypothesis"]), "cleaned": observation(passage, passage),
        }
        assert [tuple(event) for event in row["asr_events"]] == cases["raw"]["events"]
        assert len(cases["reference"]["events"]) == 1
        assert cases["raw"]["events"] == cases["reference"]["events"]
        assert not cases["cleaned"]["events"]
        examples[row["id"]] = cases
    return [examples[key] for key in chosen]


def release_slice(id, label, metrics, gate):
    return {
        "id": id, "label": label, "clips": metrics["clips"], "speakers": metrics["speakers"],
        "mae": metrics["wcpm"]["mae"], "mae_interval": metrics["wcpm"]["mae_interval_95"],
        "recall": metrics["miscues"]["recall"], "reference_events": metrics["miscues"]["reference"],
        "matched_events": metrics["miscues"]["matched"],
        "onsets_within": metrics["alignment"]["within_tolerance_of_reference"], "gate": gate,
    }


def release_review():
    report = load(PROJECTS / "reading-reliability" / "evidence" / "report.json")
    segments = [release_slice("overall", "All clips", report["overall"], report["aggregate_gate"])]
    for noise, label in (("quiet", "Marathi · quiet"), ("classroom", "Marathi · classroom")):
        row = next(item for item in report["slices"] if item["slice"] == {"language": "mr", "noise": noise})
        segments.append(release_slice(noise, label, row["metrics"], row["release_gate"]))
    return {"slices": segments, "decision": report["release_decision"], "policy": report["policy"]}


def delivery():
    run = load(OFFLINE / "evidence" / "queue_check.json")
    return {key: run[key] for key in (
        "pcm_bytes", "upload_bytes", "upload_saving_fraction", "offline_flush", "reconnected_flush",
        "replay_after_server_restart_cached", "result_rows",
    )}


def model_results():
    ctc = load(PROJECTS / "hindi-asr" / "evidence" / "ctc.json")
    turbo = load(OFFLINE / "evidence" / "readnet_turbo.json")["results"]
    return {
        "ctc_baseline_wer": ctc["baseline"]["test"]["wer"], "ctc_selected_wer": ctc["selected"]["test"]["wer"],
        "ctc_test_clips": ctc["selected"]["test"]["clips"], "readnet_clips": turbo["overall"]["clips"],
        "readnet_hindi_wer": turbo["languages"]["hi"]["wer"], "readnet_marathi_wer": turbo["languages"]["mr"]["wer"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify that the published data matches the evidence files")
    args = parser.parse_args()
    data = {"readings": reading_cases(), "reliability": release_review(), "delivery": delivery(), "models": model_results()}
    rendered = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    if args.check:
        if DESTINATION.read_text(encoding="utf-8") != rendered:
            raise SystemExit("Demo data differs from the committed evidence. Run tools/build_demo_data.py.")
        print("Browser demo data matches the committed evidence.")
    else:
        DESTINATION.write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
