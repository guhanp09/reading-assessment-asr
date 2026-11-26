"""Measure passage-prompt bias on bilingual, deliberately altered synthetic readings."""

import argparse
import json
import subprocess
from pathlib import Path

from audit_reading import audit
from speech import decode, load_whisper, prepare_audio

VARIANTS = {
    "en": ("Rishi", {
        "clean": ("Nila left the bright scarf beside the door.",),
        "omission": ("Nila left the scarf beside the door.",),
        "substitution": ("Nila left the bright star beside the door.",),
        "repetition": ("Nila left the bright scarf scarf beside the door.",
                       "Nila left the bright scarf, scarf beside the door."),
        "insertion": ("Nila left the very bright scarf beside the door.",),
    }),
    "hi": ("Lekha", {
        "clean": ("नीला ने लाल बैग दरवाज़े के पास रखा।",),
        "omission": ("नीला ने बैग दरवाज़े के पास रखा।",),
        "substitution": ("नीला ने नीला बैग दरवाज़े के पास रखा।",),
        "repetition": ("नीला ने लाल लाल बैग दरवाज़े के पास रखा।", "नीला ने लाल, लाल बैग दरवाज़े के पास रखा।"),
        "insertion": ("नीला ने बड़ा लाल बैग दरवाज़े के पास रखा।",),
    }),
}


def make_cases(directory):
    cases = []
    for language, (voice, readings) in VARIANTS.items():
        passage = readings["clean"][0]
        for label, variants in readings.items():
            case_id = f"{language}-{label}"
            source, wave = directory / f"{case_id}.aiff", directory / f"{case_id}.wav"
            subprocess.run(["say", "-v", voice, "-r", "145", "-o", str(source), variants[-1]], check=True)
            audio, seconds = prepare_audio(source.read_bytes())
            if seconds < 1:
                raise RuntimeError(f"empty or unusually short TTS for {case_id}")
            wave.write_bytes(audio)
            cases.append(({"id": case_id, "language": language, "passage": passage,
                           "verbatim": variants[0], "seconds": seconds}, wave))
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path(".work/probe"))
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    cases = make_cases(args.work)
    model = load_whisper("int8")
    report = {"model": "Systran/faster-whisper-tiny", "input": "scripted macOS synthetic voices", "arms": {}}
    for name in ("unprompted", "passage_prompt"):
        hypotheses = []
        for case, filename in cases:
            prompt = case["passage"] if name == "passage_prompt" else None
            result = decode(model, filename, case["language"], initial_prompt=prompt)
            hypotheses.append({**case, "hypothesis": result["text"]})
        report["arms"][name] = audit(hypotheses)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
