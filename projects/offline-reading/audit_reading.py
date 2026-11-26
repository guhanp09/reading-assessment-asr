"""Compare passage, verbatim annotation and ASR outputs in a read-aloud audit."""

import argparse
import json
import unicodedata
from collections import Counter
from pathlib import Path

PROMPT = "Nila left the bright scarf beside the door."
CASES = {
    "clean": (PROMPT, PROMPT),
    "omission": ("Nila left the scarf beside the door.", PROMPT),
    "substitution": ("Nila left the bright star beside the door.", PROMPT),
    "repetition": ("Nila left the bright scarf scarf beside the door.", PROMPT),
    "partial": ("Nila left the bri- bright scarf beside the door.", PROMPT),
    "insertion": ("Nila left the very bright scarf beside the door.",
                  "Nila left the very bright scarf beside the door."),
}


def words(text):
    text = unicodedata.normalize("NFC", text.casefold())
    return [word for token in text.split() if (word := token.strip(".?!,;:\"“”।…"))]


def events(passage, spoken):
    """Align spoken words to the passage. A trailing hyphen marks a partial attempt."""
    ref, hyp = words(passage), words(spoken)
    cost = [[0] * (len(hyp) + 1) for _ in range(len(ref) + 1)]
    trace = [[""] * (len(hyp) + 1) for _ in range(len(ref) + 1)]
    for i in range(1, len(ref) + 1):
        cost[i][0], trace[i][0] = i, "omission"
    for j in range(1, len(hyp) + 1):
        cost[0][j], trace[0][j] = j, "insertion"

    for i, target in enumerate(ref, 1):
        for j, said in enumerate(hyp, 1):
            options = [(cost[i - 1][j] + 1, "omission"), (cost[i][j - 1] + 1, "insertion")]
            if not said.endswith("-"):
                options.insert(0, (cost[i - 1][j - 1] + (target != said),
                                   "match" if target == said else "substitution"))
            cost[i][j], trace[i][j] = min(options, key=lambda choice: choice[0])

    i, j = len(ref), len(hyp)
    detected = []
    while i or j:
        operation = trace[i][j]
        if operation == "insertion":
            said = hyp[j - 1]
            neighbors = hyp[max(0, j - 2):j - 1] + hyp[j:j + 1]
            label = "insertion"
            if said.endswith("-"):
                label = "partial_word"
            elif said in neighbors:
                label = "repetition"
            detected.append((label, i, "", said))
            j -= 1
        elif operation == "omission":
            detected.append((operation, i - 1, ref[i - 1], ""))
            i -= 1
        else:
            if operation == "substitution":
                detected.append((operation, i - 1, ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
    return detected[::-1]


def correct_words(passage, detected):
    return len(words(passage)) - sum(event[0] in ("omission", "substitution") for event in detected)


def audit(cases):
    truth_totals, prediction_totals, hits = Counter(), Counter(), Counter()
    results = []
    wcpm_errors = []
    for case in cases:
        truth = Counter(events(case["passage"], case["verbatim"]))
        prediction = Counter(events(case["passage"], case["hypothesis"]))
        for counts, totals in ((truth, truth_totals), (prediction, prediction_totals), (truth & prediction, hits)):
            for event, count in counts.items():
                totals[event[0]] += count
        reviewed = {**case, "reference_events": list(truth.elements()), "asr_events": list(prediction.elements())}
        seconds = case.get("seconds")
        if seconds and seconds > 0:
            reference_wcpm = correct_words(case["passage"], truth.elements()) * 60 / seconds
            estimated_wcpm = correct_words(case["passage"], prediction.elements()) * 60 / seconds
            reviewed.update(reference_wcpm=reference_wcpm, estimated_wcpm=estimated_wcpm)
            wcpm_errors.append(estimated_wcpm - reference_wcpm)
        results.append(reviewed)

    labels = truth_totals.keys() | prediction_totals.keys()
    measures = {
        label: {"reference": truth_totals[label], "predicted": prediction_totals[label], "matched": hits[label],
                "precision": hits[label] / prediction_totals[label] if prediction_totals[label] else None,
                "recall": hits[label] / truth_totals[label] if truth_totals[label] else None,
                "f1": 2 * hits[label] / (truth_totals[label] + prediction_totals[label])}
        for label in sorted(labels)
    }
    report = {"cases": results, "event_scores": measures}
    if wcpm_errors:
        report["wcpm_agreement"] = {"clips": len(wcpm_errors),
                                    "mean_absolute_error": sum(map(abs, wcpm_errors)) / len(wcpm_errors),
                                    "mean_signed_error": sum(wcpm_errors) / len(wcpm_errors)}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, help="JSON list with passage, verbatim and hypothesis strings")
    args = parser.parse_args()
    if args.cases:
        cases = json.loads(args.cases.read_text(encoding="utf-8"))
    else:
        cases = [{"id": name, "passage": PROMPT, "verbatim": verbatim, "hypothesis": hypothetical}
                 for name, (verbatim, hypothetical) in CASES.items()]
    print(json.dumps(audit(cases), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
