"""Audit event detection, alignment and reading-score agreement by speaker and slice."""

import argparse
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from simulate import DISFLUENCIES, ERRORS, LANGUAGES, demo_rows

EVENT_TYPES = frozenset(ERRORS + DISFLUENCIES)
DIMENSIONS = ("language", "age_band", "reading_level", "accent", "gender", "device", "noise")
SLICE_FIELDS = tuple((field,) for field in DIMENSIONS) + (("language", "noise"),)
GATE_FIELDS = frozenset({("language",), ("language", "noise")})


@dataclass(frozen=True)
class Reading:
    correct_words: int
    events: frozenset[tuple[str, int]]
    onsets: dict[int, float]


@dataclass(frozen=True)
class Clip:
    clip_id: str
    speaker_id: str
    labels: dict[str, str]
    seconds: float
    reference: Reading
    reviewer: Reading
    prediction: Reading


@dataclass(frozen=True)
class Policy:
    min_speakers: int = 20
    min_miscues: int = 30
    min_recall: float = 0.75
    max_wcpm_mae_upper: float = 4.0
    onset_tolerance_seconds: float = 0.10
    min_onsets_within_tolerance: float = 0.80
    bootstrap_samples: int = 400
    seed: int = 26
    required_language_noise: tuple[tuple[str, str], ...] = ()

    def __post_init__(self):
        if min(self.min_speakers, self.min_miscues, self.bootstrap_samples) < 1:
            raise ValueError("minimum counts and bootstrap samples must be positive")
        if not (0 <= self.min_recall <= 1 and 0 <= self.min_onsets_within_tolerance <= 1):
            raise ValueError("recall and timing thresholds must be proportions")
        if not (self.max_wcpm_mae_upper > 0 and self.onset_tolerance_seconds > 0):
            raise ValueError("error and timing tolerance must be positive")
        if any(not isinstance(pair, (list, tuple)) or len(pair) != 2
               or not all(isinstance(label, str) and label for label in pair)
               for pair in self.required_language_noise):
            raise ValueError("required_language_noise must contain language and noise pairs")


def parse_reading(value, passage_words, seconds):
    correct = value["correct_words"]
    if type(correct) is not int or not 0 <= correct <= passage_words:
        raise ValueError("correct_words must be a count within the passage length")
    events = {(item["type"], item["target_index"]) for item in value["events"]}
    if len(events) != len(value["events"]):
        raise ValueError("duplicate miscue at the same word index")
    for kind, position in events:
        if kind not in EVENT_TYPES or type(position) is not int or not 0 <= position < passage_words:
            raise ValueError("invalid miscue type or position")
    onsets = {int(index): float(onset) for index, onset in value["word_onsets"].items()}
    if len(onsets) != len(value["word_onsets"]) or any(
        not 0 <= index < passage_words or not 0 <= onset <= seconds for index, onset in onsets.items()
    ):
        raise ValueError("invalid word onset or position")
    return Reading(correct, frozenset(events), onsets)


def parse_rows(rows):
    buffered, ids = [], set()
    for number, row in enumerate(rows, 1):
        try:
            clip_id, speaker_id = row["clip_id"], row["speaker_id"]
            labels = {field: row[field] for field in DIMENSIONS}
            if not all(isinstance(label, str) and label.strip()
                       for label in (clip_id, speaker_id, *labels.values())):
                raise ValueError("clip, speaker and slice labels must be nonempty strings")
            if clip_id in ids:
                raise ValueError(f"duplicate clip ID {clip_id}")
            words, seconds = row["passage_words"], float(row["scoring_seconds"])
            if type(words) is not int or words <= 0 or not math.isfinite(seconds) or seconds <= 0:
                raise ValueError("invalid passage length or scoring duration")
            readings = [parse_reading(row[key], words, seconds) for key in ("reference", "reviewer", "prediction")]
            buffered.append(Clip(clip_id, speaker_id, labels, seconds, *readings))
            ids.add(clip_id)
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"row {number}: {error}") from error
    if not buffered:
        raise ValueError("at least one clip is required")
    return buffered


def percentile(sorted_values, proportion):
    position = proportion * (len(sorted_values) - 1)
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * (position - lower)


def clustered_mae_interval(speaker_errors, policy):
    groups = [(math.fsum(map(abs, values)), len(values)) for _, values in sorted(speaker_errors.items())]
    rng = random.Random(policy.seed)
    simulated = []
    for _ in range(policy.bootstrap_samples):
        sample = rng.choices(groups, k=len(groups))
        simulated.append(math.fsum(group[0] for group in sample) / sum(group[1] for group in sample))
    simulated.sort()
    return [percentile(simulated, 0.025), percentile(simulated, 0.975)]


def divide(numerator, denominator):
    return numerator / denominator if denominator else None


def event_scores(reference, observed, matched):
    return {
        "reference": reference, "observed": observed, "matched": matched,
        "precision": divide(matched, observed), "recall": divide(matched, reference),
        "f1": divide(2 * matched, observed + reference),
    }


def evaluate(rows, policy, source="prediction"):
    actual, observed, matched = Counter(), Counter(), Counter()
    differences, grouped = [], defaultdict(list)
    onset_pairs, onset_reference = [], 0
    for row in rows:
        target, result = row.reference, getattr(row, source)
        actual.update(kind for kind, _ in target.events)
        observed.update(kind for kind, _ in result.events)
        matched.update(kind for kind, _ in target.events & result.events)
        delta = 60 * (result.correct_words - target.correct_words) / row.seconds
        differences.append(delta)
        grouped[row.speaker_id].append(delta)
        onset_reference += len(target.onsets)
        onset_pairs.extend(abs(onset - result.onsets[index]) for index, onset in target.onsets.items()
                           if index in result.onsets)

    onset_hits = sum(delta <= policy.onset_tolerance_seconds for delta in onset_pairs)
    bias = statistics.mean(differences)
    spread = 0.0
    if len(differences) > 1:
        spread = math.sqrt(math.fsum((value - bias) ** 2 for value in differences) / (len(differences) - 1))
    return {
        "clips": len(rows), "speakers": len(grouped),
        "miscues": event_scores(sum(actual.values()), sum(observed.values()), sum(matched.values())),
        "by_miscue": {kind: event_scores(actual[kind], observed[kind], matched[kind]) for kind in sorted(EVENT_TYPES)},
        "wcpm": {"mae": statistics.mean(map(abs, differences)), "bias": bias,
                 "mae_interval_95": clustered_mae_interval(grouped, policy),
                 "agreement_limits_95": [bias - 1.96 * spread, bias + 1.96 * spread]},
        "alignment": {"reference_onsets": onset_reference, "aligned_onsets": len(onset_pairs),
                      "tolerance_ms": policy.onset_tolerance_seconds * 1000,
                      "median_error_ms": 1000 * statistics.median(onset_pairs) if onset_pairs else None,
                      "within_tolerance_of_reference": divide(onset_hits, onset_reference)},
    }


def disposition(metrics, policy):
    miscues, wcpm, alignment = metrics["miscues"], metrics["wcpm"], metrics["alignment"]
    insufficient = []
    if metrics["speakers"] < policy.min_speakers:
        insufficient.append("speaker count")
    if miscues["reference"] < policy.min_miscues:
        insufficient.append("reference miscue count")
    if not alignment["reference_onsets"]:
        insufficient.append("reference word onsets")
    if insufficient:
        return {"status": "insufficient evidence", "reasons": insufficient}

    failed = []
    if miscues["recall"] < policy.min_recall:
        failed.append("miscue recall")
    if wcpm["mae_interval_95"][1] > policy.max_wcpm_mae_upper:
        failed.append("upper WCPM MAE interval")
    if alignment["within_tolerance_of_reference"] < policy.min_onsets_within_tolerance:
        failed.append("aligned onsets within tolerance")
    return {"status": "review" if failed else "pass", "reasons": failed}


def audit(rows, policy):
    overall = evaluate(rows, policy)
    aggregate_gate = disposition(overall, policy)
    slices = []
    for fields in SLICE_FIELDS:
        groups = defaultdict(list)
        for row in rows:
            groups[tuple(row.labels[field] for field in fields)].append(row)
        for values, group in sorted(groups.items()):
            summary = evaluate(group, policy)
            slices.append({"slice": dict(zip(fields, values)), "metrics": summary,
                           "release_gate": disposition(summary, policy) if fields in GATE_FIELDS else None})
    observed = {(row.labels["language"], row.labels["noise"]) for row in rows}
    missing = sorted(set(map(tuple, policy.required_language_noise)) - observed)
    held = any(row["release_gate"] and row["release_gate"]["status"] != "pass" for row in slices)
    release = "pass" if aggregate_gate["status"] == "pass" and not held and not missing else "review"
    return {
        "policy": vars(policy), "overall": overall, "aggregate_gate": aggregate_gate,
        "reviewer_agreement": evaluate(rows, policy, "reviewer"), "slices": slices,
        "missing_required_slices": missing, "release_decision": release,
    }


def as_percent(value):
    return f"{value:.1%}" if value is not None else "—"


def markdown(report, title, source):
    tolerance_ms = report["policy"]["onset_tolerance_seconds"] * 1000
    table = [
        f"| Scope | Clips | Speakers | WCPM MAE [95% interval] | Miscue recall | Onsets ≤{tolerance_ms:g} ms | Status |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]

    def row(name, result, gate):
        low, high = result["wcpm"]["mae_interval_95"]
        return (f"| {name} | {result['clips']} | {result['speakers']} | {result['wcpm']['mae']:.2f} "
                f"[{low:.2f}, {high:.2f}] | {as_percent(result['miscues']['recall'])} | "
                f"{as_percent(result['alignment']['within_tolerance_of_reference'])} | {gate['status']} |")

    table.append(row("All recordings", report["overall"], report["aggregate_gate"]))
    for item in report["slices"]:
        if item["release_gate"]:
            label = " / ".join(value.replace("|", "\\|").replace("\n", " ") for value in item["slice"].values())
            table.append(row(label, item["metrics"], item["release_gate"]))

    for language, noise in report["missing_required_slices"]:
        label = f"{language} / {noise}".replace("|", "\\|").replace("\n", " ")
        table.append(f"| {label} | 0 | 0 | — | — | — | insufficient evidence |")
    reviewers = report["reviewer_agreement"]
    return "\n".join([
        f"# {title}", "", source, "", f"**Release decision — {report['release_decision']}**", "",
        *table, "", "## Interpretation", "",
        f"The reviewer agreement check had a mean absolute discrepancy of {reviewers['wcpm']['mae']:.2f} WCPM "
        f"and {as_percent(reviewers['miscues']['recall'])} event recall against the reference.", "",
        "The accompanying JSON includes per-event precision, recall and F1, all subgroup scores, paired score bias, "
        "and the reason for each held slice.",
        "",
    ])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="evaluate the 500-clip simulation")
    source.add_argument("--input", type=Path, help="JSONL with reference, reviewer and model observations")
    cli.add_argument("--policy", type=Path, help="JSON with threshold or required-slice overrides")
    cli.add_argument("--output", type=Path, default=Path(".work/report"))
    options = cli.parse_args()
    if options.demo:
        title = "Simulated oral-reading reliability audit"
        description = "500 synthetic clip records from 125 simulated speakers across five language labels."
        raw = demo_rows()
    else:
        title = "Oral-reading reliability audit"
        description = "Calculated from the supplied evaluation records."
        raw = [json.loads(line) for line in options.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    overrides = {"required_language_noise": tuple((lang, noise) for lang in LANGUAGES
                                                  for noise in ("classroom", "quiet"))} if options.demo else {}
    if options.policy:
        overrides.update(json.loads(options.policy.read_text(encoding="utf-8")))
    result = audit(parse_rows(raw), Policy(**overrides))
    result["source"] = "synthetic" if options.demo else "operator supplied"
    options.output.mkdir(parents=True, exist_ok=True)
    (options.output / "report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (options.output / "report.md").write_text(markdown(result, title, description), encoding="utf-8")
    print(f"{result['overall']['clips']} clips, {result['overall']['speakers']} speakers. Release decision: "
          f"{result['release_decision']}. Wrote {options.output}")


if __name__ == "__main__":
    main()
