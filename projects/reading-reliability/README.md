# Reading-score reliability

**An overall pass hid a noisy Marathi failure.** In a controlled experiment with 500 simulated clip records and 125 simulated speakers, the overall WCPM mean absolute error was **0.86**. The Marathi classroom slice had **6.76 WCPM MAE** and **26.1% miscue recall**, triggering a review. The simulator deliberately injects this failure so the release policy can be checked.

[Compare the two Marathi slices in the browser](https://guhanp09.github.io/reading-assessment-asr/#reliability) · [Read the release decision](evidence/report.md) · [Reproduce the audit](#quickstart)

![Grouped WCPM error intervals. Marathi classroom readings exceed the simulated review threshold.](evidence/wcpm-slices.png)

## Quickstart

Use Python 3.9 or newer from this folder. The simulation runs with the standard library and downloads no data.

```sh
python3 audit.py --demo --output .work/reliability
```

Open `report.md` for the decision and `report.json` for all metrics and denominators. Compare the [committed example report](evidence/report.md) and [machine-readable evidence](evidence/report.json). The repo’s `tools/verify.py` check also exercises an absent required slice.

## Evaluation design

| Measurement | Method |
| --- | --- |
| Miscue detection | Match event type and passage word position. Report precision, recall, F1 and reference counts for omissions, substitutions, insertions, repetitions, partial attempts, hesitations and self-corrections. |
| Word alignment | Count onsets within the stated timing tolerance against all reference onsets. Report median error and the number of paired onsets. Missing onsets stay in the denominator. |
| Reading score agreement | Calculate WCPM from correct words and the scoring window. Report mean absolute error, signed bias and descriptive limits of agreement. Bootstrap speakers so repeated clips stay together when deriving the MAE interval. |
| Reviewer comparison | Calculate the same measures for a second observation against the adjudicated reference. The demonstration generates both observations synthetically. |
| Coverage | Show overall, language, age band, reading level, accent, gender, device, noise, and language-by-noise metrics. Check predeclared groups and label absent or under-supported slices as insufficient evidence. |

The example thresholds are policy parameters. The demo requires at least 20 speakers and 30 reference miscues in each release slice, at least 75% event recall, at least 80% of reference onsets within 100 ms, and an upper MAE interval endpoint of 4 WCPM or less. Agree on real thresholds with assessment experts before using the tool on a field pilot.

## Use your own labeled evaluation records

```sh
python3 audit.py --input clips.jsonl --policy policy.json --output .work/field-review
```

Each JSONL record carries `clip_id`, pseudonymous `speaker_id`, `language`, `age_band`, `reading_level`, `accent`, `gender`, `device`, `noise`, `passage_words` and `scoring_seconds`. Use consistent labels, with an explicit `unknown` label when needed. Each `reference`, `reviewer` and `prediction` object has `correct_words`, an `events` list, and a `word_onsets` object mapping a zero-based passage index to seconds from the scoring window start. Each event carries `type` and `target_index`. Anchor insertions to the nearest passage word and use the same rule across annotations and predictions. Preserve the full verbatim transcript and passage separately in your evaluation corpus.

An example policy override that predeclares two strata is shown below. Omitted parameters use `Policy` defaults in `audit.py`.

```json
{
  "min_speakers": 20,
  "min_recall": 0.80,
  "required_language_noise": [["hi", "quiet"], ["hi", "classroom"]]
}
```

Use a speaker-held-out set with an adjudicated reading rubric. Audit sparse groups, code-switching and uncertain audio before making comparisons. Review any group that fails a release check, and use failure examples to guide collection or annotation work. [Collection and annotation protocol](../offline-reading/field_protocol.md)

| File | Purpose |
| --- | --- |
| `simulate.py` | Build the reproducible repeated-speaker fixture with deliberately varied error rates. |
| `audit.py` | Validate records, calculate agreement and decide whether to review or pass. |
| `evidence/` | Reproducible aggregate and slice reports. |
| `plot_report.py` | Regenerate the figure with Matplotlib using `python plot_report.py evidence/report.json evidence/wcpm-slices.png`. |

[Portfolio overview](../../README.md)
