# Read-aloud data collection and annotation protocol

## Sampling and recording

Before collecting speech, write the intended population and recording workflow. For a local practice run, recruit consenting adults and use neutral passages in languages you can annotate. Have each participant read one clean passage and one controlled altered passage on two recording setups. Include a quiet setup and repeat the same protocol with realistic background sound. Log language, accent or dialect as self-described, passage, device, recording condition, clip duration and anonymized speaker key. Keep prompts and participant identifiers outside the audio file names.

For a 500-recording school evaluation, balance coverage by language, age or grade band, reading proficiency, geography, accent, gender, device and noise. Estimate how many speakers and error events each priority group needs. Use site and speaker IDs for grouping. A practical design might use five languages with 20 speakers and five clips each. Treat that as a starting allocation and adjust it for the actual population and event rates. Work with the field team on consent, retention, recording instructions and checks for clipped, truncated or mismatched recordings.

## Annotation record

Keep the printed passage, verbatim transcript and model hypothesis as distinct fields. A review record can use this shape.

```json
{
  "clip_id": "pilot-001",
  "speaker_key": "speaker-07",
  "language": "en",
  "age_band": "adult",
  "passage_id": "practice-01",
  "device": "laptop microphone",
  "condition": "quiet",
  "duration_seconds": 3.4,
  "passage": "Nila left the bright scarf beside the door.",
  "verbatim": "Nila left the scarf beside the door.",
  "annotated_events": [
    {"type": "omission", "target_index": 3, "expected": "bright", "observed": "", "start_sec": null, "end_sec": null}
  ],
  "review_status": "adjudicated"
}
```

Use zero-based target indices and timestamp audible words and noise. For omissions, log the target index and neighboring word boundaries. Mark partial attempts, repetitions and self-corrections individually, then apply the assessment rubric to award credit for a correct completed word. Record hesitation duration before applying the instrument’s time threshold. Preserve dialect variants that the rubric accepts. Mark uncertain or masked speech and hand it to a reviewer.

Two annotators should independently label a stratified subset, hear the same audio, and work from the same written rubric. Match events by type and target position. Review their disagreements, timestamp differences and WCPM agreement. Save consensus labels and recurring reasons for disagreement, then use those examples to revise the rubric and brief the field team.

## Reliability decision

Freeze the evaluation split by speaker and use a site or passage holdout where transfer matters. Compare baseline models on the same audio and protocol. Report WER/CER against verbatim speech, per-miscue precision/recall and support counts, onset error within a stated tolerance, and WCPM absolute error and directional bias against human scores. Use speaker-level bootstrap intervals when a learner contributes multiple clips. Specify reviewer coverage, interim score thresholds and what happens when audio quality or subgroup coverage is inadequate. Agree on acceptable error and review costs with assessment experts before a field pilot.
