# Reading Assessment ASR

**A clean transcript can turn a skipped word into a perfect reading score.** In a saved synthetic example, the reader misses one word. Restoring that word makes the score rise from **7/8 to 8/8** even though the reading did not change.

[Try the browser demo](https://guhanp09.github.io/reading-assessment-asr/#miscues) · [Read the GitHub walkthrough](docs/walkthrough.md) · [Run the checks](#start-here)

Three AI-assisted work samples by Guhan Purushothaman cover Hindi model adaptation, Hindi and Marathi child-speech recognition, and release checks for reading assessment.

## Project previews

| Project | Try it | Verified result |
| --- | --- | --- |
| [Hindi ASR adaptation](projects/hindi-asr/) | [Compare checkpoints](https://guhanp09.github.io/reading-assessment-asr/projects/hindi-asr/) | Held-out wav2vec2 WER **19.87% → 18.33%**. The development curve explains the checkpoint choice. |
| [Child-speech ASR and offline delivery](projects/offline-reading/) | [Replay a dropped connection](https://guhanp09.github.io/reading-assessment-asr/projects/offline-reading/) | Benchmarked **48 Hindi and Marathi ReadNet clips**. The synthetic upload was **90% smaller** than PCM and survived reconnect and replay. |
| [Reading-score reliability](projects/reading-reliability/) | [Compare release decisions](https://guhanp09.github.io/reading-assessment-asr/projects/reading-reliability/) | The **500-clip simulation** passed overall. The noisy Marathi slice had **26.1% miscue recall** and triggered review. |

## Start here

```sh
git clone https://github.com/guhanp09/reading-assessment-asr.git
cd reading-assessment-asr
python3 tools/verify.py
python3 tools/build_demo_data.py --check
python3 tools/build_project_previews.py --check
python3 projects/reading-reliability/audit.py --demo --output .work/reliability
```

The quickstart uses Python 3.9 or newer and runs without model weights, external dependencies or recordings. It checks the committed run summaries, verifies the data behind the browser demo and regenerates the reliability report. The individual project guides include setup and commands for the full audio experiments. [Verification runs](https://github.com/guhanp09/reading-assessment-asr/actions/workflows/verify.yml)

## What to review

1. [Held-out Hindi results](projects/hindi-asr/#results) show what was adapted, why the checkpoint was selected and where performance regressed.
2. [Child-speech and delivery results](projects/offline-reading/#results) show the language gap, the CPU speed/accuracy trade-off, and what happened after reconnect and replay.
3. [Reliability report](projects/reading-reliability/evidence/report.md) shows per-slice release decisions and words-correct-per-minute (WCPM) error with speaker-level intervals.

```text
projects/
  hindi-asr/            Fine-tuning, held-out evaluation and run receipts
  offline-reading/      Child-speech benchmark, miscue probe and offline queue
  reading-reliability/  Annotation records, score agreement and release checks
case-studies/           Prior speech production work and timing evidence
docs/                   Browser demo, GitHub walkthrough and data sources
tools/verify.py         Dependency-free verification of the published examples
```

## Related production work

- **Narration alignment** uses waveform checks and wav2vec2 CTC to align 205 scripted words across 31 utterances. [Step through the CTC path](https://guhanp09.github.io/reading-assessment-asr/projects/narration-alignment/) · [Project guide](case-studies/narration-alignment/)
- **Offline ASR and caption QA** follows five English narration takes through local transcription, timing review and verified caption delivery. [Try frame-midpoint timing](https://guhanp09.github.io/reading-assessment-asr/projects/caption-quality/) · [Project guide](case-studies/caption-quality/)
- **Casebook** is an applied NLP project with a 78-question retrieval benchmark and traceable source evidence. [Test the evidence gate](https://guhanp09.github.io/reading-assessment-asr/projects/casebook/) · [Casebook source](https://github.com/guhanp09/casebook)

The Hindi adaptation uses public FLEURS speech. The child-speech benchmark uses a small research subset of PraDigi’s ReadNet release. Controlled reading examples, the upload test and the reliability fixture are synthetic. The published files include source code, summary metrics and synthetic records. See [data sources and scope](docs/data-sources.md).
