# How one skipped word changes a reading score

In a saved synthetic reading, the printed passage contains **“bright”** and the verbatim reading skips it. Whisper preserves the omission. An illustrative cleanup restores the printed word and makes the reading appear fully correct.

| View | Transcript | Correct words | Reading event |
| --- | --- | ---: | --- |
| Printed passage | Nila left the **bright** scarf beside the door. | | |
| Verbatim reference and saved ASR | Nila left the scarf beside the door. | 7/8 | Omission of “bright” |
| Illustrative cleanup | Nila left the **bright** scarf beside the door. | 8/8 | Hidden |

[Try omission, repetition and substitution in the browser](https://guhanp09.github.io/reading-assessment-asr/#miscues) · [Inspect the saved outputs](../projects/offline-reading/evidence/paired_probe.json)

## Decide when to hold a release

The reliability fixture has **500 simulated clips from 125 simulated speakers**. Its aggregate error looks acceptable under the example policy. The noisy Marathi slice fails every metric gate despite having 25 simulated speakers and 50 clips. Hold the release for that slice and investigate what changed under classroom noise.

| Slice | Miscue recall | WCPM mean absolute error | Within 100 ms of reference onsets |
| --- | ---: | ---: | ---: |
| All clips | 80.7% | 0.86 | 89.7% |
| Marathi, quiet | 94.9% | 0.16 | 98.7% |
| Marathi, classroom | 26.1% | 6.76 | 22.7% |

[Compare slices in the browser](https://guhanp09.github.io/reading-assessment-asr/#reliability) · [Read the confidence intervals and thresholds](../projects/reading-reliability/evidence/report.md)

## Check the real model measurements

- The Hindi adaptation reduced wav2vec2 held-out word error rate from **19.87% to 18.33%** on 32 FLEURS clips. The development curve shows overfitting after the selected epoch. [Fine-tuning and learning curve](../projects/hindi-asr/)
- On **48 public child-speech recordings**, Whisper large-v3-turbo reached **41.62% WER in Hindi** and **83.33% in Marathi**. These are recognition checks on a bounded sample. [ReadNet methodology and results](../projects/offline-reading/#results)
- The saved delivery test queued a synthetic utterance offline. The compressed request used **7,823 bytes** versus **77,184 bytes** of mono PCM. After reconnect and replay, the server kept one result. [Queue replay](https://guhanp09.github.io/reading-assessment-asr/#delivery) · [Test receipt](../projects/offline-reading/evidence/queue_check.json)

## Reproduce the checks

```sh
python3 tools/verify.py
python3 tools/build_demo_data.py --check
python3 -m http.server 8765 --directory docs
```

Open `http://127.0.0.1:8765/` to inspect the browser demo from your checkout. The steps use the saved outputs and the standard library. [Data sources and scope](data-sources.md)
