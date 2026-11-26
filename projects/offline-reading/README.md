# Child-speech ASR and offline delivery

Benchmark a recognizer on public Hindi and Marathi child speech, test whether passage context changes reading-error detection, and deliver a reading through a compressed offline upload queue.

[Replay a dropped connection](https://guhanp09.github.io/reading-assessment-asr/projects/offline-reading/) · [Inspect the ReadNet measurements](#results) · [Try a missed word](https://guhanp09.github.io/reading-assessment-asr/#miscues)

| Evidence | Result |
| --- | --- |
| Recognition on **48 ReadNet clips** | Whisper large-v3-turbo reached **41.62% Hindi WER** and **83.33% Marathi WER**. The observed errors call for human review before any automated field scoring. |
| CPU quantisation | On identical clips, int8 reduced median Tiny decode time **1.33 s → 0.78 s**. Overall WER increased **131.59% → 136.82%**. |
| Store-and-forward | The synthetic upload was **7,823 bytes vs. 77,184 bytes** of PCM. The pending job survived an outage and its replay returned one saved result after API restart. |

## Quickstart

This text-only check works with Python 3.9 or newer. Read the JSON for the omission, substitution, insertion, repetition and partial-word fixtures.

```sh
python3 audit_reading.py
```

For audio experiments, use Python 3.11 or newer on macOS or Linux and FFmpeg with Opus support. Initialise the audio tools in this directory. The model fetch is a one-time setup step.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -c "from faster_whisper.utils import download_model; download_model('tiny', revision='d90ca5fe260221311c53c58e660288d3deb8d356')"
python readnet_bench.py prepare
python readnet_bench.py bench
```

The ReadNet command samples paragraph and story recordings, filters by duration, converts to mono 16 kHz PCM and deduplicates by audio hash. The benchmark uses local model weights, compares raw transcription to the publisher’s transcript, and writes per-language metrics. Review clips and transcript-level diagnostics under `.work/readnet/` locally. The published reports contain only aggregate ReadNet measurements. [PraDigi’s ReadNet corpus](https://huggingface.co/datasets/PrathamOrgAI/ReadNet)

On Apple Silicon, the larger diagnostic baseline is available with a separate MLX install and model fetch.

```sh
python -m pip install mlx-whisper
python -c "from huggingface_hub import snapshot_download; snapshot_download('mlx-community/whisper-large-v3-turbo', revision='a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb')"
python readnet_bench.py turbo
```

### Reading fixtures and reconnect test

On macOS, the paired probe uses the local Rishi and Lekha voices. Run the same synthetic audio with and without the printed passage as context, then test a known omission through the queue.

```sh
python paired_probe.py --work .work/probe > .work/paired.json
python verify_queue.py --audio .work/probe/en-omission.wav --work .work/queue-demo
```

For other platforms, supply your own short recording of the fixture sentence in the `--audio` argument. `reading_queue.py serve` starts the loopback API. The `enqueue` subcommand normalises the file, compresses it into Opus, and durably writes the job before transmitting. `flush` sends ready jobs, retains failed jobs and stores successful responses. Run `python reading_queue.py --help` for the subcommands and use `--help` after a subcommand to see its flags.

## Results

- [ReadNet CPU comparison](evidence/readnet_cpu.json) demonstrates real-time-factor and accuracy trade-offs. [Larger MLX baseline](evidence/readnet_turbo.json) shows why Marathi requires further data and error analysis. WER can exceed 100% when insertions dominate.
- [Paired synthetic probe](evidence/paired_probe.json) preserves passage text, a verbatim reference and the raw decoder output. Passage context caused Hindi repetition loops in this configuration. Read the per-miscue precision, recall and F1, and compare WCPM error to the synthetic reference.
- [Queue check](evidence/queue_check.json) exercises a failed send, reconnect, server restart and idempotent replay. The API returns raw recognition, word timestamps, miscues and a prototype WCPM score using clip duration. The synthetic upload measurements describe one file and this local setup.

| File | Purpose |
| --- | --- |
| `speech.py`, `readnet_bench.py` | Audio conversion, offline decoding and corpus-level metrics. |
| `audit_reading.py`, `paired_probe.py` | Target/verbatim/hypothesis comparison and a controlled prompt experiment. |
| `reading_queue.py`, `verify_queue.py` | Local API and durable client queue, with an end-to-end retry check. |
| `field_protocol.md` | Sampling plan, label rubric, adjudication and field reliability criteria. |

Use [the field protocol](field_protocol.md) for collection and annotation design and [the reliability project](../reading-reliability/) when there are time-stamped adjudicated reference records. [Data and model attribution](../../docs/data-sources.md) · [Portfolio overview](../../README.md)
