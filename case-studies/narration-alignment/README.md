# Word-level alignment for consumer-education films

**205 words across 31 utterances.** A Python/PyTorch and FFmpeg workflow turned a scripted read into the word-level timestamps used for captions, animation and audio cues. On one read, Whisper timestamps were up to 300 ms early. A pretrained CTC model plus waveform checks gave the edit a more appropriate timing reference.

[Step through the CTC path](https://guhanp09.github.io/reading-assessment-asr/projects/narration-alignment/) · [Inspect the production receipt](evidence.json) · [Run the CTC fixture](#verify-the-timing-approach)

## Pipeline

1. Standardise input to mono 16 kHz for alignment. Detect speech activity and divide the recording at pause boundaries.
2. Align the known English script to frame-level wav2vec2 character posteriors. Recover word positions by backtracking the optimal CTC path.
3. Inspect word boundaries using band-limited waveform energy and onset cues such as sibilants and stop releases. Record how each onset was chosen.
4. Export a timestamped word map keyed to script order. Check timestamp overlaps and map length before the captions and animation use it.

## Verify the timing approach

From this folder, run the dependency-free trellis fixture.

```sh
python3 ctc_demo.py
```

It shows how a CTC blank separates repeated target tokens on a simple frame-level example. The [production receipt](evidence.json) records the independent film’s measured counts and the observed timestamp issue. More detail on the work is in the [Indian Consumer Academy portfolio](https://github.com/guhanp09/project-portfolio/blob/main/case-studies/indian-consumer-academy.md).

| Frame | 0 | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- | --- |
| Best path for `LL` | blank | L | blank | L | blank |

The blank between the two `L` emissions preserves both letters when the path collapses to the transcript. [Trellis code](ctc_demo.py)

Forced alignment assumes a known spoken transcript. An assessment pipeline should first establish what the learner actually said so a known passage cannot force a word into an omitted span. The [reading project](../../projects/offline-reading/) keeps the passage, verbatim reference and raw decoder output distinct.
