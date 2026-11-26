# Offline ASR and caption quality

**Five English narration takes, 22.6 source minutes, 2,794 published display words.** Local ASR and a release check tied caption timing to an independent documentary’s locked narration.

[Try frame-midpoint timing](https://guhanp09.github.io/reading-assessment-asr/projects/caption-quality/) · [Inspect the release receipt](evidence.json) · [Run the frame-timing fixture](#read-the-delivery-evidence)

| Stage | Implementation |
| --- | --- |
| Transcribe | Decode with faster-whisper `small.en` on a CPU using int8, voice activity filtering, beam size 5 and word timestamps. |
| Review | Compare timemarks with local Whisper `large-v3-turbo`, inspect selected disagreements and record manual timing and wording overrides. |
| Caption | Group captions within sentence boundaries, then render a word highlight with frame-midpoint sampling. |
| Verify | Check rendered coordinates against the locked word map, confirm every word highlight appears, and check the audio packet hash across the caption revision. |

## Read the delivery evidence

The [aggregate receipt](evidence.json) records the delivered duration, counts and caption checks. The maximum **15.33 ms** deviation is between a rendered highlight onset and the locked timeline at 30 fps. That is a render timing measure. Acoustic accuracy would require independently hand-timed words.

| Release check | Result |
| --- | ---: |
| Verified display words | 2,794 |
| Missed or overlapping highlights | 0 |
| Render onset deviation relative to the locked timeline | 15.33 ms max |
| Audio packet hash across caption revisions | Identical |

Run the small frame-sampling fixture for a self-contained demonstration of the cadence bound.

```sh
python3 frame_demo.py
```

The fixture places synthetic word onsets on a 30-fps frame-midpoint grid and checks that absolute rounding error stays within half a frame. The production work applied timeline-specific timing, display-coverage and audio-preservation checks to a longer film. For real reader-score validation, see [the reliability audit](../../projects/reading-reliability/).
