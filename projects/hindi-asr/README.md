# Hindi ASR adaptation

**Held-out WER improved from 19.87% to 18.33% after fine-tuning a wav2vec2 CTC head.** A separate Whisper experiment demonstrates encoder-decoder adaptation, including an error analysis that would stop a deployment.

[Compare checkpoints interactively](https://guhanp09.github.io/reading-assessment-asr/projects/hindi-asr/) · [Why epoch 1 was selected](#why-epoch-1) · [Inspect the exact CTC run](evidence/ctc.json)

| Run | Updated weights | Actual training data | Held-out WER | Held-out CER |
| --- | --- | ---: | ---: | ---: |
| Vakyansh wav2vec2 | 51,523 parameters in the CTC output head | 50 clips, 9.30 min | 19.87% → 18.33% | 7.35% → 7.09% |
| Whisper Tiny | Final decoder block | 64 clips, 12.35 min | 142.44% → 90.64% | See [Whisper run receipt](evidence/whisper.json) |

## Quickstart

From the repository root, run `python3 tools/verify.py` to check the published metrics without a model download. To reproduce training, use Python 3.11 or newer in this directory and an isolated environment. CPU is the default. `--device mps` uses Apple Silicon acceleration for the supported operations, and `--device cuda` uses CUDA.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python fetch_fleurs.py
python train_ctc.py --output .work/ctc
python train_whisper.py --output .work/whisper
```

The dataset script streams the Hindi split archives until it obtains 64 training, 20 development and 32 test recordings. It verifies unique sentence IDs and audio hashes across splits. The first run retrieves the pinned pretrained weights. Pass `--offline` on repeat runs to use the local model cache. The trainers write metrics, local per-clip predictions and selected weights under the selected output directory. The CTC feature cache lives alongside the local data manifest.

## Results

### CTC

The acoustic backbone is frozen. The trainer uses CTC loss with the per-utterance input and target lengths. It excludes training examples with unknown targets or too few emission frames to align all tokens, including repeated tokens. Fourteen clips were excluded. Development CER selected epoch 1. Training loss kept falling, and development WER reached 55.62% by epoch 6. [CTC run receipt](evidence/ctc.json)

#### Why epoch 1

![Development WER rises after epoch 1 while training loss continues to fall.](evidence/checkpoint-selection.png)

Development CER chooses the checkpoint. Held-out test WER is measured afterwards on 32 separate clips. The apparent gain is a small-sample result suitable for discussing reproducibility and overfitting.

### Whisper

The encoder and earlier decoder blocks are frozen. The final decoder block learns with teacher-forced next-token prediction. The development metric selects a checkpoint, then both the original and adapted models decode the same held-out clips with Hindi transcription settings. Extra words and Latin-script output contribute to WER above 100% in the baseline. Residual errors remain substantial after training. [Whisper run receipt](evidence/whisper.json)

### Review the evidence

Check the CTC development curve, then inspect a held-out example where an adapted model improved and one where it regressed. Try a different learning rate using development data. The reports use edit counts over total reference words and NFC-normalized non-space code points. The CTC receipt includes duration and recorded-gender slices for debugging. The small held-out sample supports a reproducible pipeline test and a model-selection example. Child-speech assessment requires its own validation.

| File | Purpose |
| --- | --- |
| `fetch_fleurs.py` | Stream pinned data, build the split manifest and check duplicates. |
| `train_ctc.py` | Cache frozen features, train the projection and score the original and adapted heads. |
| `train_whisper.py` | Cache encoder features, train the final decoder block and decode held-out audio. |
| `evidence/` | Example learning curves, training size, edit counts and measurements. |

[Data and model attribution](../../docs/data-sources.md) · [Portfolio overview](../../README.md)
