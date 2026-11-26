"""Adapt Whisper tiny's final decoder block on the same Hindi FLEURS subset."""

import argparse
import copy
import json
import random
from pathlib import Path

import torch
from scipy.io import wavfile
from torch.nn.utils.rnn import pad_sequence
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from transformers.modeling_outputs import BaseModelOutput

from train_ctc import edits, normalize, summarize, write_json

MODEL = "openai/whisper-tiny"
REVISION = "169d4a4341b33bc18d8881c4b69c2e104e1cc0af"


def batches(rows, size):
    for start in range(0, len(rows), size):
        yield rows[start:start + size]


@torch.no_grad()
def encode(model, proc, rows, audio_dir, device):
    for batch in batches(rows, 4):
        samples = []
        for row in batch:
            rate, audio = wavfile.read(audio_dir / row["audio"])
            if rate != 16000 or audio.ndim != 1 or len(audio) != row["samples"]:
                raise ValueError(f"unexpected audio format for {row['audio']}")
            samples.append(audio.astype("float32"))
        features = proc.feature_extractor(samples, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
        hidden = model.model.encoder(features.input_features.to(device)).last_hidden_state.cpu()
        for row, output, mask in zip(batch, hidden, features.attention_mask):
            row["encoder"] = output
            row["mask"] = mask


def encoder_batch(rows, device):
    return BaseModelOutput(last_hidden_state=torch.stack([row["encoder"] for row in rows]).to(device))


@torch.no_grad()
def predict(model, proc, rows, device):
    model.eval()
    predictions = []
    for batch in batches(rows, 4):
        mask = torch.stack([row["mask"] for row in batch]).to(device)
        tokens = model.generate(encoder_outputs=encoder_batch(batch, device), attention_mask=mask,
                                language="hindi", task="transcribe",
                                max_new_tokens=164, return_timestamps=False, num_beams=1)
        for row, hypothesis in zip(batch, proc.batch_decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)):
            reference = normalize(row["transcript"])
            hypothesis = normalize(hypothesis)
            ref_words, hyp_words = reference.split(), hypothesis.split()
            ref_chars, hyp_chars = "".join(ref_words), "".join(hyp_words)
            predictions.append({"audio": row["audio"], "reference": reference, "hypothesis": hypothesis,
                                "reference_words": len(ref_words), "reference_characters": len(ref_chars),
                                "word_edits": edits(ref_words, hyp_words), "character_edits": edits(ref_chars, hyp_chars)})
    return predictions


def train_epoch(model, block, optimizer, train, device):
    model.train()
    total = 0
    for batch in batches(train, 4):
        targets = pad_sequence([row["labels"] for row in batch], batch_first=True, padding_value=-100).to(device)
        loss = model(encoder_outputs=encoder_batch(batch, device), labels=targets, use_cache=False).loss
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite Whisper training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(block.parameters(), 1.0)
        optimizer.step()
        total += loss.item() * len(batch)
    return total / len(train)


def state(block):
    return {name: value.detach().cpu().clone() for name, value in block.state_dict().items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(".work/data"))
    parser.add_argument("--output", type=Path, default=Path(".work/whisper"))
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--learning-rate", type=float, default=0.0001)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or not (args.learning_rate > 0):
        parser.error("epochs and learning rate must be positive")
    torch.manual_seed(args.seed)
    torch.set_num_threads(5)
    randomizer = random.Random(args.seed)
    manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    model_args = {"revision": REVISION, "local_files_only": args.offline}
    proc = WhisperProcessor.from_pretrained(MODEL, **model_args)
    proc.tokenizer.set_prefix_tokens(language="hindi", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(MODEL, **model_args).to(args.device).eval()
    model.requires_grad_(False)
    block = model.model.decoder.layers[-1].requires_grad_(True)
    train, dev, test = (manifest["splits"][split] for split in ("train", "dev", "test"))
    for split, rows in (("train", train), ("dev", dev), ("test", test)):
        encode(model, proc, rows, args.data, args.device)
        print(f"Encoded {split}: {len(rows)} clips", flush=True)
    for row in train:
        ids = proc.tokenizer(normalize(row["transcript"])).input_ids
        row["labels"] = torch.tensor(ids[1:], dtype=torch.long)

    optimizer = torch.optim.AdamW(block.parameters(), lr=args.learning_rate)
    original = state(block)
    best = copy.copy(original)
    best_epoch = 0
    best_dev = summarize(predict(model, proc, dev, args.device))
    history = [{"epoch": 0, "validation": best_dev}]
    print(f"Baseline dev CER {best_dev['cer']:.2%}, WER {best_dev['wer']:.2%}", flush=True)
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, block, optimizer, randomizer.sample(train, len(train)), args.device)
        metrics = summarize(predict(model, proc, dev, args.device))
        history.append({"epoch": epoch, "training_cross_entropy": loss, "validation": metrics})
        if (metrics["cer"], metrics["wer"]) < (best_dev["cer"], best_dev["wer"]):
            best, best_dev, best_epoch = state(block), metrics, epoch
        print(f"Epoch {epoch}, loss {loss:.3f}, dev CER {metrics['cer']:.2%}, WER {metrics['wer']:.2%}", flush=True)

    last_delta = sum((state_value - original[name]).square().sum().item() for name, state_value in state(block).items())
    block.load_state_dict(original)
    before = predict(model, proc, test, args.device)
    block.load_state_dict(best)
    after = predict(model, proc, test, args.device)
    result = {
        "model": MODEL, "model_revision": REVISION, "dataset": manifest["dataset"],
        "dataset_revision": manifest["revision"], "language": manifest["language"], "seed": args.seed,
        "device": args.device, "learning_rate": args.learning_rate, "selected_epoch": best_epoch,
        "trainable_parameters": sum(parameter.numel() for parameter in block.parameters()),
        "training_clips": len(train), "training_hours": sum(row["samples"] for row in train) / (16_000 * 3600),
        "last_epoch_weight_delta_l2": last_delta ** 0.5, "history": history,
        "baseline_test": summarize(before), "selected_test": summarize(after),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "metrics.json", result)
    write_json(args.output / "test_predictions.json", {"baseline": before, "selected": after})
    torch.save(best, args.output / "selected_decoder_block.pt")
    print(f"Selected epoch {best_epoch}. Test WER {result['baseline_test']['wer']:.2%} to "
          f"{result['selected_test']['wer']:.2%}.")


if __name__ == "__main__":
    main()
