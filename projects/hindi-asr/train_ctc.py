"""Adapt a Hindi wav2vec2 CTC head and audit it on a held-out FLEURS subset."""

import argparse
import copy
import hashlib
import json
import random
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

import torch
from scipy.io import wavfile
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

MODEL = "Harveenchadha/vakyansh-wav2vec2-hindi-him-4200"
REVISION = "e2568c3f7868d8aa3aaabcf28fa100d10d54c170"
SAMPLE_RATE = 16000


def normalize(text):
    text = unicodedata.normalize("NFC", text.casefold())
    text = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in text)
    return " ".join(text.split())


def edits(reference, hypothesis):
    """Return the shortest edit distance for two token sequences."""
    previous = list(range(len(hypothesis) + 1))
    for ref_index, ref in enumerate(reference, 1):
        current = [ref_index]
        for hyp_index, hyp in enumerate(hypothesis, 1):
            current.append(min(
                previous[hyp_index - 1] + (ref != hyp),
                previous[hyp_index] + 1,
                current[hyp_index - 1] + 1,
            ))
        previous = current
    return previous[-1]


def encode_splits(model, processor, splits, data_dir, feature_dir, device):
    feature_dir.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    model.eval().requires_grad_(False).to(device)
    for split, rows in splits.items():
        for index, row in enumerate(rows, 1):
            audio_path = data_dir / row["audio"]
            if hashlib.sha256(audio_path.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(f"audio checksum mismatch: {audio_path}")
            cache_path = feature_dir / f"{row['sha256']}.pt"
            if cache_path.exists():
                row["features"] = torch.load(cache_path, map_location="cpu", weights_only=True)
            else:
                rate, audio = wavfile.read(audio_path)
                if rate != SAMPLE_RATE or audio.ndim != 1 or len(audio) != row["samples"]:
                    raise ValueError(f"manifest or audio format mismatch: {audio_path}")
                values = processor(audio.astype("float32"), sampling_rate=rate, return_tensors="pt")
                with torch.no_grad():
                    hidden = model.wav2vec2(values.input_values.to(device)).last_hidden_state[0].cpu()
                temporary = cache_path.with_suffix(".tmp")
                torch.save(hidden, temporary)
                temporary.replace(cache_path)
                row["features"] = hidden
            if index % 16 == 0 or index == len(rows):
                elapsed = time.monotonic() - start
                print(f"Encoded {split} {index}/{len(rows)} in {elapsed:.1f}s total", flush=True)


def training_targets(rows, tokenizer, blank):
    selected = []
    skipped = []
    for row in rows:
        ids = tokenizer(normalize(row["transcript"]), add_special_tokens=False).input_ids
        min_frames = len(ids) + sum(a == b for a, b in zip(ids, ids[1:]))
        if not ids or tokenizer.unk_token_id in ids or blank in ids or min_frames > len(row["features"]):
            skipped.append(row["audio"])
            continue
        row["labels"] = torch.tensor(ids, dtype=torch.long)
        selected.append(row)
    if not selected:
        raise ValueError("no training clips have valid CTC targets")
    return selected, skipped


def train_epoch(head, train, optimizer, blank, batch_size, randomizer):
    head.train()
    losses = []
    order = randomizer.sample(train, k=len(train))
    for offset in range(0, len(order), batch_size):
        rows = order[offset:offset + batch_size]
        features = [row["features"] for row in rows]
        targets = [row["labels"] for row in rows]
        probabilities = head(pad_sequence(features, batch_first=True)).log_softmax(dim=-1)
        loss = F.ctc_loss(
            probabilities.transpose(0, 1), torch.cat(targets),
            torch.tensor([len(feature) for feature in features]),
            torch.tensor([len(target) for target in targets]), blank=blank,
        )
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite CTC loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), max_norm=1.0)
        optimizer.step()
        losses.append((float(loss.detach()), len(rows)))
    return sum(loss * count for loss, count in losses) / len(order)


@torch.no_grad()
def predict(head, rows, processor):
    head.eval()
    results = []
    for row in rows:
        ids = head(row["features"]).argmax(dim=-1).tolist()
        hypothesis = normalize(processor.decode(ids, skip_special_tokens=True))
        reference = normalize(row["transcript"])
        ref_words, hyp_words = reference.split(), hypothesis.split()
        ref_chars, hyp_chars = "".join(ref_words), "".join(hyp_words)
        results.append({
            "audio": row["audio"],
            "seconds": row["samples"] / SAMPLE_RATE,
            "gender": row["gender"],
            "reference": reference,
            "hypothesis": hypothesis,
            "reference_words": len(ref_words),
            "reference_characters": len(ref_chars),
            "word_edits": edits(ref_words, hyp_words),
            "character_edits": edits(ref_chars, hyp_chars),
        })
    return results


def summarize(rows):
    word_edits = sum(row["word_edits"] for row in rows)
    char_edits = sum(row["character_edits"] for row in rows)
    words = sum(row["reference_words"] for row in rows)
    chars = sum(row["reference_characters"] for row in rows)
    return {
        "clips": len(rows), "reference_words": words, "reference_characters": chars,
        "word_edits": word_edits, "character_edits": char_edits,
        "wer": word_edits / words, "cer": char_edits / chars,
    }


def breakdown(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[f"recorded_gender:{row['gender']}"].append(row)
        groups["duration:under_10s" if row["seconds"] < 10 else "duration:10s_or_more"].append(row)
    return {group: summarize(values) for group, values in sorted(groups.items())}


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(".work/data"))
    parser.add_argument("--output", type=Path, default=Path(".work/run"))
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--offline", action="store_true", help="use only cached model files")
    args = parser.parse_args()
    if min(args.epochs, args.threads, args.batch_size) < 1 or not (args.learning_rate > 0):
        parser.error("epochs, threads, batch size and learning rate must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    randomizer = random.Random(args.seed)

    manifest_bytes = (args.data / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    processor = Wav2Vec2Processor.from_pretrained(MODEL, revision=REVISION, local_files_only=args.offline)
    model = Wav2Vec2ForCTC.from_pretrained(
        MODEL, revision=REVISION, local_files_only=args.offline, use_safetensors=False,
    )
    blank = model.config.pad_token_id
    if blank != processor.tokenizer.pad_token_id:
        raise ValueError("the model and tokenizer disagree on the CTC blank index")
    print(f"Loaded model on {args.device}. CTC blank ID {blank}.", flush=True)
    feature_dir = args.data / f"features-{REVISION[:12]}-{args.device}"
    splits = manifest["splits"]
    encode_splits(model, processor, splits, args.data, feature_dir, args.device)
    baseline = copy.deepcopy(model.lm_head).cpu()
    adapted = copy.deepcopy(baseline).requires_grad_(True)
    del model

    train, skipped = training_targets(splits["train"], processor.tokenizer, blank)
    optimizer = torch.optim.AdamW(adapted.parameters(), lr=args.learning_rate)
    best = copy.deepcopy(baseline)
    best_epoch = 0
    best_dev = summarize(predict(baseline, splits["dev"], processor))
    history = [{"epoch": 0, "validation": best_dev}]
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(adapted, train, optimizer, blank, args.batch_size, randomizer)
        dev = summarize(predict(adapted, splits["dev"], processor))
        history.append({"epoch": epoch, "training_ctc_loss": loss, "validation": dev})
        if (dev["cer"], dev["wer"]) < (best_dev["cer"], best_dev["wer"]):
            best, best_dev, best_epoch = copy.deepcopy(adapted), dev, epoch
        print(f"Epoch {epoch}, loss {loss:.4f}, dev CER {dev['cer']:.2%}, dev WER {dev['wer']:.2%}", flush=True)

    baseline_rows = predict(baseline, splits["test"], processor)
    selected_rows = predict(best, splits["test"], processor)
    hours = sum(row["samples"] for row in train) / (SAMPLE_RATE * 3600)
    result = {
        "dataset": manifest["dataset"], "dataset_revision": manifest["revision"],
        "language": manifest["language"], "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "model": MODEL, "model_revision": REVISION, "seed": args.seed, "device": args.device,
        "epochs": args.epochs, "learning_rate": args.learning_rate, "batch_size": args.batch_size,
        "trainable_parameters": sum(parameter.numel() for parameter in adapted.parameters()),
        "training_clips": len(train), "training_hours": hours, "skipped_training_files": skipped,
        "last_epoch_weight_delta_l2": float((adapted.weight - baseline.weight).detach().norm()),
        "selected_epoch": best_epoch, "history": history,
        "baseline": {"test": summarize(baseline_rows), "slices": breakdown(baseline_rows)},
        "selected": {"test": summarize(selected_rows), "slices": breakdown(selected_rows)},
    }
    write_json(args.output / "metrics.json", result)
    write_json(args.output / "test_predictions.json", {
        "baseline": baseline_rows, "selected": selected_rows,
    })
    torch.save(best.state_dict(), args.output / "selected_ctc_head.pt")
    before, after = result["baseline"]["test"], result["selected"]["test"]
    print(f"Trained on {len(train)} clips ({hours * 60:.2f} min). Selected epoch {best_epoch}.")
    print(f"Test WER {before['wer']:.2%} to {after['wer']:.2%}. CER {before['cer']:.2%} to {after['cer']:.2%}.")


if __name__ == "__main__":
    main()
