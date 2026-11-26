"""Benchmark offline Whisper on a bounded sample of ReadNet child speech."""

import argparse
import csv
import hashlib
import io
import json
import platform
import random
import statistics
import subprocess
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import urlopen

from speech import TINY_REVISION, decode, load_whisper, prepare_audio

REVISION = "9d0a3693dd3f3b5f4fa0ea353f43f1c3d603194f"
ROOT = f"https://huggingface.co/datasets/PrathamOrgAI/ReadNet/resolve/{REVISION}"
HOST = "readnetstorageaccount.blob.core.windows.net"
SOURCES = {"hi": "HI_Paras_Stories.csv", "mr": "MR_Paras_Stories.csv"}
MAX_DOWNLOAD_BYTES = 5_000_000


def normalize(text):
    text = unicodedata.normalize("NFC", text.casefold())
    return " ".join("".join(" " if unicodedata.category(c)[0] in "PS" else c for c in text).split())


def distance(ref, hyp):
    old = list(range(len(hyp) + 1))
    for i, target in enumerate(ref, 1):
        new = [i]
        for j, said in enumerate(hyp, 1):
            new.append(min(old[j - 1] + (target != said), old[j] + 1, new[-1] + 1))
        old = new
    return old[-1]


def prepare_row(row, language, destination):
    url = row["recordingserverurl"].strip()
    reference = normalize(row["Transcribed Text"])
    parts = urlsplit(url)
    if parts.scheme != "https" or parts.hostname != HOST or len(reference.split()) < 4:
        return None
    try:
        with urlopen(url, timeout=15) as response:
            contents = response.read(MAX_DOWNLOAD_BYTES + 1)
        if len(contents) > MAX_DOWNLOAD_BYTES:
            return None
        wave, seconds = prepare_audio(contents)
    except (URLError, TimeoutError, ValueError, subprocess.SubprocessError):
        return None
    if seconds < 2:
        return None
    digest = hashlib.sha256(wave).hexdigest()
    filename = f"{language}-{digest[:20]}.wav"
    (destination / filename).write_bytes(wave)
    return {"file": filename, "seconds": seconds, "reference": reference, "language": language, "sha256": digest}


def prepare(destination, count, seed):
    destination.mkdir(parents=True, mode=0o700, exist_ok=True)
    manifest = []
    for language, source in SOURCES.items():
        with urlopen(f"{ROOT}/{source}", timeout=30) as response:
            rows = list(csv.DictReader(io.TextIOWrapper(response, encoding="utf-8-sig")))
        random.Random(seed).shuffle(rows)
        selected = {}
        with ThreadPoolExecutor(max_workers=8) as pool:
            for offset in range(0, len(rows), 8):
                batch = rows[offset:offset + 8]
                for row in pool.map(lambda row: prepare_row(row, language, destination), batch):
                    if row is not None:
                        selected.setdefault(row["sha256"], row)
                if len(selected) >= count:
                    break
        if len(selected) < count:
            raise RuntimeError(f"only {len(selected)} viable {language} files for {count} requested")
        clips = list(selected.values())[:count]
        manifest.extend(clips)
        print(f"Prepared {language}: {len(clips)} recordings, {sum(r['seconds'] for r in clips):.1f}s", flush=True)
    (destination / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def evaluate_row(transcribe, audio, row):
    reference = row["reference"]
    start = time.monotonic()
    transcript = transcribe(audio, row["language"])
    elapsed = time.monotonic() - start
    observed = normalize(transcript["text"])
    ref_words, obs_words = reference.split(), observed.split()
    ref_chars, obs_chars = "".join(ref_words), "".join(obs_words)
    return {"language": row["language"], "seconds": row["seconds"], "decode_seconds": elapsed,
            "reference_words": len(ref_words), "word_edits": distance(ref_words, obs_words),
            "reference_characters": len(ref_chars), "character_edits": distance(ref_chars, obs_chars),
            "empty_outputs": int(not bool(observed)), "file": row["file"],
            "reference": reference, "hypothesis": observed}


def aggregate(rows):
    def total(key):
        return sum(row[key] for row in rows)

    return {
        "clips": len(rows), "audio_seconds": total("seconds"), "words": total("reference_words"),
        "word_edits": total("word_edits"), "characters": total("reference_characters"),
        "character_edits": total("character_edits"), "wer": total("word_edits") / total("reference_words"),
        "cer": total("character_edits") / total("reference_characters"), "empty_outputs": total("empty_outputs"),
        "median_decode_seconds": statistics.median(row["decode_seconds"] for row in rows),
        "realtime_factor": total("decode_seconds") / total("seconds"),
    }


def run_slices(transcribe, rows, destination, name):
    transcribe(destination / rows[0]["file"], rows[0]["language"])
    evaluations = []
    for index, row in enumerate(rows, 1):
        evaluations.append(evaluate_row(transcribe, destination / row["file"], row))
        if index % 8 == 0 or index == len(rows):
            print(f"{name}: decoded {index}/{len(rows)}", flush=True)
    metrics = {"overall": aggregate(evaluations),
               "languages": {lang: aggregate([r for r in evaluations if r["language"] == lang]) for lang in SOURCES}}
    review = sorted(evaluations, key=lambda row: row["word_edits"] / row["reference_words"], reverse=True)
    print(name, metrics["overall"], flush=True)
    return metrics, review


def benchmark(destination, output, threads):
    rows = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
    result = {"dataset": "PrathamOrgAI/ReadNet", "revision": REVISION, "license": "CC BY-NC 4.0",
              "model": "Systran/faster-whisper-tiny", "model_revision": TINY_REVISION, "architecture": platform.machine(),
              "threads": threads, "beam_size": 5, "token_budget": 160, "runs": {}}
    review = {}
    for compute in ("float32", "int8"):
        model = load_whisper(compute, threads=threads)
        def transcribe(audio, language):
            return decode(model, audio, language, word_timestamps=False)

        result["runs"][compute], review[compute] = run_slices(transcribe, rows, destination, compute)
        del model
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (destination / "review.json").write_text(json.dumps(review, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def benchmark_turbo(destination, output):
    import mlx_whisper
    from huggingface_hub import snapshot_download

    revision = "a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb"
    model = "mlx-community/whisper-large-v3-turbo"
    snapshot = snapshot_download(model, revision=revision, local_files_only=True)
    rows = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))

    def transcribe(audio, language):
        return mlx_whisper.transcribe(str(audio), path_or_hf_repo=snapshot, language=language, task="transcribe",
                                      word_timestamps=False, condition_on_previous_text=False, temperature=0.0,
                                      sample_len=160, verbose=None)

    metrics, review = run_slices(transcribe, rows, destination, "large-v3-turbo")
    result = {"dataset": "PrathamOrgAI/ReadNet", "revision": REVISION, "license": "CC BY-NC 4.0",
              "model": model, "model_revision": revision, "runtime": "Apple MLX", "results": metrics}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (destination / "review_turbo.json").write_text(json.dumps(review, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "bench", "turbo", "all"])
    parser.add_argument("--data", type=Path, default=Path(".work/readnet"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--per-language", type=int, default=24)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--threads", type=int, default=5)
    args = parser.parse_args()
    if min(args.per_language, args.threads) < 1:
        parser.error("counts and threads must be positive")
    if args.stage in ("prepare", "all"):
        prepare(args.data, args.per_language, args.seed)
    if args.stage in ("bench", "all"):
        benchmark(args.data, args.output or Path(".work/readnet_metrics.json"), args.threads)
    if args.stage == "turbo":
        benchmark_turbo(args.data, args.output or Path(".work/readnet_turbo_metrics.json"))


if __name__ == "__main__":
    main()
