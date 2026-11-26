"""Download a bounded subset of the three official FLEURS Hindi splits."""

import argparse
import csv
import hashlib
import io
import json
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from urllib.request import urlopen

REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
BASE_URL = f"https://huggingface.co/datasets/google/fleurs/resolve/{REVISION}/data/hi_in"
SAMPLE_RATE = 16000
MAX_SECONDS = 18


def download_split(root, split, count):
    destination = root / split
    destination.mkdir(parents=True, exist_ok=True)
    with urlopen(f"{BASE_URL}/{split}.tsv", timeout=60) as response:
        fields = csv.reader(io.TextIOWrapper(response, encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE)
        metadata = {row[1]: row for row in fields}

    chosen = []
    seen_ids = set()
    with urlopen(f"{BASE_URL}/audio/{split}.tar.gz", timeout=60) as response:
        with tarfile.open(fileobj=response, mode="r|gz") as archive:
            for member in archive:
                filename = PurePosixPath(member.name).name
                if not member.isfile() or filename not in metadata:
                    continue
                text_id, _, _, transcript, _, samples, gender = metadata[filename]
                samples = int(samples)
                if text_id in seen_ids or not (2 * SAMPLE_RATE <= samples <= MAX_SECONDS * SAMPLE_RATE):
                    continue
                if not transcript.strip():
                    continue
                with archive.extractfile(member) as audio:
                    contents = audio.read()
                audio_path = destination / filename
                audio_path.write_bytes(contents)
                chosen.append({
                    "split": split,
                    "text_id": text_id,
                    "audio": audio_path.relative_to(root).as_posix(),
                    "sha256": hashlib.sha256(contents).hexdigest(),
                    "samples": samples,
                    "gender": gender,
                    "transcript": transcript,
                })
                seen_ids.add(text_id)
                if len(chosen) == count:
                    break
    if len(chosen) != count:
        raise RuntimeError(f"{split}: requested {count} recordings, found {len(chosen)}")
    duration = sum(row["samples"] for row in chosen) / SAMPLE_RATE
    print(f"{split}: {count} recordings, {duration / 60:.2f} min", flush=True)
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(".work/data"))
    parser.add_argument("--train", type=int, default=64)
    parser.add_argument("--dev", type=int, default=20)
    parser.add_argument("--test", type=int, default=32)
    args = parser.parse_args()
    counts = {"train": args.train, "dev": args.dev, "test": args.test}
    if min(counts.values()) < 1:
        parser.error("each split must have at least one recording")
    with ThreadPoolExecutor(max_workers=3) as workers:
        jobs = {split: workers.submit(download_split, args.data, split, count) for split, count in counts.items()}
        data = {split: job.result() for split, job in jobs.items()}

    seen_ids = set()
    seen_audio = set()
    for rows in data.values():
        for row in rows:
            if row["text_id"] in seen_ids or row["sha256"] in seen_audio:
                raise RuntimeError("duplicate text ID or audio across splits")
            seen_ids.add(row["text_id"])
            seen_audio.add(row["sha256"])

    manifest = {"dataset": "google/fleurs", "revision": REVISION, "language": "hi_in", "splits": data}
    output = args.data / "manifest.json"
    pending = output.with_suffix(".tmp")
    pending.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(output)
    print(f"Manifest: {output}")


if __name__ == "__main__":
    main()
