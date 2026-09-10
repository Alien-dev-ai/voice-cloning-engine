"""Convert every KEEP-status clip into the final XTTS/LJSpeech training dataset.

Reads `<data-dir>/dataset_manifest.csv`, converts each KEEP clip to
24kHz/mono/16-bit WAV via `ffmpeg` (must be on PATH), and writes
`<data-dir>/xtts_dataset/wavs/clip_NNN.wav` plus a matching
`metadata.csv` in LJSpeech format (`filename|transcript|normalized_transcript`).

Usage:
    python scripts/prepare_dataset.py --data-dir data
"""
import argparse
import csv
import subprocess
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Dataset root directory")
    args = parser.parse_args()

    manifest_path = args.data_dir / "dataset_manifest.csv"
    dataset_dir = args.data_dir / "xtts_dataset"
    wavs_dir = dataset_dir / "wavs"
    metadata_path = dataset_dir / "metadata.csv"
    wavs_dir.mkdir(parents=True, exist_ok=True)

    if not manifest_path.exists():
        raise SystemExit(f"ERROR: {manifest_path} not found. Run create_dataset_manifest.py first.")

    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    kept, skipped = [], []

    print("=" * 80)
    print("PREPARING XTTS TRAINING DATASET")
    print("=" * 80)

    for index, row in enumerate(rows, start=1):
        source = Path(row["audio_file"])
        transcript = row["transcript"].strip()
        status = row["status"].strip()

        print(f"[{index:02d}/{len(rows)}] {source.name}")

        if status != "KEEP":
            print(f"  Skipping: status={status}")
            skipped.append((source.name, status))
            continue
        if not source.exists():
            print("  ERROR: source audio missing")
            skipped.append((source.name, "missing"))
            continue
        if not transcript:
            print("  ERROR: empty transcript")
            skipped.append((source.name, "empty transcript"))
            continue

        output_name = f"clip_{index:03d}.wav"
        destination = wavs_dir / output_name

        command = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(source),
            "-ar", "24000", "-ac", "1", "-sample_fmt", "s16",
            str(destination),
        ]
        result = subprocess.run(command)
        if result.returncode != 0:
            print("  ERROR: ffmpeg conversion failed")
            skipped.append((source.name, "ffmpeg failure"))
            continue

        kept.append({"audio_file": output_name, "transcript": transcript})
        print(f"  -> {output_name}")

    with metadata_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="|", quoting=csv.QUOTE_MINIMAL)
        for item in kept:
            writer.writerow([item["audio_file"], item["transcript"], item["transcript"]])

    print()
    print("=" * 80)
    print("DATASET PREPARATION COMPLETE")
    print("=" * 80)
    print(f"Input clips       : {len(rows)}")
    print(f"Prepared clips    : {len(kept)}")
    print(f"Skipped clips     : {len(skipped)}")
    print(f"Dataset directory : {dataset_dir}")
    print(f"Audio directory   : {wavs_dir}")
    print(f"Metadata          : {metadata_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
