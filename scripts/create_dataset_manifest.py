"""Build a review manifest CSV pairing each segmented clip with its transcript.

Reads `<data-dir>/segments/*.wav` and `<data-dir>/transcriptions/*.txt`,
writes `<data-dir>/dataset_manifest.csv` with every clip marked "REVIEW" --
use review_dataset.py next to correct transcripts and mark each clip
KEEP / EDIT / REJECT.

Usage:
    python scripts/create_dataset_manifest.py --data-dir data
"""
import argparse
import csv
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Dataset root directory")
    args = parser.parse_args()

    segments = args.data_dir / "segments"
    transcriptions = args.data_dir / "transcriptions"
    output = args.data_dir / "dataset_manifest.csv"

    files = sorted(segments.glob("*.wav"))
    if not files:
        raise SystemExit(f"ERROR: No WAV files found in {segments}")

    rows = []
    for wav in files:
        txt = transcriptions / f"{wav.stem}.txt"
        transcript = txt.read_text(encoding="utf-8").strip() if txt.exists() else ""
        rows.append({"audio_file": str(wav), "transcript": transcript, "status": "REVIEW"})

    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["audio_file", "transcript", "status"])
        writer.writeheader()
        writer.writerows(rows)

    print("=" * 70)
    print("DATASET MANIFEST")
    print("=" * 70)
    print(f"Audio clips : {len(rows)}")
    print(f"Manifest    : {output}")
    print()
    print("Every clip has been marked REVIEW.")
    print("Run review_dataset.py to correct transcripts and assign KEEP / EDIT / REJECT.")
    print("=" * 70)


if __name__ == "__main__":
    main()
