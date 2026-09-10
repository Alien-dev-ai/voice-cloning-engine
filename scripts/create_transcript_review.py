"""Write a plain-text, human-readable review sheet of every segment transcript.

Usage:
    python scripts/create_transcript_review.py --data-dir data
"""
import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Dataset root directory")
    args = parser.parse_args()

    segments = args.data_dir / "segments"
    transcriptions = args.data_dir / "transcriptions"
    output = args.data_dir / "transcript_review.txt"

    files = sorted(segments.glob("*.wav"))

    with output.open("w", encoding="utf-8") as out:
        out.write("=" * 90 + "\n")
        out.write("TRANSCRIPT REVIEW\n")
        out.write("=" * 90 + "\n\n")

        for index, wav in enumerate(files, start=1):
            txt = transcriptions / f"{wav.stem}.txt"
            transcript = txt.read_text(encoding="utf-8").strip() if txt.exists() else "[MISSING TRANSCRIPT]"

            out.write(f"[{index:02d}/{len(files)}]\n")
            out.write(f"AUDIO: {wav}\n")
            out.write("TEXT:\n")
            out.write(transcript + "\n")
            out.write("\n" + "-" * 90 + "\n\n")

    print(f"Created: {output}")


if __name__ == "__main__":
    main()
