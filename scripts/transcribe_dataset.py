"""Auto-transcribe segmented reference-voice clips with Whisper.

Expects `<data-dir>/segments/*.wav` (see review_dataset.py / your own
segmentation step) and writes one `.txt` transcript per clip into
`<data-dir>/transcriptions/`. Requires the `whisper` CLI (openai-whisper) on
PATH -- see requirements.txt.

Usage:
    python scripts/transcribe_dataset.py --data-dir data
"""
import argparse
import subprocess
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Dataset root directory")
    parser.add_argument("--model", default="small", help="Whisper model size")
    parser.add_argument("--language", default="en")
    args = parser.parse_args()

    segments = args.data_dir / "segments"
    output = args.data_dir / "transcriptions"
    output.mkdir(parents=True, exist_ok=True)

    files = sorted(segments.glob("*.wav"))
    if not files:
        raise SystemExit(f"No WAV files found in {segments}")

    print("=" * 70)
    print("REFERENCE-AUDIO TRANSCRIPTION")
    print("=" * 70)
    print(f"Found {len(files)} audio clips")
    print()

    for index, wav in enumerate(files, start=1):
        txt = output / f"{wav.stem}.txt"
        print(f"[{index}/{len(files)}] {wav.name}")

        if txt.exists() and txt.read_text(encoding="utf-8").strip():
            print("  Already transcribed -- skipping")
            continue

        command = [
            "whisper",
            str(wav),
            "--model", args.model,
            "--language", args.language,
            "--task", "transcribe",
            "--output_dir", str(output),
            "--output_format", "txt",
            "--fp16", "False",
        ]
        subprocess.run(command, check=True)

        generated = output / f"{wav.stem}.txt"
        if generated.exists():
            print(f"  -> {generated.read_text(encoding='utf-8').strip()}")
        else:
            print("  WARNING: transcription file was not created")

    print()
    print("=" * 70)
    print("TRANSCRIPTION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
