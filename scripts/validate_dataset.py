"""Validate every clip in the manifest (duration, sample rate, channels, transcript).

Writes `<data-dir>/dataset_validation.csv` and prints a PASS/REVIEW/FAIL
summary per clip.

Usage:
    python scripts/validate_dataset.py --data-dir data
"""
import argparse
import csv
import wave
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Dataset root directory")
    args = parser.parse_args()

    manifest_path = args.data_dir / "dataset_manifest.csv"
    output_path = args.data_dir / "dataset_validation.csv"

    if not manifest_path.exists():
        raise SystemExit(f"ERROR: {manifest_path} not found. Run create_dataset_manifest.py first.")

    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    results = []
    for row in rows:
        audio_path = Path(row["audio_file"])
        transcript = row["transcript"].strip()
        status = row["status"].strip()

        result = {
            "audio_file": str(audio_path),
            "duration_sec": "",
            "sample_rate": "",
            "channels": "",
            "sample_width_bits": "",
            "transcript_chars": len(transcript),
            "manifest_status": status,
            "validation": "UNKNOWN",
            "reason": "",
        }

        if not audio_path.exists():
            result["validation"] = "FAIL"
            result["reason"] = "Audio file does not exist"
            results.append(result)
            continue

        try:
            with wave.open(str(audio_path), "rb") as wav:
                frames = wav.getnframes()
                sample_rate = wav.getframerate()
                channels = wav.getnchannels()
                sample_width = wav.getsampwidth()
                duration = frames / sample_rate if sample_rate else 0

            result["duration_sec"] = round(duration, 3)
            result["sample_rate"] = sample_rate
            result["channels"] = channels
            result["sample_width_bits"] = sample_width * 8

            problems = []
            if duration < 1.0:
                problems.append("too short (<1 sec)")
            if not transcript:
                problems.append("missing transcript")
            if sample_rate not in (16000, 22050, 24000, 44100, 48000):
                problems.append(f"unusual sample rate ({sample_rate} Hz)")
            if channels != 1:
                problems.append("not mono")

            if problems:
                result["validation"] = "REVIEW"
                result["reason"] = "; ".join(problems)
            else:
                result["validation"] = "PASS"
                result["reason"] = "OK"

        except Exception as e:
            result["validation"] = "FAIL"
            result["reason"] = f"Could not read WAV: {e}"

        results.append(result)

    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()) if results else [])
        writer.writeheader()
        writer.writerows(results)

    print()
    print("=" * 80)
    print("AUDIO DATASET VALIDATION")
    print("=" * 80)

    passed = review = failed = 0
    total_duration = 0.0
    for result in results:
        duration = float(result["duration_sec"] or 0)
        total_duration += duration
        if result["validation"] == "PASS":
            passed += 1
        elif result["validation"] == "REVIEW":
            review += 1
        else:
            failed += 1
        print(
            f"{result['validation']:6} | {duration:6.2f}s | "
            f"{str(result['sample_rate']):>5} Hz | {result['channels']} ch | "
            f"{Path(result['audio_file']).name}"
        )

    print()
    print("-" * 80)
    print(f"Total clips     : {len(results)}")
    print(f"PASS            : {passed}")
    print(f"REVIEW          : {review}")
    print(f"FAIL            : {failed}")
    print(f"Total duration  : {total_duration:.2f} seconds ({total_duration / 60:.2f} minutes)")
    print()
    print(f"Validation file : {output_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
