"""Interactive CLI to review each segmented clip and finalize its transcript.

For each row in `<data-dir>/dataset_manifest.csv`: play the audio, edit the
Whisper-generated transcript if needed, and mark it KEEP / REJECT. Progress
is saved to the manifest after every action, so the review can be resumed at
any time.

Playback uses macOS's `afplay`; on Linux/Windows, skip the [p] option or
substitute your platform's player.

Usage:
    python scripts/review_dataset.py --data-dir data
"""
import argparse
import csv
import subprocess
from pathlib import Path

FIELDS = ["audio_file", "transcript", "status"]


def save(manifest_path: Path, rows: list) -> None:
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def play_audio(path: Path) -> None:
    print("\nPlaying audio...")
    try:
        subprocess.run(["afplay", str(path)], check=False)
    except (KeyboardInterrupt, FileNotFoundError) as e:
        print(f"\nPlayback unavailable or interrupted: {e}")


def print_header(index: int, total: int) -> None:
    print("\n" + "=" * 90)
    print(f"CLIP {index + 1}/{total}")
    print("=" * 90)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Dataset root directory")
    args = parser.parse_args()

    manifest_path = args.data_dir / "dataset_manifest.csv"
    if not manifest_path.exists():
        raise SystemExit(f"ERROR: {manifest_path} not found. Run create_dataset_manifest.py first.")

    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    total = len(rows)
    for i, row in enumerate(rows):
        print_header(i, total)

        audio = Path(row["audio_file"])
        print(f"Audio: {audio.name}")
        print(f"\nCurrent transcript:\n{row['transcript']}")
        print(f"\nCurrent status: {row['status']}")

        while True:
            print("\nOptions:")
            print("  [p] Play audio")
            print("  [e] Edit transcript")
            print("  [k] Keep transcript")
            print("  [r] Reject clip")
            print("  [s] Skip for now")
            print("  [q] Quit and save")

            choice = input("\nChoice: ").strip().lower()

            if choice == "p":
                if audio.exists():
                    play_audio(audio)
                else:
                    print(f"ERROR: Audio file not found: {audio}")

            elif choice == "e":
                print("\nEnter the EXACT words spoken in the audio.")
                print("You can enter multiple lines. Finish with a blank line.\n")
                lines = []
                while True:
                    line = input()
                    if line == "":
                        break
                    lines.append(line)
                transcript = "\n".join(lines).strip()
                if not transcript:
                    print("Transcript cannot be empty.")
                    continue
                row["transcript"] = transcript
                row["status"] = "EDIT"
                save(manifest_path, rows)
                print("\nTranscript updated and saved.")

            elif choice == "k":
                row["status"] = "KEEP"
                save(manifest_path, rows)
                print("Marked KEEP.")
                break

            elif choice == "r":
                row["status"] = "REJECT"
                save(manifest_path, rows)
                print("Marked REJECT.")
                break

            elif choice == "s":
                print("Skipped.")
                break

            elif choice == "q":
                save(manifest_path, rows)
                print("\nProgress saved. Exiting.")
                return

            else:
                print("Invalid option.")

    save(manifest_path, rows)

    print("\n" + "=" * 90)
    print("DATASET REVIEW COMPLETE")
    print("=" * 90)

    counts: dict = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    for status, count in sorted(counts.items()):
        print(f"{status:8}: {count}")


if __name__ == "__main__":
    main()
