"""Generate the same test sentence from multiple checkpoints for side-by-side comparison.

Useful for comparing the stock pretrained model against one or more
fine-tuned checkpoints (e.g. different training epochs) using identical
text and generation settings.

Usage:
    python scripts/evaluate_checkpoints.py \\
        --config path/to/config.json --vocab path/to/vocab.json \\
        --reference path/to/your/reference.wav \\
        --checkpoint pretrained=path/to/model.pth \\
        --checkpoint epoch_50=path/to/checkpoint_50.pth \\
        --checkpoint best=path/to/best_model.pth \\
        --output-dir output/evaluation

Each --checkpoint is "label=path"; output files are named
"<index>_<label>.wav" in --output-dir.
"""
import argparse
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from voice_engine.config import EngineConfig, default_device  # noqa: E402
from voice_engine.engine import VoiceCloningEngine  # noqa: E402

DEFAULT_TEST_TEXT = (
    "Hello, this is a test of my voice. I am speaking slowly and clearly "
    "so that we can properly evaluate the quality of the speech and the "
    "characteristics of the voice."
)


def parse_checkpoint_arg(value: str) -> tuple:
    if "=" not in value:
        raise argparse.ArgumentTypeError(f"Expected 'label=path', got: {value}")
    label, path = value.split("=", 1)
    return label, Path(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True, help="Path to XTTS-v2 config.json")
    parser.add_argument("--vocab", type=Path, required=True, help="Path to XTTS-v2 vocab.json")
    parser.add_argument("--reference", type=Path, required=True, help="Path to your reference voice WAV")
    parser.add_argument(
        "--checkpoint", type=parse_checkpoint_arg, action="append", required=True,
        dest="checkpoints", help="label=path/to/checkpoint.pth (repeatable)",
    )
    parser.add_argument("--text", default=DEFAULT_TEST_TEXT, help="Test sentence, identical across all checkpoints")
    parser.add_argument("--output-dir", type=Path, default=Path("output/evaluation"))
    parser.add_argument("--device", default=None, help="cpu | cuda | mps (default: auto-detect)")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("CHECKPOINT EVALUATION")
    print("=" * 80)
    print(f"Reference audio : {args.reference}")
    print(f"Test text       : {args.text!r}")
    print(f"Checkpoints     : {len(args.checkpoints)}")
    print()

    results = []
    for index, (label, checkpoint_path) in enumerate(args.checkpoints, start=1):
        print(f"[{index}/{len(args.checkpoints)}] {label} ({checkpoint_path})")
        try:
            config = EngineConfig(
                xtts_config=args.config,
                xtts_vocab=args.vocab,
                checkpoint=checkpoint_path,
                reference_audio=args.reference,
                device=args.device or default_device(),
            )
            engine = VoiceCloningEngine(config).load()
            output_path = args.output_dir / f"{index:02d}_{label}.wav"
            engine.synthesize_to_file(args.text, output_path)
            print(f"  -> {output_path}")
            results.append((label, output_path, "ok"))
        except Exception as e:
            print(f"  FAILED: {type(e).__name__}: {e}")
            traceback.print_exc()
            results.append((label, None, str(e)))
        print()

    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)
    for label, output_path, status in results:
        print(f"  {label:20} {status if output_path is None else output_path}")


if __name__ == "__main__":
    main()
