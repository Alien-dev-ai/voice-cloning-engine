"""Minimal end-to-end example: clone a voice from one reference recording.

This uses the high-level VoiceCloningEngine API directly rather than the
CLI, as a starting point for your own scripts.

Before running, supply your OWN legally-authorized reference recording and
a downloaded XTTS-v2 checkpoint (see the top-level README's "Model Setup"
and "Reference Audio" sections) -- do NOT run this against someone else's
voice without their consent.

Usage:
    python examples/quickstart.py \\
        --config path/to/config.json --vocab path/to/vocab.json \\
        --checkpoint path/to/model.pth \\
        --reference path/to/your/reference.wav \\
        --output output/quickstart.wav
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from voice_engine.config import EngineConfig  # noqa: E402
from voice_engine.engine import VoiceCloningEngine  # noqa: E402

TEXT = (
    "Hello. This voice was generated from a reference recording using "
    "XTTS version two."
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True, help="Path to XTTS-v2 config.json")
    parser.add_argument("--vocab", type=Path, required=True, help="Path to XTTS-v2 vocab.json")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to a model checkpoint (.pth)")
    parser.add_argument("--reference", type=Path, required=True, help="Path to YOUR OWN reference voice WAV")
    parser.add_argument("--output", type=Path, default=Path("output/quickstart.wav"))
    parser.add_argument("--text", default=TEXT)
    args = parser.parse_args()

    print("=" * 60)
    print("VOICE CLONE QUICKSTART")
    print("=" * 60)

    config = EngineConfig(
        xtts_config=args.config,
        xtts_vocab=args.vocab,
        checkpoint=args.checkpoint,
        reference_audio=args.reference,
    )
    print(f"Reference voice : {config.reference_audio}")
    print(f"Device          : {config.device}")
    print()

    print("Loading model...")
    t0 = time.time()
    engine = VoiceCloningEngine(config).load()
    print(f"Loaded in {time.time() - t0:.2f}s")
    print()

    print(f'Generating: "{args.text}"')
    t0 = time.time()
    output_path = engine.synthesize_to_file(args.text, args.output)
    print(f"Generated in {time.time() - t0:.2f}s")
    print()

    print("=" * 60)
    print(f"Output: {output_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
