"""Command-line interface for the voice cloning engine.

    voice-engine generate \\
        --config path/to/config.json --vocab path/to/vocab.json \\
        --checkpoint path/to/model.pth --reference path/to/your/reference.wav \\
        --text "Hello there." --output output/hello.wav

    voice-engine serve --reference path/to/your/reference.wav

Every option can also be set via a `VOICE_ENGINE_*` environment variable
instead (see voice_engine.config.EngineConfig); CLI flags take precedence.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import EngineConfig
from .engine import VoiceCloningEngine


def _add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, default=None, help="Path to the XTTS-v2 config.json")
    parser.add_argument("--vocab", type=Path, default=None, help="Path to the XTTS-v2 vocab.json")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to a model checkpoint (.pth)")
    parser.add_argument("--reference", type=Path, default=None, help="Path to your reference voice WAV")
    parser.add_argument("--device", default=None, help="cpu | cuda | mps (default: auto-detect)")


def _config_from_args(args: argparse.Namespace) -> EngineConfig:
    return EngineConfig.from_env(
        xtts_config=args.config,
        xtts_vocab=args.vocab,
        checkpoint=args.checkpoint,
        reference_audio=args.reference,
        device=args.device,
    )


def cmd_generate(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    engine = VoiceCloningEngine(config).load()
    output_path = engine.synthesize_to_file(args.text, args.output)
    print(f"Wrote {output_path}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from . import server

    overrides = {}
    if args.socket:
        overrides["socket_path"] = args.socket
    config = _config_from_args(args)
    if overrides:
        config.socket_path = overrides["socket_path"]

    server.serve(config)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voice-engine",
        description="Local XTTS-v2 voice cloning engine.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    gen = subparsers.add_parser("generate", help="Synthesize speech from text using a reference voice")
    _add_model_args(gen)
    gen.add_argument("--text", required=True, help="Text to synthesize")
    gen.add_argument("--output", type=Path, default=Path("output/generated.wav"), help="Output WAV path")
    gen.set_defaults(func=cmd_generate)

    serve_p = subparsers.add_parser("serve", help="Start the persistent local synthesis server")
    _add_model_args(serve_p)
    serve_p.add_argument("--socket", default=None, help="Unix socket path (default: /tmp/voice_engine_worker.sock)")
    serve_p.set_defaults(func=cmd_serve)

    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
