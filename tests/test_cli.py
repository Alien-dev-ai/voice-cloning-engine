"""CLI argument-parsing tests. Does not load a model or touch the network."""
from pathlib import Path

from voice_engine.cli import build_parser, cmd_generate, cmd_serve


def test_generate_subcommand_parses_required_args():
    parser = build_parser()
    args = parser.parse_args(["generate", "--text", "hello"])
    assert args.command == "generate"
    assert args.text == "hello"
    assert args.output == Path("output/generated.wav")
    assert args.func is cmd_generate


def test_generate_subcommand_accepts_model_overrides():
    parser = build_parser()
    args = parser.parse_args([
        "generate", "--text", "hi",
        "--config", "c.json", "--vocab", "v.json", "--checkpoint", "m.pth",
        "--reference", "ref.wav", "--device", "cpu", "--output", "out.wav",
    ])
    assert args.config == Path("c.json")
    assert args.vocab == Path("v.json")
    assert args.checkpoint == Path("m.pth")
    assert args.reference == Path("ref.wav")
    assert args.device == "cpu"
    assert args.output == Path("out.wav")


def test_serve_subcommand_parses():
    parser = build_parser()
    args = parser.parse_args(["serve", "--reference", "ref.wav", "--socket", "/tmp/test.sock"])
    assert args.command == "serve"
    assert args.socket == "/tmp/test.sock"
    assert args.func is cmd_serve


def test_missing_command_is_required():
    import pytest

    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args([])
