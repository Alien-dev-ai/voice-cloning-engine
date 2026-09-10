"""Configuration for the voice cloning engine.

Nothing in this module is hardcoded to a specific machine, user, or dataset.
Every path is resolved from, in order of precedence: explicit constructor
arguments, then `VOICE_ENGINE_*` environment variables, then (for a couple of
genuinely generic conveniences, like the OS-appropriate model cache
directory) a portable default that assumes nothing about *where* you keep
your model or audio.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch


def default_device() -> str:
    """Pick the best available device: CUDA > Apple MPS > CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def default_model_cache_dir() -> Path:
    """Where `coqui-tts` downloads pretrained models, on this OS.

    This is a portable helper (macOS/Linux/Windows all resolve differently)
    rather than a hardcoded path — see `trainer.io.get_user_data_dir`.
    """
    from trainer.io import get_user_data_dir

    return Path(get_user_data_dir("tts"))


def _env_path(name: str) -> Optional[Path]:
    value = os.environ.get(name)
    return Path(value).expanduser() if value else None


@dataclass
class EngineConfig:
    """Everything the engine needs to load a checkpoint and run inference.

    Required paths point at files you obtain yourself (see README "Model
    Setup"): the XTTS-v2 `config.json` and `vocab.json` that ship with the
    pretrained model, and a checkpoint `.pth` (the stock pretrained
    checkpoint, or your own fine-tuned one).

    Recognized environment variables (all optional, all overridable by
    constructor arguments):
        VOICE_ENGINE_CONFIG           -> xtts_config
        VOICE_ENGINE_VOCAB            -> xtts_vocab
        VOICE_ENGINE_CHECKPOINT       -> checkpoint
        VOICE_ENGINE_REFERENCE_AUDIO  -> reference_audio
        VOICE_ENGINE_OUTPUT_DIR       -> output_dir
        VOICE_ENGINE_DEVICE           -> device
        VOICE_ENGINE_SOCKET           -> socket_path
    """

    xtts_config: Path
    xtts_vocab: Path
    checkpoint: Path
    reference_audio: Optional[Path] = None
    output_dir: Path = field(default_factory=lambda: Path("output"))
    device: str = field(default_factory=default_device)
    language: str = "en"
    sample_rate: int = 24000
    socket_path: str = "/tmp/voice_engine_worker.sock"

    def __post_init__(self) -> None:
        self.xtts_config = Path(self.xtts_config).expanduser()
        self.xtts_vocab = Path(self.xtts_vocab).expanduser()
        self.checkpoint = Path(self.checkpoint).expanduser()
        if self.reference_audio is not None:
            self.reference_audio = Path(self.reference_audio).expanduser()
        self.output_dir = Path(self.output_dir).expanduser()

    @classmethod
    def from_env(cls, **overrides) -> "EngineConfig":
        """Build a config from `VOICE_ENGINE_*` env vars, then apply overrides.

        Raises ValueError if a required path is missing from both the
        environment and `overrides`.
        """
        values: dict = {
            "xtts_config": _env_path("VOICE_ENGINE_CONFIG"),
            "xtts_vocab": _env_path("VOICE_ENGINE_VOCAB"),
            "checkpoint": _env_path("VOICE_ENGINE_CHECKPOINT"),
            "reference_audio": _env_path("VOICE_ENGINE_REFERENCE_AUDIO"),
        }
        if os.environ.get("VOICE_ENGINE_OUTPUT_DIR"):
            values["output_dir"] = _env_path("VOICE_ENGINE_OUTPUT_DIR")
        if os.environ.get("VOICE_ENGINE_DEVICE"):
            values["device"] = os.environ["VOICE_ENGINE_DEVICE"]
        if os.environ.get("VOICE_ENGINE_SOCKET"):
            values["socket_path"] = os.environ["VOICE_ENGINE_SOCKET"]

        values.update({k: v for k, v in overrides.items() if v is not None})
        values = {k: v for k, v in values.items() if v is not None}

        missing = [k for k in ("xtts_config", "xtts_vocab", "checkpoint") if k not in values]
        if missing:
            raise ValueError(
                "Missing required configuration: "
                + ", ".join(missing)
                + ". Pass them explicitly, or set the matching VOICE_ENGINE_* "
                "environment variable (see EngineConfig docstring)."
            )
        return cls(**values)

    def validate(self, require_reference_audio: bool = False) -> None:
        """Raise FileNotFoundError for any required path that doesn't exist."""
        required = [
            (self.xtts_config, "XTTS config.json"),
            (self.xtts_vocab, "XTTS vocab.json"),
            (self.checkpoint, "model checkpoint"),
        ]
        if require_reference_audio:
            required.append((self.reference_audio, "reference audio"))

        for path, label in required:
            if path is None:
                raise FileNotFoundError(f"{label} was not provided.")
            if not path.exists():
                raise FileNotFoundError(f"{label} not found: {path}")
