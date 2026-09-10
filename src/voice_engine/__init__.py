"""Voice Cloning Engine -- a reusable local XTTS-v2 voice cloning engine.

This package wraps XTTS-v2 (via the maintained `coqui-tts` package) with:
  - reproducible checkpoint loading and compatibility verification
  - speaker-conditioning latent caching
  - a synthesis API usable from Python, a CLI, or a local socket server

It does not ship any voice data, model weights, or trained checkpoints --
see the top-level README for how to obtain those yourself.
"""

from .config import EngineConfig
from .engine import VoiceCloningEngine

__version__ = "0.1.0"

__all__ = ["EngineConfig", "VoiceCloningEngine", "__version__"]
