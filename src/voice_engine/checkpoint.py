"""Checkpoint loading, key-cleaning, and compatibility verification.

XTTS-v2 checkpoints show up in a few different shapes depending on how they
were saved (a raw state dict, or a dict wrapping it under a "model" or
"state_dict" key), and Coqui's training/checkpointing code adds prefixes
("model.", "xtts.") that the inference-time `Xtts` module doesn't expect.
This module centralizes the prefix-stripping and compatibility-checking
logic that was previously copy-pasted, near-identically, across every
inference/evaluation script in this project.

It also encodes a real bug found while fine-tuning XTTS-v2 for this project:
a training config that copies only a hand-picked whitelist of fields out of
the pretrained checkpoint's `model_args` can silently miss
`gpt_use_perceiver_resampler`. That flag controls whether the GPT model is
built with a `conditioning_perceiver` submodule at all -- drop it, and
fine-tuning quietly produces a checkpoint with a *different* architecture
than the one used at inference time, leaving `gpt.conditioning_perceiver.*`
at random initialization forever. The resulting audio can still look "mostly
fine" by raw key-overlap percentage (98%+) while the speaker-conditioning
path is effectively noise. `check_compatibility` below treats any missing
`gpt.*` / `hifigan_decoder.*` key as suspicious for exactly this reason, and
`load_pretrained_model_args` exists so training code inherits the *complete*
set of architecture fields instead of re-introducing a whitelist.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Set

import torch

_PREFIXES_TO_STRIP = ("module.", "model.", "xtts.")


def clean_state_dict(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Strip known training/checkpointing prefixes from state dict keys."""
    cleaned: Dict[str, Any] = {}
    for key, value in state_dict.items():
        new_key = key
        changed = True
        while changed:
            changed = False
            for prefix in _PREFIXES_TO_STRIP:
                if new_key.startswith(prefix):
                    new_key = new_key[len(prefix):]
                    changed = True
        cleaned[new_key] = value
    return cleaned


def extract_state_dict(checkpoint: Any) -> Dict[str, Any]:
    """Pull the actual weights out of whatever container torch.load returned."""
    if not isinstance(checkpoint, dict):
        return checkpoint
    if "model" in checkpoint:
        return checkpoint["model"]
    if "state_dict" in checkpoint:
        return checkpoint["state_dict"]
    return checkpoint


def load_state_dict_from_checkpoint(checkpoint_path: Path, mmap: bool = True) -> Dict[str, Any]:
    """Load a checkpoint file and return a cleaned, ready-to-load state dict."""
    checkpoint = torch.load(
        str(checkpoint_path), map_location="cpu", weights_only=False, mmap=mmap
    )
    return clean_state_dict(extract_state_dict(checkpoint))


@dataclass
class CompatibilityReport:
    matching_keys: Set[str]
    missing_keys: Set[str]
    unexpected_keys: Set[str]
    match_percentage: float
    suspicious_missing: List[str] = field(default_factory=list)

    @property
    def is_safe(self) -> bool:
        return self.match_percentage >= 80.0 and not self.suspicious_missing

    def raise_if_unsafe(self, min_match_percentage: float = 80.0) -> None:
        """Raise RuntimeError if this checkpoint should not be trusted.

        A high raw match percentage alone is not sufficient: see module
        docstring. Any missing GPT/HiFi-GAN decoder key fails loudly here
        even if the overall percentage looks fine.
        """
        if self.match_percentage < min_match_percentage:
            raise RuntimeError(
                f"Checkpoint compatibility too low: only "
                f"{self.match_percentage:.2f}% of model keys match. This "
                "checkpoint is not compatible with the current inference "
                "architecture."
            )
        if self.suspicious_missing:
            raise RuntimeError(
                "Checkpoint is missing GPT/HiFi-GAN decoder keys that would "
                "be randomly initialized at inference -- this is the exact "
                "failure mode caused by dropping `gpt_use_perceiver_resampler` "
                f"during training. Missing: {sorted(self.suspicious_missing)}"
            )


def check_compatibility(model, state_dict: Dict[str, Any]) -> CompatibilityReport:
    """Compare a cleaned state dict against a model's expected keys."""
    model_keys = set(model.state_dict().keys())
    checkpoint_keys = set(state_dict.keys())

    matching = model_keys & checkpoint_keys
    missing = model_keys - checkpoint_keys
    unexpected = checkpoint_keys - model_keys

    match_percentage = len(matching) / max(len(model_keys), 1) * 100
    suspicious_missing = [
        k for k in missing if k.startswith("gpt.") or k.startswith("hifigan_decoder.")
    ]

    return CompatibilityReport(
        matching_keys=matching,
        missing_keys=missing,
        unexpected_keys=unexpected,
        match_percentage=match_percentage,
        suspicious_missing=suspicious_missing,
    )


def load_pretrained_model_args(checkpoint_path: Path) -> Dict[str, Any]:
    """Extract the *complete* `model_args` dict from a pretrained XTTS checkpoint.

    Use this as the base when building a training config (e.g. `GPTArgs`),
    overriding only genuinely training-specific fields (paths, batch size,
    loss weights) -- never re-introduce a hand-picked whitelist of
    architecture fields. See module docstring for why that matters.
    """
    checkpoint = torch.load(
        str(checkpoint_path), map_location="cpu", weights_only=False, mmap=True
    )
    return checkpoint["config"].model_args.to_dict()
