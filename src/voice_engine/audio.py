"""Audio analysis and I/O helpers used around synthesis.

These are sanity checks and save/load utilities for waveform tensors, not a
DSP library -- resampling/format conversion for building a training dataset
lives in scripts/ (see scripts/prepare_dataset.py), which shells out to
ffmpeg the same way this project always has.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import torch
import torchaudio


@dataclass
class AudioAnalysis:
    num_samples: int
    sample_rate: int
    duration_seconds: float
    peak: float
    mean: float
    std: float
    has_nan: bool
    has_inf: bool
    is_silent: bool
    warnings: List[str] = field(default_factory=list)

    def raise_if_invalid(self) -> None:
        """Raise RuntimeError if the audio is unusable (NaN/Inf/silent)."""
        if self.has_nan:
            raise RuntimeError("Generated audio contains NaN values.")
        if self.has_inf:
            raise RuntimeError("Generated audio contains infinite values.")
        if self.is_silent:
            raise RuntimeError("Generated audio is essentially silent.")


def analyze_audio(wav, sample_rate: int, silence_threshold: float = 1e-6) -> AudioAnalysis:
    """Sanity-check a generated waveform before treating it as valid output."""
    wav_tensor = wav if isinstance(wav, torch.Tensor) else torch.tensor(wav, dtype=torch.float32)
    wav_tensor = wav_tensor.float()

    num_samples = wav_tensor.numel()
    duration = num_samples / sample_rate if sample_rate else 0.0
    peak = wav_tensor.abs().max().item() if num_samples else 0.0

    has_nan = bool(torch.isnan(wav_tensor).any())
    has_inf = bool(torch.isinf(wav_tensor).any())
    is_silent = peak < silence_threshold

    warnings = []
    if duration < 1.0:
        warnings.append(f"very short output ({duration:.2f}s) -- check the input text")

    return AudioAnalysis(
        num_samples=num_samples,
        sample_rate=sample_rate,
        duration_seconds=duration,
        peak=peak,
        mean=wav_tensor.mean().item() if num_samples else 0.0,
        std=wav_tensor.std().item() if num_samples else 0.0,
        has_nan=has_nan,
        has_inf=has_inf,
        is_silent=is_silent,
        warnings=warnings,
    )


def save_audio(wav, output_path: Path, sample_rate: int) -> Path:
    """Save a 1-D or 2-D waveform tensor (or array) as a WAV file."""
    wav_tensor = wav if isinstance(wav, torch.Tensor) else torch.tensor(wav, dtype=torch.float32)
    wav_tensor = wav_tensor.float()
    if wav_tensor.dim() == 1:
        wav_tensor = wav_tensor.unsqueeze(0)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torchaudio.save(str(output_path), wav_tensor, sample_rate)
    return output_path
