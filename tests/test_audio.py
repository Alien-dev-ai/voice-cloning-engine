"""Audio analysis/IO tests using synthetic waveforms -- no model required."""
import math

import torch

from voice_engine.audio import analyze_audio, save_audio


def _sine(duration_seconds: float, sample_rate: int = 24000, amplitude: float = 0.5):
    n = int(duration_seconds * sample_rate)
    t = torch.arange(n, dtype=torch.float32) / sample_rate
    return amplitude * torch.sin(2 * math.pi * 220.0 * t)


def test_analyze_audio_reports_duration_and_peak():
    wav = _sine(2.0, sample_rate=24000, amplitude=0.5)
    analysis = analyze_audio(wav, sample_rate=24000)

    assert analysis.num_samples == wav.numel()
    assert abs(analysis.duration_seconds - 2.0) < 1e-6
    assert 0.4 < analysis.peak <= 0.5
    assert not analysis.has_nan
    assert not analysis.has_inf
    assert not analysis.is_silent
    analysis.raise_if_invalid()  # should not raise


def test_analyze_audio_flags_silence():
    wav = torch.zeros(24000)
    analysis = analyze_audio(wav, sample_rate=24000)
    assert analysis.is_silent
    try:
        analysis.raise_if_invalid()
        assert False, "expected RuntimeError for silent audio"
    except RuntimeError:
        pass


def test_analyze_audio_flags_nan():
    wav = torch.full((1000,), float("nan"))
    analysis = analyze_audio(wav, sample_rate=24000)
    assert analysis.has_nan
    try:
        analysis.raise_if_invalid()
        assert False, "expected RuntimeError for NaN audio"
    except RuntimeError:
        pass


def test_analyze_audio_flags_inf():
    wav = torch.full((1000,), float("inf"))
    analysis = analyze_audio(wav, sample_rate=24000)
    assert analysis.has_inf


def test_analyze_audio_warns_on_short_output():
    wav = _sine(0.3)
    analysis = analyze_audio(wav, sample_rate=24000)
    assert any("short" in w for w in analysis.warnings)


def test_save_audio_roundtrip(tmp_path):
    import torchaudio

    wav = _sine(1.0, sample_rate=24000, amplitude=0.3)
    output_path = tmp_path / "out.wav"

    saved_path = save_audio(wav, output_path, sample_rate=24000)
    assert saved_path == output_path
    assert output_path.exists()

    loaded, sr = torchaudio.load(str(output_path))
    assert sr == 24000
    assert loaded.shape[0] == 1  # mono
    assert abs(loaded.shape[1] - wav.numel()) <= 1  # allow for encoder rounding


def test_save_audio_creates_parent_directories(tmp_path):
    wav = _sine(0.5)
    output_path = tmp_path / "nested" / "dir" / "out.wav"
    save_audio(wav, output_path, sample_rate=24000)
    assert output_path.exists()
