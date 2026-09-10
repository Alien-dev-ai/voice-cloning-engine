"""Config resolution/validation tests -- no model or network access required."""
import os

import pytest

from voice_engine.config import EngineConfig, default_device


def test_default_device_returns_supported_value():
    assert default_device() in {"cpu", "cuda", "mps"}


def test_from_env_raises_when_required_paths_missing(monkeypatch):
    for name in ("VOICE_ENGINE_CONFIG", "VOICE_ENGINE_VOCAB", "VOICE_ENGINE_CHECKPOINT"):
        monkeypatch.delenv(name, raising=False)

    with pytest.raises(ValueError):
        EngineConfig.from_env()


def test_from_env_reads_environment_variables(tmp_path, monkeypatch):
    config_path = tmp_path / "config.json"
    vocab_path = tmp_path / "vocab.json"
    checkpoint_path = tmp_path / "model.pth"
    for p in (config_path, vocab_path, checkpoint_path):
        p.touch()

    monkeypatch.setenv("VOICE_ENGINE_CONFIG", str(config_path))
    monkeypatch.setenv("VOICE_ENGINE_VOCAB", str(vocab_path))
    monkeypatch.setenv("VOICE_ENGINE_CHECKPOINT", str(checkpoint_path))
    monkeypatch.delenv("VOICE_ENGINE_REFERENCE_AUDIO", raising=False)

    config = EngineConfig.from_env()
    config.validate()

    assert config.xtts_config == config_path
    assert config.xtts_vocab == vocab_path
    assert config.checkpoint == checkpoint_path


def test_constructor_overrides_take_precedence_over_env(tmp_path, monkeypatch):
    env_checkpoint = tmp_path / "env_model.pth"
    override_checkpoint = tmp_path / "override_model.pth"
    config_path = tmp_path / "config.json"
    vocab_path = tmp_path / "vocab.json"
    for p in (env_checkpoint, override_checkpoint, config_path, vocab_path):
        p.touch()

    monkeypatch.setenv("VOICE_ENGINE_CONFIG", str(config_path))
    monkeypatch.setenv("VOICE_ENGINE_VOCAB", str(vocab_path))
    monkeypatch.setenv("VOICE_ENGINE_CHECKPOINT", str(env_checkpoint))

    config = EngineConfig.from_env(checkpoint=override_checkpoint)
    assert config.checkpoint == override_checkpoint


def test_validate_raises_for_missing_file(tmp_path):
    config = EngineConfig(
        xtts_config=tmp_path / "missing_config.json",
        xtts_vocab=tmp_path / "missing_vocab.json",
        checkpoint=tmp_path / "missing_checkpoint.pth",
    )
    with pytest.raises(FileNotFoundError):
        config.validate()


def test_validate_requires_reference_audio_only_when_asked(tmp_path):
    config_path = tmp_path / "config.json"
    vocab_path = tmp_path / "vocab.json"
    checkpoint_path = tmp_path / "model.pth"
    for p in (config_path, vocab_path, checkpoint_path):
        p.touch()

    config = EngineConfig(xtts_config=config_path, xtts_vocab=vocab_path, checkpoint=checkpoint_path)
    config.validate()  # should not raise -- reference_audio not required by default

    with pytest.raises(FileNotFoundError):
        config.validate(require_reference_audio=True)


def test_paths_are_expanded(tmp_path):
    config = EngineConfig(
        xtts_config="~/config.json",
        xtts_vocab="~/vocab.json",
        checkpoint="~/model.pth",
    )
    assert "~" not in str(config.xtts_config)
    assert config.xtts_config == config.xtts_config.expanduser()
