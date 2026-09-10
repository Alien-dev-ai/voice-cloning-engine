"""Package-level import and pre-load-state tests. No model checkpoint required."""
import pytest

import voice_engine
from voice_engine import EngineConfig, VoiceCloningEngine


def test_top_level_exports():
    assert voice_engine.__version__
    assert EngineConfig is voice_engine.EngineConfig
    assert VoiceCloningEngine is voice_engine.VoiceCloningEngine


def test_engine_requires_load_before_use(tmp_path):
    config_path = tmp_path / "config.json"
    vocab_path = tmp_path / "vocab.json"
    checkpoint_path = tmp_path / "model.pth"
    for p in (config_path, vocab_path, checkpoint_path):
        p.touch()

    config = EngineConfig(xtts_config=config_path, xtts_vocab=vocab_path, checkpoint=checkpoint_path)
    engine = VoiceCloningEngine(config)

    assert engine.model is None
    with pytest.raises(RuntimeError):
        engine.condition_speaker()
    with pytest.raises(RuntimeError):
        engine.synthesize("hello")
