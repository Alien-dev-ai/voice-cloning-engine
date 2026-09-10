"""Checkpoint key-cleaning and compatibility-check tests -- pure functions, no model download."""
import pytest

from voice_engine.checkpoint import (
    check_compatibility,
    clean_state_dict,
    extract_state_dict,
)


def test_clean_state_dict_strips_single_prefix():
    result = clean_state_dict({"model.gpt.weight": 1})
    assert result == {"gpt.weight": 1}


def test_clean_state_dict_strips_stacked_prefixes():
    # "module." wrapping "model." wrapping "xtts." -- all three must go.
    result = clean_state_dict({"module.model.xtts.gpt.weight": 1})
    assert result == {"gpt.weight": 1}


def test_clean_state_dict_leaves_unprefixed_keys_alone():
    result = clean_state_dict({"gpt.weight": 1, "hifigan_decoder.bias": 2})
    assert result == {"gpt.weight": 1, "hifigan_decoder.bias": 2}


def test_extract_state_dict_prefers_model_key():
    checkpoint = {"model": {"a": 1}, "config": "ignored"}
    assert extract_state_dict(checkpoint) == {"a": 1}


def test_extract_state_dict_falls_back_to_state_dict_key():
    checkpoint = {"state_dict": {"a": 1}}
    assert extract_state_dict(checkpoint) == {"a": 1}


def test_extract_state_dict_returns_raw_dict_when_no_wrapper():
    checkpoint = {"a": 1, "b": 2}
    assert extract_state_dict(checkpoint) == checkpoint


class _FakeModel:
    """Minimal stand-in for an nn.Module, exposing only .state_dict()."""

    def __init__(self, keys):
        self._keys = keys

    def state_dict(self):
        return {k: None for k in self._keys}


def test_check_compatibility_reports_full_match():
    model = _FakeModel(["a", "b", "c"])
    report = check_compatibility(model, {"a": 1, "b": 2, "c": 3})
    assert report.match_percentage == 100.0
    assert not report.missing_keys
    assert not report.unexpected_keys
    assert report.is_safe


def test_check_compatibility_flags_suspicious_gpt_keys_even_with_high_overlap():
    # 9/10 keys match (90%), which is above the naive 80% threshold, but the
    # one missing key is inside gpt.* -- this is the exact bug this project
    # hit during fine-tuning (see voice_engine.checkpoint docstring).
    model_keys = [f"other.{i}" for i in range(9)] + ["gpt.conditioning_perceiver.weight"]
    model = _FakeModel(model_keys)
    checkpoint = {k: None for k in model_keys if k != "gpt.conditioning_perceiver.weight"}

    report = check_compatibility(model, checkpoint)
    assert report.match_percentage == 90.0
    assert "gpt.conditioning_perceiver.weight" in report.suspicious_missing
    assert not report.is_safe

    with pytest.raises(RuntimeError):
        report.raise_if_unsafe()


def test_check_compatibility_raises_below_threshold():
    model = _FakeModel(["a", "b", "c", "d", "e"])
    report = check_compatibility(model, {"a": 1})  # 20% match
    with pytest.raises(RuntimeError):
        report.raise_if_unsafe(min_match_percentage=80.0)


def test_check_compatibility_unexpected_keys_alone_are_not_fatal():
    model = _FakeModel(["a", "b"])
    checkpoint = {"a": 1, "b": 2, "dvae.training_only_buffer": 3}
    report = check_compatibility(model, checkpoint)
    assert report.match_percentage == 100.0
    assert "dvae.training_only_buffer" in report.unexpected_keys
    report.raise_if_unsafe()  # should not raise
