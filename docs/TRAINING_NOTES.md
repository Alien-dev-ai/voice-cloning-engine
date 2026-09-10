# Training notes: a real bug found while fine-tuning XTTS-v2

This documents an architecture bug hit during development of this engine,
because it's genuinely useful context for anyone fine-tuning XTTS-v2 and
because `voice_engine/checkpoint.py` and `scripts/train.py` contain safety
checks that exist specifically because of it.

## The bug

XTTS-v2 fine-tuning builds a `GPTArgs` config object that determines the
GPT model's *architecture* (layer counts, token ids, whether a "perceiver
resampler" submodule is present, etc.), not just its training
hyperparameters. An early version of the training script built `GPTArgs`
from a hand-picked whitelist of ~11 fields copied out of the pretrained
checkpoint's `model_args`.

One field never made it onto that whitelist: `gpt_use_perceiver_resampler`.
The released XTTS-v2 checkpoint has this set to `True`; `GPTArgs`' own class
default is `False`. Because the whitelist didn't mention it, every training
run silently built a GPT model *without* the `conditioning_perceiver`
submodule at all — a different architecture than the one used at inference
time.

The fine-tuned checkpoint that came out the other end therefore had **no
trained weights for `gpt.conditioning_perceiver.*`** — 16 parameters that
sit directly in the speaker-conditioning path. Loaded back into a real
inference-time `Xtts` model, those parameters fell back to random
initialization, and the speaker-conditioning vector fed into the GPT decoder
became close to noise.

## Why it was easy to miss

A naive "checkpoint compatibility" check — matched keys ÷ total keys — still
reported roughly 98% overlap, comfortably above any reasonable pass/fail
threshold. The bug lived entirely in a small number of *architecturally
critical* keys, not in the raw percentage.

## The fix

1. **Inherit the complete `model_args` dict from the pretrained checkpoint**
   instead of a hand-picked whitelist — see
   `voice_engine.checkpoint.load_pretrained_model_args`. `GPTArgs` is a
   subclass of the pretrained checkpoint's config class, so every field name
   that exists on the checkpoint also exists on `GPTArgs`. Only genuinely
   training-specific fields (paths, batch size, loss weights) are overridden
   on top — never anything that shapes the network itself. This guarantees
   architecture fidelity by construction, with no whitelist left to maintain.

2. **Treat any missing `gpt.*` or `hifigan_decoder.*` key as suspicious**,
   regardless of the overall match percentage — see
   `voice_engine.checkpoint.check_compatibility` /
   `CompatibilityReport.raise_if_unsafe`. A high raw percentage is
   necessary but not sufficient.

3. **Fail loudly before training starts** if
   `gpt_use_perceiver_resampler` doesn't come out `True` — see the assertion
   in `scripts/train.py`'s `build_gpt_args`. Better to refuse to train than
   to spend GPU/CPU time producing another checkpoint with the same defect.

## Practical takeaway

If you fine-tune XTTS-v2 (or adapt this engine to a different base
checkpoint), don't trust a single aggregate "compatibility %" number when
deciding whether a checkpoint loaded correctly. Check which *specific* keys
are missing, and treat conditioning-path and decoder keys as a hard
requirement, not a rounding error.
