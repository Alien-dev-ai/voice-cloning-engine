"""High-level voice cloning engine.

Loads an XTTS-v2 checkpoint once, conditions on a reference speaker's voice,
and synthesizes speech from arbitrary text:

    Reference Voice
          |
    Audio Preprocessing        (mono / resample -- see scripts/prepare_dataset.py)
          |
    Speaker Conditioning       (model.get_conditioning_latents)
          |
    XTTS-v2 (GPT + HiFi-GAN decoder)
          |
    Generated Speech
          |
    WAV Output

This class consolidates loading/inference logic that used to be duplicated
across several standalone scripts in this project (checkpoint loading, key
cleaning, compatibility checks, conditioning-latent generation, inference,
output validation).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch

from TTS.config import load_config
from TTS.tts.layers.xtts.tokenizer import VoiceBpeTokenizer
from TTS.tts.models.xtts import Xtts

from .audio import AudioAnalysis, analyze_audio, save_audio
from .checkpoint import check_compatibility, load_state_dict_from_checkpoint
from .config import EngineConfig

# XTTS-v2 fine-tuning/inference recipe defaults. These are not tuned
# per-speaker; they are the standard generation parameters used throughout
# this project's inference and evaluation scripts.
DEFAULT_GENERATION_KWARGS = dict(
    temperature=0.75,
    length_penalty=1.0,
    repetition_penalty=5.0,
    top_k=50,
    top_p=0.85,
    speed=1.0,
    enable_text_splitting=True,
)


class VoiceCloningEngine:
    """Loads an XTTS-v2 checkpoint and synthesizes speech in a reference voice.

    Example:
        config = EngineConfig(
            xtts_config=Path("path/to/config.json"),
            xtts_vocab=Path("path/to/vocab.json"),
            checkpoint=Path("path/to/model.pth"),
            reference_audio=Path("path/to/your/reference.wav"),
        )
        engine = VoiceCloningEngine(config).load()
        engine.synthesize_to_file("Hello there.", "output/hello.wav")
    """

    def __init__(self, config: EngineConfig):
        self.config = config
        self.model: Optional[Xtts] = None
        self._conditioning_cache: dict = {}

    def load(self, min_match_percentage: float = 80.0) -> "VoiceCloningEngine":
        """Build the XTTS architecture and load checkpoint weights into it.

        Raises RuntimeError (via CompatibilityReport.raise_if_unsafe) rather
        than silently serving a checkpoint whose conditioning path looks
        broken. See voice_engine.checkpoint for why that check exists.
        """
        self.config.validate()

        xtts_config = load_config(str(self.config.xtts_config))
        if hasattr(xtts_config, "model_args") and hasattr(xtts_config.model_args, "tokenizer_file"):
            xtts_config.model_args.tokenizer_file = str(self.config.xtts_vocab)

        model = Xtts.init_from_config(xtts_config)
        model.tokenizer = VoiceBpeTokenizer(vocab_file=str(self.config.xtts_vocab))

        state_dict = load_state_dict_from_checkpoint(self.config.checkpoint)
        report = check_compatibility(model, state_dict)
        report.raise_if_unsafe(min_match_percentage)

        model.load_state_dict(state_dict, strict=False)
        model.to(self.config.device)
        model.eval()

        self.model = model
        return self

    def condition_speaker(self, reference_audio: Optional[Path] = None):
        """Compute (and cache in memory) conditioning latents for a reference voice.

        Latents are cached only in this process's memory, keyed by resolved
        reference-audio path -- they are never written to disk by this
        engine, so nothing here persists voice-identifying data by itself.
        """
        if self.model is None:
            raise RuntimeError("Call load() before condition_speaker().")

        reference_audio = Path(reference_audio or self.config.reference_audio or "")
        if not reference_audio or not reference_audio.exists():
            raise FileNotFoundError(f"Reference audio not found: {reference_audio}")

        key = str(reference_audio.resolve())
        if key not in self._conditioning_cache:
            with torch.no_grad():
                gpt_cond_latent, speaker_embedding = self.model.get_conditioning_latents(
                    audio_path=[str(reference_audio)]
                )
            self._conditioning_cache[key] = (gpt_cond_latent, speaker_embedding)
        return self._conditioning_cache[key]

    def synthesize(
        self,
        text: str,
        reference_audio: Optional[Path] = None,
        **generation_kwargs,
    ) -> tuple:
        """Synthesize `text` in the reference speaker's voice.

        Returns (wav, AudioAnalysis). Raises RuntimeError if the generated
        audio fails basic sanity checks (NaN/Inf/silence).
        """
        if self.model is None:
            raise RuntimeError("Call load() before synthesize().")

        gpt_cond_latent, speaker_embedding = self.condition_speaker(reference_audio)
        kwargs = {**DEFAULT_GENERATION_KWARGS, **generation_kwargs}

        with torch.no_grad():
            output = self.model.inference(
                text=text,
                language=self.config.language,
                gpt_cond_latent=gpt_cond_latent,
                speaker_embedding=speaker_embedding,
                **kwargs,
            )

        wav = output.get("wav")
        if wav is None:
            raise RuntimeError("XTTS inference returned no audio.")

        analysis: AudioAnalysis = analyze_audio(wav, self.config.sample_rate)
        analysis.raise_if_invalid()
        return wav, analysis

    def synthesize_to_file(
        self,
        text: str,
        output_path: Path,
        reference_audio: Optional[Path] = None,
        **generation_kwargs,
    ) -> Path:
        """Synthesize `text` and save it as a WAV file, returning the output path."""
        wav, _ = self.synthesize(text, reference_audio=reference_audio, **generation_kwargs)
        return save_audio(wav, output_path, self.config.sample_rate)
