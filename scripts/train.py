"""Fine-tune XTTS-v2's GPT component on your own prepared dataset.

Expects a dataset already built by prepare_dataset.py (LJSpeech-format
`metadata.csv` + `wavs/`), the stock pretrained XTTS-v2 checkpoint/config,
and the DVAE + mel-stats support files that ship alongside it.

IMPORTANT -- architecture fidelity:
This script builds `GPTArgs` from the *entire* `model_args` dict recorded in
the pretrained checkpoint (see voice_engine.checkpoint.load_pretrained_model_args),
not a hand-picked subset of fields. An earlier version of this pipeline
copied only ~11 fields and silently left `gpt_use_perceiver_resampler` at
its class default (False) instead of the pretrained checkpoint's True. That
one dropped flag changed the GPT architecture being trained -- the resulting
checkpoint had zero trained weights for `gpt.conditioning_perceiver.*`,
which sits directly in the speaker-conditioning path, corrupting generated
audio despite ~98% raw checkpoint-key overlap. This script asserts
`gpt_use_perceiver_resampler` is True before training starts, and refuses to
continue otherwise (see docs/TRAINING_NOTES.md for the full story).

Usage:
    python scripts/train.py \\
        --dataset-dir data/xtts_dataset \\
        --pretrained-checkpoint /path/to/model.pth \\
        --pretrained-config /path/to/config.json \\
        --vocab /path/to/vocab.json \\
        --dvae-checkpoint /path/to/dvae.pth \\
        --mel-stats /path/to/mel_stats.pth \\
        --output-dir output/xtts_training \\
        --run-name my_voice_training \\
        --epochs 8
"""
import argparse
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from voice_engine.checkpoint import load_pretrained_model_args  # noqa: E402

from trainer import Trainer, TrainerArgs
from TTS.config.shared_configs import BaseDatasetConfig
from TTS.tts.datasets import load_tts_samples
from TTS.tts.layers.xtts.trainer.gpt_trainer import GPTArgs, GPTTrainer, GPTTrainerConfig


def section(title: str) -> None:
    print()
    print("=" * 80)
    print(title)
    print("=" * 80)
    print()


def check_file(path: Path, name: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{name} was not found: {path}")
    print(f"✓ {name}: {path}")


def build_gpt_args(pretrained_model_args: dict, args: argparse.Namespace) -> GPTArgs:
    section("BUILDING CHECKPOINT-COMPATIBLE GPT CONFIGURATION")

    # Inherit every architecture-defining field from the pretrained
    # checkpoint (audio token ids, layer counts, sample rates,
    # gpt_use_perceiver_resampler, gpt_code_stride_len, ...). Only override
    # fields that are legitimately training-specific.
    overrides = {
        "gpt_batch_size": args.batch_size,
        "tokenizer_file": str(args.vocab),
        "xtts_checkpoint": str(args.pretrained_checkpoint),
        "mel_norm_file": str(args.mel_stats),
        "dvae_checkpoint": str(args.dvae_checkpoint),
        "min_conditioning_length": args.min_conditioning_length,
        "max_conditioning_length": args.max_conditioning_length,
        "max_wav_length": args.max_wav_length,
        "max_text_length": args.max_text_length,
        "gpt_loss_text_ce_weight": 0.01,
        "gpt_loss_mel_ce_weight": 1.0,
        "enable_redaction": False,
        "kv_cache": True,
        "debug_loading_failures": False,
    }
    merged = {**pretrained_model_args, **overrides}
    gpt_args = GPTArgs(**merged)

    print("Inherited from checkpoint:")
    print(f"  gpt_num_audio_tokens          : {gpt_args.gpt_num_audio_tokens}")
    print(f"  gpt_layers                    : {gpt_args.gpt_layers}")
    print(f"  gpt_use_perceiver_resampler   : {gpt_args.gpt_use_perceiver_resampler}")
    print(f"  gpt_code_stride_len           : {gpt_args.gpt_code_stride_len}")

    # Safety check: this is exactly the flag that, if silently dropped,
    # produces a checkpoint with corrupted speaker conditioning. Fail loudly
    # instead of training an architecture mismatch. See module docstring.
    if not gpt_args.gpt_use_perceiver_resampler:
        raise RuntimeError(
            "gpt_use_perceiver_resampler is False, but a standard XTTS-v2 "
            "pretrained checkpoint expects True. Training would build a GPT "
            "architecture incompatible with inference-time loading. "
            "Refusing to continue -- see docs/TRAINING_NOTES.md."
        )

    return gpt_args


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", type=Path, required=True, help="Directory with metadata.csv + wavs/")
    parser.add_argument("--pretrained-checkpoint", type=Path, required=True, help="Pretrained XTTS-v2 model.pth")
    parser.add_argument("--pretrained-config", type=Path, required=True, help="Pretrained XTTS-v2 config.json")
    parser.add_argument("--vocab", type=Path, required=True, help="Pretrained XTTS-v2 vocab.json")
    parser.add_argument("--dvae-checkpoint", type=Path, required=True, help="dvae.pth training support file")
    parser.add_argument("--mel-stats", type=Path, required=True, help="mel_stats.pth training support file")
    parser.add_argument("--output-dir", type=Path, default=Path("output/xtts_training"))
    parser.add_argument("--run-name", default="voice_clone_training")
    parser.add_argument("--project-name", default="voice_clone_engine")
    parser.add_argument("--dataset-name", default="voice_clone_dataset")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--num-loader-workers", type=int, default=0)
    parser.add_argument("--save-step", type=int, default=50)
    parser.add_argument("--save-n-checkpoints", type=int, default=4)
    parser.add_argument("--min-conditioning-length", type=int, default=66150)
    parser.add_argument("--max-conditioning-length", type=int, default=132300)
    parser.add_argument(
        "--max-wav-length", type=int, default=255995,
        help="Max training clip length in samples at 22050Hz. Raise this if your dataset "
        "has clips longer than ~11.6s -- the loader silently drops anything over the limit.",
    )
    parser.add_argument("--max-text-length", type=int, default=200)
    args = parser.parse_args()

    try:
        section("VALIDATING INPUT FILES")
        for path, name in [
            (args.pretrained_checkpoint, "pretrained checkpoint"),
            (args.pretrained_config, "pretrained config"),
            (args.vocab, "vocab"),
            (args.dvae_checkpoint, "dvae checkpoint"),
            (args.mel_stats, "mel stats"),
            (args.dataset_dir / "metadata.csv", "dataset metadata"),
        ]:
            check_file(path, name)

        section("LOADING PRETRAINED CHECKPOINT ARCHITECTURE")
        pretrained_model_args = load_pretrained_model_args(args.pretrained_checkpoint)
        print(f"Loaded {len(pretrained_model_args)} architecture fields from checkpoint.")

        section("LOADING TRAINING DATASET")
        dataset_config = BaseDatasetConfig(
            formatter="ljspeech",
            dataset_name=args.dataset_name,
            path=str(args.dataset_dir),
            meta_file_train="metadata.csv",
            language="en",
        )
        train_samples, eval_samples = load_tts_samples(
            [dataset_config], eval_split=True, eval_split_max_size=3, eval_split_size=0.1,
        )
        print(f"Training samples   : {len(train_samples)}")
        print(f"Evaluation samples : {len(eval_samples)}")
        if not train_samples:
            raise RuntimeError("No training samples were loaded.")

        gpt_args = build_gpt_args(pretrained_model_args, args)

        section("BUILDING TRAINING CONFIGURATION")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        config = GPTTrainerConfig(
            output_path=str(args.output_dir),
            model="xtts",
            run_name=args.run_name,
            project_name=args.project_name,
            run_description="XTTS-v2 fine-tuning run",
            datasets=[dataset_config],
            batch_size=args.batch_size,
            eval_batch_size=args.eval_batch_size,
            num_loader_workers=args.num_loader_workers,
            num_eval_loader_workers=args.num_loader_workers,
            epochs=args.epochs,
            lr=args.learning_rate,
            optimizer="AdamW",
            optimizer_params={"betas": [0.9, 0.99], "weight_decay": 0.01},
            print_step=1,
            plot_step=100,
            save_step=args.save_step,
            save_n_checkpoints=args.save_n_checkpoints,
            run_eval=True,
            eval_split_size=0.1,
            eval_split_max_size=3,
            mixed_precision=False,
            precision="fp32",
            cudnn_enable=False,
            model_args=gpt_args,
        )

        section("INITIALIZING GPT TRAINER")
        model = GPTTrainer.init_from_config(config)

        section("STARTING TRAINING")
        trainer_args = TrainerArgs(restore_path=None, skip_train_epoch=False, start_with_eval=False)
        trainer = Trainer(trainer_args, config, output_path=str(args.output_dir), model=model,
                           train_samples=train_samples, eval_samples=eval_samples)
        trainer.fit()

    except KeyboardInterrupt:
        section("TRAINING STOPPED")
        print("Training was stopped manually.")
        sys.exit(0)
    except Exception as error:
        section("TRAINING FAILED")
        print(f"Error type: {type(error).__name__}")
        print(f"Error: {error}")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
