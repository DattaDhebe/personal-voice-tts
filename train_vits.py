from __future__ import annotations

import argparse
import os
from pathlib import Path

import soundfile as sf
import torch

os.environ.setdefault("TRAINER_TELEMETRY", "0")

from trainer import Trainer, TrainerArgs

from TTS.config.shared_configs import BaseDatasetConfig
from TTS.tts.configs.vits_config import VitsConfig
from TTS.tts.datasets import load_tts_samples
from TTS.tts.models import setup_model
from TTS.tts.models import vits as vits_module
from TTS.tts.models.vits import VitsArgs, VitsAudioConfig


ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "processed_dataset"
OUTPUT_DIR = ROOT / "training_runs" / "vits_personal"


def patch_vits_audio_loader() -> None:
    """Avoid torchaudio/torchcodec issues on Windows by using soundfile for WAV reads."""

    def _load_audio_with_soundfile(file_path: str):
        audio, sample_rate = sf.read(file_path, dtype="float32", always_2d=True)
        wav = torch.from_numpy(audio.T)
        return wav, sample_rate

    vits_module.load_audio = _load_audio_with_soundfile


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a single-speaker Coqui VITS model on the local processed_dataset."
    )
    parser.add_argument(
        "--device-index",
        type=int,
        default=0,
        help="CUDA device index to use. On this machine, the RTX 3050 is cuda:0.",
    )
    parser.add_argument("--epochs", type=int, default=500, help="Training epochs.")
    parser.add_argument("--batch-size", type=int, default=2, help="Per-step batch size.")
    parser.add_argument(
        "--grad-accum",
        type=int,
        default=1,
        help="Gradient accumulation steps. Keep this at 1 for Coqui VITS in this setup.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory for checkpoints and logs.",
    )
    parser.add_argument(
        "--run-name",
        default="vits_rtx3050_24khz",
        help="Training run name.",
    )
    parser.add_argument(
        "--continue-path",
        type=Path,
        default=None,
        help="Resume training from an existing run directory.",
    )
    parser.add_argument(
        "--restore-path",
        type=Path,
        default=None,
        help="Restore model weights from a checkpoint and start a new fine-tuning run.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Dataloader workers.",
    )
    parser.add_argument(
        "--eval-sentences",
        nargs="*",
        default=[
            "This is a validation sentence for the personal VITS model.",
            "The training setup is tuned for a six gigabyte laptop graphics card.",
            "This checkpoint sample should sound cleaner as noise is reduced over time.",
        ],
        help="Sentences used for sample generation during training.",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Stop after preparing and validating the dataset metadata files.",
    )
    parser.add_argument(
        "--save-step",
        type=int,
        default=500,
        help="Save a local checkpoint every N steps.",
    )
    parser.add_argument(
        "--save-n-checkpoints",
        type=int,
        default=5,
        help="How many recent checkpoints to keep.",
    )
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=1.0,
        help="Gradient clipping value applied to both VITS optimizers.",
    )
    parser.add_argument(
        "--lr-gen",
        type=float,
        default=2e-4,
        help="Generator learning rate.",
    )
    parser.add_argument(
        "--lr-disc",
        type=float,
        default=2e-4,
        help="Discriminator learning rate.",
    )
    return parser.parse_args()


def configure_gpu(device_index: int) -> None:
    """Pin training to a specific CUDA device and enable faster matmul paths when possible."""
    if not torch.cuda.is_available():
        return
    device_count = torch.cuda.device_count()
    if device_index < 0 or device_index >= device_count:
        raise ValueError(f"Invalid CUDA device index {device_index}. Visible CUDA devices: 0..{device_count - 1}")
    torch.cuda.set_device(device_index)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")


def ensure_split_files() -> None:
    train_metadata, val_metadata = get_default_split_paths()
    if train_metadata.exists() and val_metadata.exists():
        return
    raise FileNotFoundError(
        "Training split files are missing. Run `python clean_dataset.py` and `python prepare_dataset.py` first."
    )


def get_default_split_paths() -> tuple[Path, Path]:
    clean_train = DATASET_DIR / "metadata_clean_train.csv"
    clean_val = DATASET_DIR / "metadata_clean_val.csv"
    if clean_train.exists() and clean_val.exists():
        return clean_train, clean_val
    return DATASET_DIR / "metadata_train.csv", DATASET_DIR / "metadata_val.csv"


def resolve_continue_dir(continue_path: Path | None) -> Path | None:
    if continue_path is None:
        return None
    continue_path = continue_path.resolve()
    if not continue_path.exists():
        raise FileNotFoundError(f"Continue path not found: {continue_path}")
    if continue_path.is_dir():
        if continue_path.suffix.lower() == ".pth":
            raise ValueError(
                f"Continue path points to a directory named like a checkpoint file: {continue_path}. "
                "Pass the training run directory or a real checkpoint file instead."
            )
        if not (continue_path / "config.json").exists():
            raise FileNotFoundError(f"Continue run directory is missing config.json: {continue_path}")
        return continue_path
    if continue_path.suffix.lower() != ".pth":
        raise ValueError(f"Continue path must be a run directory or checkpoint file, got: {continue_path}")
    run_dir = continue_path.parent
    if not (run_dir / "config.json").exists():
        raise FileNotFoundError(f"Run directory for checkpoint is missing config.json: {run_dir}")
    return run_dir


def build_config(args: argparse.Namespace) -> VitsConfig:
    train_metadata, val_metadata = get_default_split_paths()
    dataset_config = BaseDatasetConfig(
        formatter="ljspeech",
        dataset_name="personal_dataset",
        path=str(DATASET_DIR),
        meta_file_train=train_metadata.name,
        meta_file_val=val_metadata.name,
        language="en",
    )

    model_args = VitsArgs(
        hidden_channels=128,
        hidden_channels_ffn_text_encoder=512,
        num_heads_text_encoder=2,
        num_layers_text_encoder=4,
        kernel_size_text_encoder=3,
        dropout_p_text_encoder=0.1,
        dropout_p_duration_predictor=0.3,
        num_layers_posterior_encoder=8,
        num_layers_flow=4,
        upsample_initial_channel_decoder=256,
        spec_segment_size=24,
    )

    audio_config = VitsAudioConfig(
        sample_rate=24000,
        fft_size=1024,
        win_length=1024,
        hop_length=256,
        num_mels=80,
        mel_fmin=0,
        mel_fmax=12000,
    )

    config = VitsConfig(
        model="vits",
        run_name=args.run_name,
        project_name="tts_humanize",
        output_path=str(args.output_path.resolve()),
        batch_size=args.batch_size,
        eval_batch_size=args.batch_size,
        batch_group_size=0,
        num_loader_workers=args.workers,
        num_eval_loader_workers=args.workers,
        run_eval=True,
        test_delay_epochs=1,
        epochs=args.epochs,
        save_step=args.save_step,
        save_n_checkpoints=args.save_n_checkpoints,
        save_checkpoints=True,
        save_all_best=True,
        print_step=25,
        plot_step=100,
        log_model_step=500,
        grad_clip=[args.grad_clip, args.grad_clip],
        mixed_precision=torch.cuda.is_available(),
        precision="fp16",
        cudnn_benchmark=True,
        cudnn_deterministic=False,
        use_noise_augment=False,
        optimizer="AdamW",
        optimizer_params={"betas": [0.8, 0.99], "eps": 1e-9, "weight_decay": 0.01},
        lr_gen=args.lr_gen,
        lr_disc=args.lr_disc,
        lr_scheduler_gen="ExponentialLR",
        lr_scheduler_gen_params={"gamma": 0.999875, "last_epoch": -1},
        lr_scheduler_disc="ExponentialLR",
        lr_scheduler_disc_params={"gamma": 0.999875, "last_epoch": -1},
        scheduler_after_epoch=True,
        audio=audio_config,
        model_args=model_args,
        datasets=[dataset_config],
        test_sentences=[[sentence] for sentence in args.eval_sentences],
        eval_split_max_size=len(args.eval_sentences) * 4,
        eval_split_size=0.0,
        use_phonemes=False,
        add_blank=True,
        characters=None,
    )
    if args.save_n_checkpoints <= 0:
        config.save_n_checkpoints = None
    return config


def main() -> None:
    ensure_split_files()
    args = parse_args()
    if args.grad_accum != 1:
        raise ValueError(
            "This Coqui VITS trainer setup uses multiple optimizers and requires --grad-accum 1."
        )
    if args.continue_path is not None and args.restore_path is not None:
        raise ValueError("Use either --continue-path or --restore-path, not both at the same time.")
    continue_dir = resolve_continue_dir(args.continue_path)
    patch_vits_audio_loader()
    configure_gpu(args.device_index)
    config = build_config(args)

    train_samples, eval_samples = load_tts_samples(
        config.datasets,
        eval_split=True,
        eval_split_max_size=config.eval_split_max_size,
        eval_split_size=config.eval_split_size,
    )
    train_metadata, val_metadata = get_default_split_paths()

    print(f"Training samples: {len(train_samples)}")
    print(f"Validation samples: {len(eval_samples)}")
    print(f"Train metadata: {train_metadata.name}")
    print(f"Validation metadata: {val_metadata.name}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"CUDA device index: {args.device_index}")
    print(f"Checkpoint save step: {config.save_step}")
    print(f"Checkpoint retention: {config.save_n_checkpoints}")
    print(f"Gradient clip: {args.grad_clip}")
    print(f"Learning rates: gen={args.lr_gen}, disc={args.lr_disc}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(args.device_index)}")

    if continue_dir is None:
        config.output_path = str(args.output_path.resolve())
    else:
        config.output_path = str(continue_dir)
    Path(config.output_path).mkdir(parents=True, exist_ok=True)
    config.save_json(str(Path(config.output_path) / "config.json"))

    if args.prepare_only:
        print(f"Config written to {Path(config.output_path) / 'config.json'}")
        return

    model = setup_model(config, train_samples + eval_samples)

    trainer = Trainer(
        TrainerArgs(
            continue_path=str(continue_dir) if continue_dir else "",
            restore_path=str(args.restore_path.resolve()) if args.restore_path else "",
            skip_train_epoch=False,
            start_with_eval=False,
            grad_accum_steps=args.grad_accum,
        ),
        config,
        output_path=config.output_path,
        model=model,
        train_samples=train_samples,
        eval_samples=eval_samples,
    )
    trainer.fit()


if __name__ == "__main__":
    main()
