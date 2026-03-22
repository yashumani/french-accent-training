"""
XTTS-v2 Fine-Tuning Script for GCP Vertex AI Workbench
======================================================
Fine-tunes XTTS-v2 on your voice dataset to create a personalized model.

Usage:
    python scripts/train_xtts.py \
        --dataset_dir processed_data/ \
        --output_dir checkpoints/ \
        --epochs 50 \
        --batch_size 4 \
        --lr 5e-6

Prerequisites:
    - GPU with 12GB+ VRAM (T4, V100, A100 all work)
    - Dataset prepared via prepare_dataset.py
"""

import os
import sys
import argparse
import json
import torch
from pathlib import Path

# Add TTS to path
from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import Xtts
from TTS.config.shared_configs import BaseDatasetConfig
from TTS.tts.datasets import load_tts_samples


def check_gpu():
    """Verify GPU is available and report specs."""
    if not torch.cuda.is_available():
        print("WARNING: No CUDA GPU detected. Training will be extremely slow on CPU.")
        print("On Vertex AI Workbench, ensure you selected a GPU instance.")
        return "cpu"

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_mem / 1e9
    print(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM)")

    if vram_gb < 10:
        print("WARNING: Less than 10GB VRAM. Reducing batch size to 2.")
        return "low_vram"
    return "ok"


def validate_dataset(dataset_dir):
    """Check dataset is properly formatted."""
    metadata_path = os.path.join(dataset_dir, "metadata.csv")
    wavs_dir = os.path.join(dataset_dir, "wavs")
    info_path = os.path.join(dataset_dir, "dataset_info.json")

    if not os.path.exists(metadata_path):
        print(f"ERROR: metadata.csv not found in {dataset_dir}")
        print("Run prepare_dataset.py first.")
        sys.exit(1)

    if not os.path.isdir(wavs_dir):
        print(f"ERROR: wavs/ directory not found in {dataset_dir}")
        sys.exit(1)

    # Count entries
    with open(metadata_path, "r", encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]

    wav_count = len(list(Path(wavs_dir).glob("*.wav")))

    if os.path.exists(info_path):
        with open(info_path) as f:
            info = json.load(f)
        print(f"Dataset: {info['total_segments']} segments, {info['total_duration_minutes']} minutes")
    else:
        print(f"Dataset: {len(lines)} entries, {wav_count} wav files")

    if len(lines) < 5:
        print("WARNING: Very few training samples. Results may be poor.")
        print("Recommended: 50+ segments (5+ minutes of audio)")

    return len(lines)


def create_train_eval_split(dataset_dir, eval_ratio=0.1):
    """Split metadata.csv into train and eval sets."""
    metadata_path = os.path.join(dataset_dir, "metadata.csv")

    with open(metadata_path, "r", encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]

    # Shuffle deterministically
    import random
    random.seed(42)
    random.shuffle(lines)

    split_idx = max(1, int(len(lines) * (1 - eval_ratio)))
    train_lines = lines[:split_idx]
    eval_lines = lines[split_idx:]

    train_path = os.path.join(dataset_dir, "metadata_train.csv")
    eval_path = os.path.join(dataset_dir, "metadata_eval.csv")

    with open(train_path, "w", encoding="utf-8") as f:
        f.write("\n".join(train_lines) + "\n")

    with open(eval_path, "w", encoding="utf-8") as f:
        f.write("\n".join(eval_lines) + "\n")

    print(f"Split: {len(train_lines)} train, {len(eval_lines)} eval")
    return train_path, eval_path


def train(args):
    """Main training loop."""
    print("=" * 60)
    print("XTTS-v2 Fine-Tuning")
    print("=" * 60)

    # Check GPU
    gpu_status = check_gpu()
    if gpu_status == "low_vram":
        args.batch_size = min(args.batch_size, 2)
        print(f"Adjusted batch_size to {args.batch_size}")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Validate dataset
    num_samples = validate_dataset(args.dataset_dir)

    # Create train/eval split
    train_csv, eval_csv = create_train_eval_split(args.dataset_dir)

    # Download or locate base model
    model_path = args.base_model
    if not model_path:
        print("\nDownloading XTTS-v2 base model...")
        from TTS.utils.manage import ModelManager
        manager = ModelManager()
        model_path, _, _ = manager.download_model("tts_models/multilingual/multi-dataset/xtts_v2")
        print(f"Base model at: {model_path}")

    # Load config
    config = XttsConfig()
    config_path = os.path.join(model_path, "config.json")
    config.load_json(config_path)

    # Override training params
    config.batch_size = args.batch_size
    config.eval_batch_size = max(1, args.batch_size // 2)
    config.num_loader_workers = 2
    config.num_eval_loader_workers = 1
    config.run_name = "xtts_finetune_yashu"
    config.project_name = "french_accent_voice"
    config.output_path = args.output_dir
    config.epochs = args.epochs

    # Training hyperparameters
    config.lr = args.lr
    config.optimizer = "AdamW"
    config.optimizer_params = {"betas": [0.9, 0.96], "weight_decay": 0.01}
    config.lr_scheduler = "StepLR"
    config.lr_scheduler_params = {"step_size": 50, "gamma": 0.5}

    # Dataset config
    config.datasets = [
        BaseDatasetConfig(
            formatter="ljspeech",
            meta_file_train=os.path.abspath(train_csv),
            meta_file_val=os.path.abspath(eval_csv),
            path=os.path.abspath(os.path.join(args.dataset_dir)),
            language=args.language,
        )
    ]

    # Load model
    print("\nLoading XTTS-v2 base model for fine-tuning...")
    model = Xtts.init_from_config(config)
    model.load_checkpoint(config, checkpoint_dir=model_path, eval=False)

    # Freeze everything except the GPT layers (LoRA-style efficient fine-tuning)
    if args.freeze_encoder:
        print("Freezing encoder layers (training GPT decoder only)...")
        for name, param in model.named_parameters():
            if "gpt" not in name.lower():
                param.requires_grad = False

        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(f"Trainable: {trainable:,} / {total:,} params ({100*trainable/total:.1f}%)")

    # Start training
    print(f"\nStarting training:")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Learning rate: {args.lr}")
    print(f"  Language: {args.language}")
    print(f"  Output: {args.output_dir}")
    print(f"  Device: {device}")
    print()

    from TTS.trainer import Trainer, TrainerArgs

    trainer_args = TrainerArgs(
        restore_path=None,
        skip_train_epoch=False,
        start_with_eval=True,
    )

    trainer = Trainer(
        trainer_args,
        config,
        output_path=args.output_dir,
        model=model,
        train_samples=load_tts_samples(config.datasets[0], eval_split=False),
        eval_samples=load_tts_samples(config.datasets[0], eval_split=True),
    )

    trainer.fit()
    print("\nTraining complete!")
    print(f"Checkpoints saved to: {args.output_dir}")
    print(f"\nNext step: Export the best checkpoint:")
    print(f"  python scripts/export_model.py --checkpoint_dir {args.output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Fine-tune XTTS-v2 on your voice")
    parser.add_argument("--dataset_dir", type=str, default="processed_data",
                        help="Directory with prepared dataset (from prepare_dataset.py)")
    parser.add_argument("--output_dir", type=str, default="checkpoints",
                        help="Directory to save training checkpoints")
    parser.add_argument("--base_model", type=str, default=None,
                        help="Path to base XTTS-v2 model (auto-downloads if not set)")
    parser.add_argument("--epochs", type=int, default=50,
                        help="Number of training epochs (20-100)")
    parser.add_argument("--batch_size", type=int, default=4,
                        help="Batch size (4 for 16GB VRAM, 8 for 24GB+)")
    parser.add_argument("--lr", type=float, default=5e-6,
                        help="Learning rate (5e-6 recommended)")
    parser.add_argument("--language", type=str, default="en",
                        help="Language code (en, fr, etc.)")
    parser.add_argument("--freeze_encoder", action="store_true", default=True,
                        help="Freeze encoder, only train GPT decoder (faster, less VRAM)")
    parser.add_argument("--no_freeze", action="store_true",
                        help="Train all parameters (needs more VRAM)")
    args = parser.parse_args()

    if args.no_freeze:
        args.freeze_encoder = False

    os.makedirs(args.output_dir, exist_ok=True)
    train(args)


if __name__ == "__main__":
    main()
