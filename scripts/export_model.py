"""
Export Fine-Tuned XTTS-v2 Model
================================
Packages the best checkpoint into a portable model directory
that can be dropped into the French Accent Voice Engine app.

Usage:
    python scripts/export_model.py \
        --checkpoint_dir checkpoints/ \
        --export_dir exported_model/
"""

import os
import sys
import shutil
import argparse
import json
import torch
from pathlib import Path


def find_best_checkpoint(checkpoint_dir):
    """Find the best (or latest) checkpoint in the training output."""
    ckpt_dir = Path(checkpoint_dir)

    # Look for best_model.pth first
    best = ckpt_dir / "best_model.pth"
    if best.exists():
        return str(best)

    # Look in run subdirectories
    for run_dir in sorted(ckpt_dir.glob("**/best_model.pth")):
        return str(run_dir)

    # Fall back to latest checkpoint
    checkpoints = sorted(ckpt_dir.glob("**/*.pth"), key=os.path.getmtime)
    if checkpoints:
        return str(checkpoints[-1])

    return None


def export(args):
    """Export the fine-tuned model."""
    print("=" * 60)
    print("Exporting Fine-Tuned XTTS-v2 Model")
    print("=" * 60)

    # Find checkpoint
    ckpt_path = find_best_checkpoint(args.checkpoint_dir)
    if not ckpt_path:
        print(f"ERROR: No checkpoints found in {args.checkpoint_dir}")
        sys.exit(1)

    print(f"Best checkpoint: {ckpt_path}")

    # Create export directory
    os.makedirs(args.export_dir, exist_ok=True)

    # Copy checkpoint
    dest_ckpt = os.path.join(args.export_dir, "model.pth")
    shutil.copy2(ckpt_path, dest_ckpt)
    print(f"Copied checkpoint to {dest_ckpt}")

    # Copy config if exists
    config_candidates = [
        os.path.join(os.path.dirname(ckpt_path), "config.json"),
        os.path.join(args.checkpoint_dir, "config.json"),
    ]
    for cfg in config_candidates:
        if os.path.exists(cfg):
            shutil.copy2(cfg, os.path.join(args.export_dir, "config.json"))
            print(f"Copied config.json")
            break

    # Write export metadata
    metadata = {
        "source_checkpoint": ckpt_path,
        "model_type": "xtts_v2_finetuned",
        "description": "XTTS-v2 fine-tuned on Yashu's voice for French accent generation",
        "usage": "Drop this directory into french-accent-voice-engine/ and update MODEL_DIR in app.py",
    }
    with open(os.path.join(args.export_dir, "export_info.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    # Report size
    total_size = sum(
        os.path.getsize(os.path.join(args.export_dir, f))
        for f in os.listdir(args.export_dir)
    )
    print(f"\nExported model: {total_size / 1e9:.2f} GB")
    print(f"Location: {os.path.abspath(args.export_dir)}")
    print(f"\nTo use in your app:")
    print(f"  1. Copy {args.export_dir} to your french-accent-voice-engine/ machine")
    print(f"  2. Update MODEL_DIR in app.py to point to it")
    print(f"  3. Restart the app")


def main():
    parser = argparse.ArgumentParser(description="Export fine-tuned XTTS-v2 model")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints",
                        help="Directory with training checkpoints")
    parser.add_argument("--export_dir", type=str, default="exported_model",
                        help="Directory to export the model to")
    args = parser.parse_args()
    export(args)


if __name__ == "__main__":
    main()
