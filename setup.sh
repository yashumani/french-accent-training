#!/bin/bash
# ============================================================
# French Accent Voice Training — GCP Setup Script
# Run this once after cloning on Vertex AI Workbench
# ============================================================

set -e  # Exit on any error

echo "============================================================"
echo "  French Accent Voice Training — Environment Setup"
echo "============================================================"

# Check GPU
echo ""
echo "[ GPU Check ]"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "WARNING: No GPU detected"

# Check Python
echo ""
echo "[ Python Version ]"
python --version || python3 --version

# Install dependencies
echo ""
echo "[ Installing Dependencies ]"
pip install --upgrade pip -q
pip install -r requirements.txt

# Verify CUDA + PyTorch
echo ""
echo "[ Verifying PyTorch + CUDA ]"
python -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    vram = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f'VRAM: {vram:.1f} GB')
    if vram < 12:
        print('WARNING: Less than 12GB VRAM — use batch_size=1')
    elif vram < 16:
        print('OK: 12-16GB VRAM — use batch_size=2-4')
    else:
        print('GREAT: 16GB+ VRAM — use batch_size=4-8')
"

# Verify XTTS-v2 model downloads on first import
echo ""
echo "[ Verifying XTTS-v2 ]"
python -c "
from TTS.utils.manage import ModelManager
print('TTS library loaded OK')
print('XTTS-v2 will auto-download on first training run if not cached')
"

# Create required directories
echo ""
echo "[ Creating Directories ]"
mkdir -p raw_recordings processed_data/wavs checkpoints exported_model
echo "  raw_recordings/    — place your WAV recordings here"
echo "  processed_data/    — dataset output"
echo "  checkpoints/       — training checkpoints"
echo "  exported_model/    — final model for deployment"

echo ""
echo "============================================================"
echo "  Setup complete!"
echo ""
echo "  Next steps:"
echo "  1. Upload voice recordings to raw_recordings/"
echo "     (Use Vertex AI file browser or: gsutil cp gs://bucket/*.wav raw_recordings/)"
echo ""
echo "  2. Prepare dataset:"
echo "     python scripts/prepare_dataset.py --input_dir raw_recordings/"
echo ""
echo "  3. Train:"
echo "     python scripts/train_xtts.py --dataset_dir processed_data/ --epochs 50"
echo ""
echo "  4. Export:"
echo "     python scripts/export_model.py"
echo "============================================================"
