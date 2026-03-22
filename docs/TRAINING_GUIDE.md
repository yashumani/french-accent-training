# Training Guide

## Overview

This repo fine-tunes XTTS-v2 on YOUR voice so the French accent output
sounds like you, not a generic speaker.

## Pipeline

```
Record voice (transcript_to_read.txt)
        │
        ▼
raw_recordings/*.wav
        │
        ▼
prepare_dataset.py  →  Segment + Transcribe (Whisper)
        │
        ▼
processed_data/
├── metadata.csv
├── wavs/segment_0001.wav ...
        │
        ▼
train_xtts.py  →  Fine-tune XTTS-v2 GPT decoder
        │
        ▼
checkpoints/best_model.pth
        │
        ▼
export_model.py  →  Package for deployment
        │
        ▼
exported_model/  →  Drop into french-accent-voice-engine app
```

## Step-by-Step

### 1. Prepare Dataset
```bash
python scripts/prepare_dataset.py \
    --input_dir raw_recordings/ \
    --output_dir processed_data/ \
    --language en \
    --whisper_model large-v3
```

Output: `processed_data/metadata.csv` + `processed_data/wavs/*.wav`

### 2. Train
```bash
python scripts/train_xtts.py \
    --dataset_dir processed_data/ \
    --output_dir checkpoints/ \
    --epochs 50 \
    --batch_size 4 \
    --lr 5e-6
```

### 3. Monitor Training

Watch for:
- **Loss decreasing** over epochs (good)
- **Loss plateauing** for 10+ epochs (stop training)
- **Loss increasing** (overfitting — use the checkpoint before it started rising)

### 4. Export
```bash
python scripts/export_model.py \
    --checkpoint_dir checkpoints/ \
    --export_dir exported_model/
```

## Hyperparameter Guide

| Parameter | Default | Low VRAM | High Quality |
|-----------|---------|----------|-------------|
| epochs | 50 | 20 | 100 |
| batch_size | 4 | 2 | 8 |
| lr | 5e-6 | 5e-6 | 3e-6 |
| freeze_encoder | Yes | Yes | No (needs 24GB+) |

## How Much Data?

| Duration | Expected Quality | Speaker Similarity |
|----------|-----------------|-------------------|
| 2-3 min | Noticeable improvement | ~0.65 |
| 5-10 min | Good voice match | ~0.72 |
| 15-30 min | Very close match | ~0.78 |
| 1-2 hours | Near-perfect | ~0.85+ |

## Troubleshooting

| Issue | Solution |
|-------|----------|
| CUDA OOM | Reduce batch_size to 2, use --freeze_encoder |
| Loss not decreasing | Check dataset quality, try lower lr (1e-6) |
| Output sounds robotic | Train more epochs, use more data |
| Output sounds like a different person | Use more reference audio, lower temperature at inference |
| Training too slow | Use a bigger GPU (A100), increase batch_size |
