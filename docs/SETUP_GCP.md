# GCP Vertex AI Workbench Setup Guide

## 1. Create a Workbench Instance

In GCP Console → Vertex AI → Workbench → Create New Instance:

| Setting | Recommended Value |
|---------|------------------|
| **Machine type** | n1-standard-8 (8 vCPU, 30GB RAM) |
| **GPU** | NVIDIA T4 (16GB VRAM) — cheapest option that works |
| **Boot disk** | 100GB SSD |
| **Framework** | PyTorch 2.0+ (CUDA 12.x) |

**Cost estimate**: ~$1.50/hr with T4. Training takes ~40 min = ~$1.00 total.

For faster training:
- V100 (16GB): ~$2.50/hr
- A100 (40GB): ~$3.50/hr — overkill but fast

## 2. Clone the Repo

```bash
# In Vertex AI terminal or notebook
git clone <your-repo-url> french-accent-training
cd french-accent-training
```

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## 4. Upload Your Voice Recordings

```bash
# Option A: Upload via Vertex AI file browser (drag & drop)
# Place files in raw_recordings/

# Option B: Upload from GCS bucket
gsutil cp gs://your-bucket/recordings/*.wav raw_recordings/
```

## 5. Prepare Dataset

```bash
python scripts/prepare_dataset.py \
    --input_dir raw_recordings/ \
    --output_dir processed_data/ \
    --language en \
    --whisper_model large-v3
```

## 6. Train

```bash
python scripts/train_xtts.py \
    --dataset_dir processed_data/ \
    --output_dir checkpoints/ \
    --epochs 50 \
    --batch_size 4
```

## 7. Export & Download

```bash
# Export best checkpoint
python scripts/export_model.py \
    --checkpoint_dir checkpoints/ \
    --export_dir exported_model/

# Download to your local machine (or push to GCS)
gsutil cp -r exported_model/ gs://your-bucket/models/
```

## 8. Use in Your App

Copy `exported_model/` to your local machine's
`french-accent-voice-engine/` directory and update `MODEL_DIR` in `app.py`.
