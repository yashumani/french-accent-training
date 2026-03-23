# French Accent Voice Training

Fine-tune XTTS-v2 on your voice for accurate French accent generation.

## Quick Start

```bash
# 1. Record your voice using transcript_to_read.txt (~7 min)
# 2. Place recording in raw_recordings/

# 3. Install dependencies
pip install -r requirements.txt

# 4. Prepare dataset
python scripts/prepare_dataset.py --input_dir raw_recordings/

# 5. Train (needs GPU with 12GB+ VRAM)
python scripts/train_xtts.py --dataset_dir processed_data/ --epochs 50

# 6. Export model
python scripts/export_model.py
```

## Docs

- [GCP Setup](docs/SETUP_GCP.md) — Vertex AI Workbench configuration
- [Recording Guide](docs/RECORDING_GUIDE.md) — How to record voice data
- [Training Guide](docs/TRAINING_GUIDE.md) — Full training pipeline walkthrough
- [Model Comparison](docs/MODEL_COMPARISON.md) — XTTS-v2 vs F5-TTS vs Chatterbox vs ElevenLabs

## Project Structure

```
├── transcript_to_read.txt    # Read this aloud to record training data
├── scripts/
│   ├── prepare_dataset.py    # Audio → segmented + transcribed dataset
│   ├── train_xtts.py         # Fine-tune XTTS-v2
│   └── export_model.py       # Export checkpoint for deployment
├── raw_recordings/           # Your voice recordings (WAV)
├── processed_data/           # Prepared dataset (auto-generated)
├── docs/                     # Setup and usage guides
└── .claude/                  # Claude Code config, memory, skills
```
