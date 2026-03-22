# French Accent Voice Training

## Project Overview
Fine-tuning pipeline for XTTS-v2 voice cloning model. Takes raw voice recordings,
prepares training data, and fine-tunes the model to accurately clone a specific
speaker's voice for French accent generation.

## Architecture
- **Base Model**: XTTS-v2 (Coqui TTS) — 350M params, multilingual
- **Training Strategy**: Freeze encoder, fine-tune GPT decoder only (efficient)
- **Dataset Format**: LJSpeech (metadata.csv + wavs/)
- **Target Platform**: GCP Vertex AI Workbench with T4/V100/A100 GPU

## Project Structure
```
french-accent-training/
├── CLAUDE.md                      # This file
├── requirements.txt               # Python dependencies
├── transcript_to_read.txt         # Script to read for voice recording
├── scripts/
│   ├── prepare_dataset.py         # Raw audio → segmented + transcribed dataset
│   ├── train_xtts.py              # Fine-tune XTTS-v2 on prepared dataset
│   └── export_model.py            # Export best checkpoint for deployment
├── docs/
│   ├── SETUP_GCP.md               # GCP Vertex AI Workbench setup
│   ├── RECORDING_GUIDE.md         # How to record voice data
│   └── TRAINING_GUIDE.md          # Training pipeline walkthrough
├── raw_recordings/                # Place raw WAV/MP3 recordings here
├── processed_data/                # Output of prepare_dataset.py
└── .claude/
    └── skills/                    # Claude skills for this project
```

## Key Commands
```bash
# Step 1: Prepare dataset from raw recordings
python scripts/prepare_dataset.py --input_dir raw_recordings/ --output_dir processed_data/

# Step 2: Train (adjust batch_size based on GPU VRAM)
python scripts/train_xtts.py --dataset_dir processed_data/ --epochs 50 --batch_size 4

# Step 3: Export best model
python scripts/export_model.py --checkpoint_dir checkpoints/ --export_dir exported_model/
```

## Important Notes
- GPU with 12GB+ VRAM required for training (T4 minimum)
- Dataset should be 5+ minutes of clean speech for good results
- Training takes ~40 min on T4, ~20 min on V100, ~10 min on A100
- The exported model replaces the base XTTS-v2 in the french-accent-voice-engine app
- Keep raw_recordings/ safe — you may want to re-train with different hyperparams

## Related Project
The inference app lives at: `french-accent-voice-engine/` (separate repo)
After training, copy `exported_model/` there and update `MODEL_DIR` in `app.py`.

## Code Style
- Python 3.9+
- Use argparse for all CLI scripts
- Print progress with tqdm
- Save all metadata as JSON alongside outputs
