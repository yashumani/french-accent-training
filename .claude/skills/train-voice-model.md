---
name: train-voice-model
description: Run the full voice model training pipeline — prepare dataset, train XTTS-v2, export model
triggers:
  - train
  - fine-tune
  - start training
---

# Train Voice Model

Run the complete training pipeline for fine-tuning XTTS-v2 on voice data.

## Steps

1. **Check GPU availability**
```bash
nvidia-smi
```

2. **Verify raw recordings exist**
```bash
ls -la raw_recordings/
```

3. **Prepare dataset** (segment + transcribe)
```bash
python scripts/prepare_dataset.py \
    --input_dir raw_recordings/ \
    --output_dir processed_data/ \
    --language en \
    --whisper_model large-v3
```

4. **Verify dataset**
```bash
cat processed_data/dataset_info.json
head -5 processed_data/metadata.csv
```

5. **Train**
```bash
python scripts/train_xtts.py \
    --dataset_dir processed_data/ \
    --output_dir checkpoints/ \
    --epochs 50 \
    --batch_size 4 \
    --lr 5e-6
```

6. **Export best model**
```bash
python scripts/export_model.py \
    --checkpoint_dir checkpoints/ \
    --export_dir exported_model/
```

7. Report results and next steps to user.
