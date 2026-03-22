---
name: check-training-status
description: Check the status of an ongoing or completed training run
triggers:
  - check training
  - training status
  - how is training going
---

# Check Training Status

## Steps

1. **Check if training is running**
```bash
ps aux | grep train_xtts | grep -v grep
nvidia-smi
```

2. **Check latest logs**
```bash
ls -lt checkpoints/*/
tail -50 checkpoints/*/trainer_0_log.txt 2>/dev/null || echo "No logs found"
```

3. **Check for completed checkpoints**
```bash
find checkpoints/ -name "*.pth" -exec ls -lh {} \;
find checkpoints/ -name "best_model*" -exec ls -lh {} \;
```

4. **Check dataset info**
```bash
cat processed_data/dataset_info.json 2>/dev/null || echo "No dataset prepared"
```

5. Report findings to user.
