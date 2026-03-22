---
name: Inference App Context
description: Details about the companion French Accent Voice Engine inference app
type: project
---

**Location:** C:\Users\yashu\Desktop\french-accent-voice-engine\
**Conda env:** french-accent (Python, PyTorch 2.5.1+cu121, Gradio 6.9)
**Model:** XTTS-v2 loaded from LOCALAPPDATA/tts/tts_models--multilingual--multi-dataset--xtts_v2
**Port:** Gradio on 127.0.0.1:7860

**Key files:**
- app.py — Main Gradio app with voice registration, text-to-French, audio-to-French tabs
- voice_samples/ — Saved voice reference WAVs (yashu_voice.wav, demo_female.wav, etc.)
- outputs/ — Generated audio files

**Known issues fixed:**
- repetition_penalty passed as int instead of float → added float() cast
- Gender/pitch shift with language="fr" → added torchaudio pitch correction post-processing

**How to apply:** After fine-tuning, the exported model replaces the base XTTS-v2 model.
Update MODEL_DIR in app.py to point to the fine-tuned checkpoint.
