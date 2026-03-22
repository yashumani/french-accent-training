---
name: Training Project Context
description: Goals, constraints, and current status of the XTTS-v2 voice fine-tuning project
type: project
---

**Goal:** Fine-tune XTTS-v2 on Yashu's voice to eliminate the gender/pitch shifting issue
when generating French-accented speech. Currently using zero-shot cloning which produces
a female-sounding version of his voice (output F0 ~201Hz vs reference ~166Hz).

**Why:** Zero-shot XTTS-v2 with `language="fr"` draws from French training data which skews
pitch upward. A pitch correction post-processing hack exists but fine-tuning is the proper fix.

**How to apply:** Training should be done on GCP Vertex AI Workbench. The exported model
checkpoint gets copied back to the local machine and dropped into the inference app
(french-accent-voice-engine/ on Desktop). Update MODEL_DIR in app.py to point to it.

**Current status as of 2026-03-22:**
- Inference app is working with pitch correction workaround
- Training repo created and ready to use
- Voice recording transcript prepared (~7 min read)
- Need: Yashu to record his voice, upload to GCP, run training
