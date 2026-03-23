---
name: Voice Model Research
description: Comparison of open-source TTS/voice cloning models and ElevenLabs architecture insights (March 2025)
type: reference
---

# Voice Model Research (March 2025)

## Current Model: XTTS-v2
- Best fine-tuning ecosystem (AllTalk guides, community support)
- 12GB VRAM minimum, 16GB+ recommended
- Only GPT encoder is fine-tuned (HiFiGAN frozen)
- Known issue: language="fr" shifts pitch female → fixed with pitch correction post-processing
- Sweet spot: 30-40 min of clean training data

## Best Zero-Shot Alternative: F5-TTS
- Flow Matching + DiT architecture — best open-source quality
- Near real-time, rivals ElevenLabs quality
- Less fine-tuning community support (newer)
- Upgrade path after XTTS-v2 phase

## Promising New Model: Chatterbox (Resemble AI, 2025)
- MIT licensed, open source
- Claims to beat ElevenLabs in blind evals
- 23 languages, built-in watermarking
- No fine-tuning ecosystem yet (too new)
- GitHub: https://github.com/resemble-ai/chatterbox

## ElevenLabs Architecture (What Is Public)
- Black box — no published paper
- Likely hybrid autoregressive + flow matching
- Flash v2.5: ~75ms latency, 32 languages
- Quality benchmark for our app to beat

## Hardware: RTX 3060 12GB (Yashu's local machine)
- CAN fine-tune XTTS-v2 at batch_size=1
- OOM risk — use CUDA Sysmem Fallback on Windows
- GCP T4 (16GB) is more stable for production runs
- GCP A100 is fastest (~30-60min for full run)

**How to apply:** Reference when user asks about model upgrades, training hardware, or ElevenLabs comparisons.
