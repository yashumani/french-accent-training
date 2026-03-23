# Voice Cloning Model Comparison — Research Report (March 2025)

> Research for choosing the best model for the French Accent Voice Engine.
> Goal: Zero-shot voice cloning + French accent transfer with male voice preservation.

---

## TL;DR — Recommendations

| Goal | Best Model |
|------|-----------|
| **Best zero-shot (no training)** | F5-TTS or Chatterbox Turbo |
| **Best for fine-tuning YOUR voice** | XTTS-v2 (most community support) |
| **Best quality ceiling** | F5-TTS (flow matching + DiT) |
| **Fastest inference** | Chatterbox Turbo (~200ms) |
| **Lowest GPU requirement** | OpenVoice v2 |
| **ElevenLabs alternative** | F5-TTS + fine-tune |

**Current stack:** XTTS-v2 ← Best choice for fine-tuning with documented pipeline.
**Next upgrade path:** F5-TTS ← Better zero-shot quality when ready.

---

## 1. XTTS-v2 (Coqui TTS) — Current Model

**Architecture:** Autoregressive GPT encoder + HiFiGAN vocoder. Speaker-conditioned via learned speaker embedding from 6–30s reference audio.

| Dimension | Rating | Notes |
|-----------|--------|-------|
| Zero-shot cloning quality | ★★★★ | Good. Needs 6s minimum reference. |
| Accent/language transfer | ★★★★ | 17+ languages, cross-lingual cloning works |
| Fine-tuning ease | ★★★★★ | Best-in-class community support, AllTalk guides, Colab notebooks |
| GPU requirements | ★★★★ | 12GB VRAM (tight), 16GB recommended |
| Active development | ★★ | Coqui shut down 2024 — community maintained |

**Fine-tuning details:**
- Only the GPT encoder is fine-tuned (HiFiGAN decoder frozen)
- Sweet spot: **30–40 minutes** of clean voice data
- Training time: ~3–5hr on T4, ~40min on A100
- Known issue: `language="fr"` can shift pitch toward female — fixed with pitch correction post-processing

**Resources:**
- AllTalk Simple Guide: https://github.com/erew123/alltalk_tts/wiki/XTTS-Model-Finetuning-Guide-(Simple-Version)
- AllTalk Advanced Guide: https://github.com/erew123/alltalk_tts/wiki/XTTS-Model-Finetuning-Guide-(Advanced-Version)

---

## 2. F5-TTS — Recommended Upgrade

**Architecture:** Flow Matching + Diffusion Transformer (DiT). Non-autoregressive — iteratively denoises noise into speech. No sequential bottleneck.

| Dimension | Rating | Notes |
|-----------|--------|-------|
| Zero-shot cloning quality | ★★★★★ | Best open-source, rivals ElevenLabs |
| Accent/language transfer | ★★★★ | Multilingual, generalizes well |
| Fine-tuning ease | ★★★ | Less community docs than XTTS-v2 (newer) |
| GPU requirements | ★★★★ | ~12–16GB VRAM |
| Active development | ★★★★★ | Very active 2024–2025 |

**Why consider it:**
- Consistently ranked #1 in open-source TTS quality benchmarks
- Near real-time inference performance
- Flow matching produces more natural prosody than autoregressive

**Migration path from XTTS-v2:** Same dataset format (LJSpeech). Different training API. Check `huggingface.co/SWivid/F5-TTS`.

---

## 3. Chatterbox TTS (Resemble AI, 2025) — MIT Licensed

**Architecture:** Not fully disclosed. Built-in neural watermarking (Perth). Emotion exaggeration control.

| Dimension | Rating | Notes |
|-----------|--------|-------|
| Zero-shot cloning quality | ★★★★★ | Claims to beat ElevenLabs (63.75% preference in their evals) |
| Accent/language transfer | ★★★★ | 23 languages (Chatterbox Multilingual) |
| Fine-tuning ease | ★★ | Very new — no community fine-tuning guides yet |
| GPU requirements | ★★★ | Unknown for fine-tuning |
| Active development | ★★★★★ | MIT licensed, actively maintained |

**Key feature:** Paralinguistic tags `[laugh]`, `[cough]`, `[sigh]` in Turbo model.
**GitHub:** https://github.com/resemble-ai/chatterbox

---

## 4. StyleTTS2

**Architecture:** Diffusion-based style modeling + adversarial training. Parallel synthesis (not autoregressive).

| Dimension | Rating | Notes |
|-----------|--------|-------|
| Zero-shot cloning quality | ★★★★ | Excellent for English |
| Accent/language transfer | ★★ | Primarily English — not designed for cross-lingual |
| Fine-tuning ease | ★★ | No official GUI, needs H100-class hardware for full training |
| GPU requirements | ★ | 16GB+ recommended; community reports H100 80GB for full training |

**Verdict for this project:** Not recommended — too hard to fine-tune, limited French support.

---

## 5. OpenVoice v2 (MyShell AI)

**Architecture:** Two-stage: base TTS + lightweight tone color converter. Speaker identity decoupled from language module.

| Dimension | Rating | Notes |
|-----------|--------|-------|
| Zero-shot cloning quality | ★★★ | Lower ceiling, optimized for speed |
| Accent/language transfer | ★★★★ | Decoupled speaker/language — good for accent transfer |
| Fine-tuning ease | ★★★★ | Simple architecture |
| GPU requirements | ★★★★★ | Runs on CPU; GPU is very fast even on low-end |

**This was our original stack.** Replaced by XTTS-v2 for better voice preservation quality.
**Still useful:** The decoupled architecture concept inspired our pitch correction post-processing.

---

## 6. ElevenLabs — What We Know

ElevenLabs does **not** publish their architecture. Known facts from public sources:

- **Models:** Multilingual v2, Turbo v2/v2.5, Flash v2/v2.5
- **Flash v2.5:** ~75ms latency, 32 languages
- **Voice cloning:** "Mathematical representation" of voice using transformer architectures with prosody modeling (deliberately vague in docs)
- **Likely approach:** Hybrid autoregressive + flow-matching or diffusion (consistent with VALL-E, VoiceCraft contemporaries)
- **Instant cloning:** Few seconds to 1 minute of audio
- **Professional cloning:** Hours of curated audio

**Key insight:** ElevenLabs is the quality benchmark to beat. Open-source equivalent in quality: **F5-TTS + fine-tuning**.

---

## Hardware Comparison: Your RTX 3060 vs GCP T4

| Spec | RTX 3060 12GB (Local) | T4 16GB (GCP) | A100 40GB (GCP) |
|------|----------------------|----------------|-----------------|
| VRAM | 12GB | 16GB | 40GB |
| FP16 TFLOPS | ~25 | ~65 | ~312 |
| XTTS-v2 fine-tune | ✅ (batch_size=1, tight) | ✅ (batch_size=4, stable) | ✅ (batch_size=8+) |
| Est. training time* | 2–4 hours | 3–5 hours | 30–60 min |
| GCP cost | Free (local) | ~$1.50/hr → ~$5–8 total | ~$3.50/hr → ~$2–3 total |

*30-min dataset, 100 epochs

**Can you train on your local RTX 3060?** YES — but:
- Use `batch_size=1`
- Enable CUDA Sysmem Fallback (Windows driver setting)
- Need 24GB+ system RAM
- Risk of OOM errors — GCP T4 is more stable for production runs

---

## Recommended Training Strategy

### Phase 1 (Now): XTTS-v2 Fine-Tuning on GCP T4
- Record 30–40 minutes of voice using `transcript_to_read.txt` + extra content
- Run training on GCP Vertex AI Workbench with T4
- Cost: ~$5–8 total

### Phase 2 (Future): F5-TTS Migration
- Once XTTS-v2 results are validated, experiment with F5-TTS
- Same dataset, better zero-shot quality
- Larger fine-tuning community emerging in 2025

### Phase 3 (Future): Chatterbox Exploration
- MIT licensed, actively maintained, claims ElevenLabs-beating quality
- Fine-tuning ecosystem will mature — monitor GitHub

---

*Last updated: March 2025 | Sources: Inferless, Resemble AI blog, ElevenLabs docs, Coqui docs, AllTalk wiki*
