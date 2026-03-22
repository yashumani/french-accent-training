# Voice Recording Guide

## Quick Checklist

- [ ] Quiet room (no AC, fans, traffic)
- [ ] External mic or phone held steady, 6-8 inches from mouth
- [ ] Recording app set to WAV, 44.1kHz or 48kHz, mono
- [ ] Read the transcript naturally — don't rush
- [ ] Total recording: 6-7 minutes

## Recording Setup

### On Phone
1. Use a voice recorder app (iOS Voice Memos, Android Recorder)
2. Set to highest quality / lossless if possible
3. Hold phone 6-8 inches from mouth, slightly off-axis
4. Place phone on a stable surface if possible

### On PC
1. Use Audacity (free) — set to 44100 Hz, mono, 32-bit float
2. External USB mic recommended (even a $20 one is fine)
3. Test levels first — peaks should hit -6 to -3 dB

### On Mac
1. QuickTime Player → File → New Audio Recording
2. Or use GarageBand for more control

## The Transcript

Use `transcript_to_read.txt` included in this repo. It's designed to:

- Cover ~950 words across 6 sections
- Include varied vocabulary and sentence structures
- Exercise different phonemes and speaking styles
- Include emotional variation (excitement, thoughtfulness, humor)
- Take approximately 6-7 minutes at natural pace

## Tips for Best Quality

1. **Warm up** — read a paragraph silently first, then start recording
2. **Be natural** — don't try to sound "professional" or "radio voice"
3. **Consistent volume** — don't lean in/out from the mic
4. **Breathe normally** — pauses between paragraphs are fine
5. **Re-read mistakes** — if you stumble, just pause and re-read the sentence
6. **Multiple takes** — record 2-3 takes and use the best one

## After Recording

1. Save as WAV file (e.g., `yashu_voice_recording.wav`)
2. Place in the `raw_recordings/` folder
3. Run `python scripts/prepare_dataset.py` to process it

## Optional: Record More for Better Quality

The transcript gives ~7 minutes. For even better results:

- **Read a book chapter aloud** (10-15 minutes extra)
- **Describe your day** spontaneously (5 minutes)
- **Read news articles** for formal speech variety
- **Tell a story** for natural, emotional speech

More varied data = better model. Target 15-30 minutes total.
