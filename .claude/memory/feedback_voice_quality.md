---
name: Voice Quality Preferences
description: Yashu's preferences and feedback on voice output quality
type: feedback
---

The output must sound male, matching Yashu's natural voice pitch (~166 Hz median F0).
Previous zero-shot outputs at ~201 Hz were rejected as "female version of me."

**Why:** XTTS-v2 French mode shifts pitch upward due to training data distribution.
The user considers this the primary quality issue to solve.

**How to apply:** Always verify output pitch matches reference. If fine-tuned model still
shows pitch shift, the pitch correction post-processing should remain as a safety net.
Prefer lower temperature (0.1-0.3) and higher conditioning length (24-30) for voice fidelity.
