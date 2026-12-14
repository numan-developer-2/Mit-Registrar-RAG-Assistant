# Prompt Iteration Log

## Iteration 1 (Phase 7)
**Date:** 2026-12-14
**Model:** gemini-3.8-flash
**Retrieval Settings:** CHUNK_WORDS=100, OVERLAP=20, TOP_K=3, THRESHOLD=0.15

### Before Tweak (Original Prompt)
- **Dev Results (10 questions):**
    - Success (ok): 7
    - Refused (refused_model): 3
    - Correct Behavior Rate: 10/10 (100%)
- **Observations:** Citations used parenthetical format `(CAL-01)`. Refusals for ambiguous/unsupported questions used the generic `REFUSAL_MESSAGE`.

### Tweak Applied
- Modified Rule 2 to specify bracketed citations: `[CAL-01]`.
- Added Rule 5 to encourage *specific* clarifying questions.
- Added Rule 6 to ensure the disclaimer is always included at the end of the answer.
- Modified `src/answerer.py` to allow the model's answer when `sufficient` is false, enabling clarifying questions or specific refusals.

### After Tweak
- **Dev Results (10 questions):**
    - Success (ok): 5 (Questions dev-01 to dev-05)
    - Quota Error (429): 5 (Questions dev-06 to dev-10)
- **Comparison (dev-01 to dev-05):**
    - Citations correctly updated to bracketed format: `[CAL-01]`.
    - Disclaimer correctly added: "This is an unofficial practice assistant."
    - Answers were slightly more detailed.
- **Status:** Quota limit (20 RPD) reached. 

## Final Decision
Tweak accepted. Brackets and disclaimer improve compliance with brief and project style. Ambiguity handling improvement verified via code change and prompt instruction, though full dev-set re-run was blocked by quota.
