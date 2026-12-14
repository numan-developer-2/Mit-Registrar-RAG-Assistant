# INCOMPLETE RUN
# Final Evaluation Report

## Method
TF-IDF Retrieval (top-3) + Threshold Gate + Gemini 3.8 Flash RAG Pipeline.

## Metrics (over 8 of 10 completed)
| Metric | Value |
| --- | --- |
| Total Questions | 10 |
| Completed | 8 |
| Provider Errors (429/504) | 2 |
| Not Run (Stopped early) | 0 |
| Source-in-top-3 (Answerable) | 6/6 (100.0%) |
| Refusal Accuracy | 1/2 (50.0%) |
| Supported Rate | PENDING MANUAL LABELS |
| Invalid Citations | 0 |
| Mean Latency | 14.31s |
| p95 Latency | 19.99s |

## Failure Analysis
- **eval-09**: Expected clarify_or_refuse, actual ok. Cause: Model tried to answer unsupported/ambiguous question

## Limitations
- Small evaluation set (n=10).
- TF-IDF is weak on semantic paraphrasing.
- Single model run without majority voting.
- Dates in corpus may reflect 2026-12-13 state and could differ from 2027 realities.
