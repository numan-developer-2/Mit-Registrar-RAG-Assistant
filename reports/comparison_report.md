# INCOMPLETE RUN
# Final Evaluation Report

## Method
TF-IDF Retrieval (top-3) + Threshold Gate + Gemini 3.8 Flash RAG Pipeline.

## Metrics (over 6 of 10 completed)
| Metric | Value |
| --- | --- |
| Total Questions | 10 |
| Completed | 6 |
| Provider Errors (429/504) | 1 |
| Not Run (Stopped early) | 3 |
| Source-in-top-3 (Answerable) | 6/6 (100.0%) |
| Refusal Accuracy | 0/0 (N/A) |
| Supported Rate | draft labels by AI assistant, pending my human review |
| Invalid Citations | 0 |
| Mean Latency | 13.19s |
| p95 Latency | 17.56s |

## Failure Analysis
- **eval-07**: Status: provider_error_429. Cause: Quota limit reached.
- **eval-08**: Status: not_run. Cause: Stopped after eval-07 failure.
- **eval-09**: Status: not_run. Cause: Stopped after eval-07 failure.
- **eval-10**: Status: not_run. Cause: Stopped after eval-07 failure.

## Limitations
- Small evaluation set (n=10).
- TF-IDF is weak on semantic paraphrasing.
- Single model run without majority voting.
- Dates in corpus reflect 2026-12-13 state.
