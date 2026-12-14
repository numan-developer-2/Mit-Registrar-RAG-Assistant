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
| Refusal Accuracy | N/A |
| Supported Rate | draft labels by AI assistant, pending my human review |
| Invalid Citations | 0 |
| Mean Latency | 13.19s |
| p95 Latency | 17.56s |

## Failure Analysis

## Limitations
- Small evaluation set (n=10).
- TF-IDF is weak on semantic paraphrasing.
- Single model run without majority voting.
- Dates in corpus may reflect 2026-12-13 state and could differ from 2027 realities.
