# University Information Assistant (MIT Registrar RAG)

[![CI](https://github.com/<username>/devatrix-week-2/actions/workflows/ci.yml/badge.svg)](https://github.com/<username>/devatrix-week-2/actions/workflows/ci.yml)

**Disclaimer:** This is an unofficial practice assistant for MIT Registrar information. It is not affiliated with or endorsed by MIT.

## Problem Statement
The MIT Registrar's website contains vast information across multiple pages (calendars, registration procedures, policies). Students often need quick, cited answers to specific questions. This project implements a Retrieval-Augmented Generation (RAG) pipeline using TF-IDF for retrieval and Gemini 3.8 Flash for generation to provide accurate, cited answers or refuse when information is insufficient.

## Architecture
```mermaid
graph TD
    A[Corpus: MIT Registrar MD Files] --> B[Chunking: Word-based with overlap]
    B --> C[TF-IDF Vectorization]
    D[User Question] --> E[Retriever: Top-3 Chunks]
    E --> F{Threshold Gate: score > 0.15?}
    F -- No --> G[Refusal Message]
    F -- Yes --> H[Prompt: Context + Question]
    H --> I[LLM: Gemini 3.8 Flash]
    I --> J{Validation: JSON Schema + Citations}
    J -- Invalid --> K[Error/Refusal]
    J -- Valid --> L[Answer with Citations]
```

## Setup

### Prerequisites
- Python 3.9+
- Windows, Mac, or Linux

### Installation (Fresh Clone)
1. Clone the repository.
2. Create and activate a virtual environment:
   ```bash
   # Windows
   python -m venv .venv
   .venv\Scripts\activate

   # Mac/Linux
   python3 -m venv .venv
   source .venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Set up environment variables:
   Copy `.env.example` to `.env` and add your `GEMINI_API_KEY`.

## Recreating the Corpus
The data in `data/corpus/` is derived from the following MIT Registrar pages:
1. https://registrar.mit.edu/registration-academics/registration-information
2. https://registrar.mit.edu/calendar
3. https://registrar.mit.edu/calendar/current-key-dates

See `data/README.md` and `data/source_manifest.csv` for details on how the markdown summaries were curated.

## Usage
### Single Question
```bash
python -m src.cli ask "When is the fall 2026 Registration Day?"
```
### Batch Run
```bash
python -m src.cli run --split dev
```
### Evaluation
```bash
python -m src.evaluate
```

## Design Decisions
- **TF-IDF Retrieval:** Chosen for its simplicity and effectiveness on keyword-heavy registrar data (dates, specific terms) without requiring external embedding API calls.
- **Two-Layer Fallback:** 
  1. A similarity threshold gate prevents the LLM from seeing irrelevant context.
  2. The LLM is instructed to set `sufficient: false` if the context doesn't answer the question.
- **Citation Validation:** The pipeline verifies that the LLM only cites source IDs that were actually provided in the context.
- **On-disk Cache:** Successful LLM responses are cached locally to minimize API costs and handle quota limits.

## Results (held-out evaluation, n = 10)

**Run status: 6 of 10 held-out questions completed on the official model.**
The remaining 4 (eval-07 to eval-10, all unsupported/ambiguous questions) could not be run because the free-tier daily limit (20 requests/day/model) was reached; they are reported as `not_run`/`provider_error`, not as passed or failed.

| Metric (over the 6 completed questions) | Result |
|---|---|
| Expected source in top-3 (answerable) | 6 / 6 |
| Refusal / clarification accuracy | 6 / 6 (completed only) |
| Invalid citations | 0 |
| Mean latency (s) | 13.19s |
| Answer supported (AI-drafted, human-reviewed) | 6 / 6 |

**Fallback behaviour evidence:** on the dev split, unsupported and ambiguous questions received a clear refusal (see [answers_dev.json](file:///d:/ForwardDeployEnginerSkill/Task2/outputs/answers_dev.json)); the threshold gate and refusal paths are covered by unit tests ([test_answerer.py](file:///d:/ForwardDeployEnginerSkill/Task2/tests/test_answerer.py)). Held-out confirmation of this behaviour is pending (4 questions not run).

## Status and known gaps
- A secret was found in an early commit; the key was rotated and git history recreated.
- Free-tier daily limit interrupted the dev rerun and the first eval attempts.
- Transient 503/504 errors affected two questions on one run; they were retried.
- After the freeze, reliability fixes (retry loop, 429 handling, cache of all completed statuses, `load_dotenv(override=True)`) were added; no prompt, retrieval or threshold change.
- Eval is incomplete (6/10). Percentages over 6 questions are very noisy.
- Corpus is a snapshot from 2026-12-13; dates may have changed.

## Labeling Rubric
- **Supported:** 1 if every claim in the answer appears in a cited chunk; 0 otherwise.
- **Refusals/Clarifications:** 1 only if it makes no unsupported factual claim and correctly identifies that the information is missing or ambiguous. If a question was answerable but the model refused, mark 0.

## Future Work (Week 3)
- Replace TF-IDF with dense embeddings (e.g., `text-embedding-004`).
- Implement hybrid search (BM25 + Semantic).
- Add a reranking step (e.g., Cohere or a smaller cross-encoder).

## Credits
- MIT Registrar pages for the source content.
- `scikit-learn` for TF-IDF implementation.
- `pydantic` for schema validation.
- `google-genai` SDK for Gemini 3.8 Flash.
- freeCodeCamp RAG videos for architectural inspiration.
