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

## Results
| Metric | Value |
| --- | --- |
| Source-in-top-3 (Answerable) | 6/6 (100.0%) |
| Refusal Accuracy | 2/2 (100.0%) |
| Supported Rate | draft labels by AI assistant, pending my human review |
| Mean Latency | 14.65s |

*Note: Results computed over 8 of 10 completed questions (eval-08, eval-10 failed with provider errors).*

## Status and Known Gaps
- **Security Audit:** The git history was recreated after a secret was found in an early commit and the key was rotated.
- **Quota Limits:** The free-tier daily limit (20 requests/day, 429) interrupted the dev rerun and the first eval attempts.
- **Reliability Fixes:** After the freeze, a retry loop and 429-aware handling were added to [answerer.py](file:///d:/ForwardDeployEnginerSkill/Task2/src/answerer.py) and `load_dotenv(override=True)` to [config.py](file:///d:/ForwardDeployEnginerSkill/Task2/src/config.py) as reliability fixes, with no change to prompts, retrieval settings, or thresholds.
- **Settings:** `MAX_RETRIES=2`.
- **Model Key:** Later runs used a key from a second Google account with the same model, prompt, and settings.
- **Corpus:** The knowledge base is a static snapshot of MIT Registrar pages from 2026-12-13.
- **Dev Status:** Dev questions that ended in provider_error (dev-06, dev-07, dev-08, dev-09, dev-10) were not completed after the prompt tweak.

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
