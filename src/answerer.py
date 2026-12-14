import json
import hashlib
import os
import time
import logging
from typing import List, Dict, Optional, Tuple
from pydantic import BaseModel, Field, ValidationError
from google import genai
from google.genai import types
from src.config import (
    GEMINI_API_KEY, MODEL_ID, TOP_K, THRESHOLD, 
    TIMEOUT_MS, MAX_RETRIES, PROMPT_VERSION,
    CHUNK_WORDS, OVERLAP, NGRAM_MIN, NGRAM_MAX
)
from src.corpus import get_all_chunks, Chunk
from src.retriever import Retriever

# Logging setup
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class AnswerSchema(BaseModel):
    answer: str = Field(description="The answer to the question based on the provided context.")
    sufficient: bool = Field(description="Whether the provided context was sufficient to answer the question.")
    source_ids: List[str] = Field(description="List of source IDs cited in the answer.")

REFUSAL_MESSAGE = "I am sorry, but I cannot answer this question with the provided information. This is an unofficial practice assistant."

class Answerer:
    def __init__(self, use_cache: bool = True):
        self.client = genai.Client(api_key=GEMINI_API_KEY, http_options={'timeout': TIMEOUT_MS})
        self.retriever = Retriever(ngram_range=(NGRAM_MIN, NGRAM_MAX))
        chunks = get_all_chunks("data/corpus", CHUNK_WORDS, OVERLAP)
        self.retriever.fit(chunks)
        self.use_cache = use_cache
        self.cache_dir = "outputs/cache"
        os.makedirs(self.cache_dir, exist_ok=True)

    def _get_cache_key(self, question: str, chunks: List[Chunk], prompt_hash: str = "") -> str:
        chunk_ids = sorted([c.chunk_id for c in chunks])
        config_str = f"{MODEL_ID}-{PROMPT_VERSION}-{CHUNK_WORDS}-{OVERLAP}-{NGRAM_MIN}-{NGRAM_MAX}-{prompt_hash}"
        key_content = f"{config_str}-{question}-{''.join(chunk_ids)}"
        return hashlib.sha256(key_content.encode()).hexdigest()

    def _get_from_cache(self, key: str) -> Optional[Dict]:
        if not self.use_cache:
            return None
        cache_path = os.path.join(self.cache_dir, f"{key}.json")
        if os.path.exists(cache_path):
            with open(cache_path, "r") as f:
                return json.load(f)
        return None

    def _save_to_cache(self, key: str, data: Dict):
        if data.get("status") in ["provider_error", "provider_error_429", "provider_error_503", "provider_error_504"]:
            return
        cache_path = os.path.join(self.cache_dir, f"{key}.json")
        with open(cache_path, "w") as f:
            json.dump(data, f)

    def _call_llm(self, prompt: str) -> Tuple[Optional[str], str, float]:
        start_time = time.perf_counter()
        
        config = types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
            http_options={'timeout': TIMEOUT_MS},
            # Disable SDK retry as per brief
            # Note: The SDK version might differ slightly in how it handles retry options. 
            # We'll use our own retry loop.
        )

        for attempt in range(MAX_RETRIES):
            try:
                response = self.client.models.generate_content(
                    model=MODEL_ID,
                    contents=prompt,
                    config=config
                )
                latency = time.perf_counter() - start_time
                
                if not response.text:
                    return None, "provider_error", latency
                
                return response.text, "ok", latency
            except Exception as e:
                err_msg = str(e).lower()
                is_429 = "429" in err_msg or "quota" in err_msg or "rate limit" in err_msg
                is_503 = "503" in err_msg or "unavailable" in err_msg
                is_504 = "504" in err_msg or "timeout" in err_msg or "deadline" in err_msg
                logger.warning(f"LLM call attempt {attempt+1} failed: {e}")
                if attempt < MAX_RETRIES - 1 and not is_429:
                    wait_time = 2 ** attempt # Simple exponential backoff
                    time.sleep(wait_time)
                else:
                    if is_429: 
                        status = "provider_error_429"
                        # Extract retry delay if possible
                        retry_delay = "unknown"
                        if "retry in " in err_msg:
                            retry_delay = err_msg.split("retry in ")[1].split(".")[0]
                        return {"retry_delay": retry_delay}, status, time.perf_counter() - start_time
                    elif is_503: status = "provider_error_503"
                    elif is_504: status = "provider_error_504"
                    else: status = "provider_error"
                    return None, status, time.perf_counter() - start_time
        
        return None, "provider_error", time.perf_counter() - start_time

    def answer(self, question: str) -> Dict:
        if not question.strip():
            res = {"answer": REFUSAL_MESSAGE, "status": "empty_query", "latency": 0}
            # Cache empty query too
            key_content = f"empty_query-{question}"
            cache_key = hashlib.sha256(key_content.encode()).hexdigest()
            self._save_to_cache(cache_key, res)
            return res

        # 1. Retrieve
        top_results = self.retriever.retrieve(question, top_k=TOP_K)
        retrieved_chunks = [c for c, s in top_results]
        retrieved_ids = [c.chunk_id for c in retrieved_chunks]
        
        # 3. Prompt Preparation
        context = "\n\n".join([f"Source ID: {c.source_id}\nText: {c.text}" for c in retrieved_chunks])
        prompt_template = """You are an unofficial practice assistant for MIT Registrar information. 
Answer the following question ONLY using the provided data passages. 

RULES:
1. Answer only from the provided passages.
2. Cite the source ID in brackets (e.g., [CAL-01]) for each claim made in the answer.
3. If the evidence is insufficient to answer the question accurately, set "sufficient" to false.
4. If the sources conflict, state the conflict clearly and cite both sources.
5. If the question is ambiguous, ask ONE specific clarifying question or refuse politely.
6. Always include the disclaimer "This is an unofficial practice assistant." at the end of your response.
7. Your response must be a valid JSON object with keys: "answer", "sufficient", "source_ids".

DATA PASSAGES:
{context}

QUESTION:
{question}
"""
        prompt_hash = hashlib.sha256(prompt_template.encode()).hexdigest()
        cache_key = self._get_cache_key(question, retrieved_chunks, prompt_hash)
        
        if not top_results or top_results[0][1] < THRESHOLD:
            res = {
                "answer": REFUSAL_MESSAGE, 
                "status": "refused_threshold", 
                "latency": 0,
                "retrieved_ids": retrieved_ids,
                "scores": [s for c, s in top_results]
            }
            self._save_to_cache(cache_key, res)
            return res

        # 2. Cache Check (Updated with prompt template hash)
        cached_res = self._get_from_cache(cache_key)
        if cached_res:
            return cached_res

        # 4. LLM Call
        prompt = prompt_template.format(context=context, question=question)
        raw_output, status, latency = self._call_llm(prompt)
        
        if status != "ok":
            res = {"answer": REFUSAL_MESSAGE, "status": status, "latency": latency}
            if status == "provider_error_429" and isinstance(raw_output, dict):
                res["retry_delay"] = raw_output.get("retry_delay")
            if status not in ["provider_error", "provider_error_429", "provider_error_503", "provider_error_504"]:
                self._save_to_cache(cache_key, res)
            return res

        # 5. Parse and Validate
        try:
            # Handle potential fencing
            raw_text = str(raw_output)
            clean_text = raw_text.strip()
            if clean_text.startswith("```json"):
                clean_text = clean_text[7:]
            if clean_text.endswith("```"):
                clean_text = clean_text[:-3]
            
            data = json.loads(clean_text)
            validated = AnswerSchema(**data)
            
            # Citation check
            valid_source_ids = set(c.source_id for c in retrieved_chunks)
            cited_ids = set(validated.source_ids)
            invalid_citations = cited_ids - valid_source_ids
            
            if invalid_citations:
                status = "schema_invalid" # or a custom "invalid_citation" status
                logger.warning(f"Invalid citations found: {invalid_citations}")

            if not validated.sufficient:
                res = {
                    "answer": validated.answer if validated.answer else REFUSAL_MESSAGE, 
                    "status": "refused_model", 
                    "latency": latency,
                    "retrieved_ids": retrieved_ids
                }
                self._save_to_cache(cache_key, res)
                return res

            result = {
                "answer": validated.answer,
                "sufficient": validated.sufficient,
                "source_ids": validated.source_ids,
                "status": status,
                "latency": latency,
                "retrieved_ids": retrieved_ids,
                "scores": [s for c, s in top_results]
            }
            
            self._save_to_cache(cache_key, result)
            return result

        except (json.JSONDecodeError, ValidationError) as e:
            logger.error(f"Validation error: {e}")
            res = {"answer": REFUSAL_MESSAGE, "status": "bad_json" if isinstance(e, json.JSONDecodeError) else "schema_invalid", "latency": latency}
            self._save_to_cache(cache_key, res)
            return res
