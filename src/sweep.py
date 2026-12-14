import pandas as pd
import numpy as np
from typing import List, Dict, Tuple
from src.corpus import get_all_chunks, Chunk
from src.retriever import Retriever
import os

def run_sweep():
    # Load questions
    questions_df = pd.read_csv("data/questions.csv")
    dev_questions = questions_df[questions_df["split"] == "dev"]
    
    # Define sweep parameters
    chunk_sizes = [100, 200]
    ngram_ranges = [(1, 1), (1, 2)]
    thresholds = np.linspace(0, 0.3, 31) # 0.0, 0.01, ..., 0.3
    
    results = []
    
    for chunk_size in chunk_sizes:
        for ngram_range in ngram_ranges:
            # Prepare retriever for this setting
            overlap = int(chunk_size * 0.2)
            chunks = get_all_chunks("data/corpus", chunk_size, overlap)
            retriever = Retriever(ngram_range=ngram_range)
            retriever.fit(chunks)
            
            # Evaluate each question under these settings (threshold-independent metrics first)
            q_results = []
            for _, row in dev_questions.iterrows():
                query = row["question"]
                expected_ids = set(row["expected_source_ids"].split(", ")) if pd.notna(row["expected_source_ids"]) else set()
                behavior = row["expected_behavior"]
                
                top_results = retriever.retrieve(query, top_k=3)
                top_scores = [score for _, score in top_results]
                top_source_ids = [chunk.source_id for chunk, _ in top_results]
                
                # Source level hit@3
                hit_at_3 = 0
                if behavior == "answer" or behavior == "note_conflict":
                    if any(eid in top_source_ids for eid in expected_ids):
                        hit_at_3 = 1
                
                q_results.append({
                    "id": row["id"],
                    "behavior": behavior,
                    "expected_ids": expected_ids,
                    "top_score": top_scores[0] if top_scores else 0,
                    "top_source_ids": top_source_ids,
                    "hit_at_3": hit_at_3
                })
                
            # Now evaluate across thresholds
            for threshold in thresholds:
                correct_refusals = 0
                total_refusal_questions = 0
                hits = 0
                total_answer_questions = 0
                
                for q in q_results:
                    # Refusal gate logic
                    is_refused = q["top_score"] < threshold
                    
                    if q["behavior"] in ["refuse", "clarify_or_refuse"]:
                        total_refusal_questions += 1
                        if is_refused:
                            correct_refusals += 1
                    elif q["behavior"] in ["answer", "note_conflict"]:
                        total_answer_questions += 1
                        if not is_refused and q["hit_at_3"]:
                            hits += 1
                
                results.append({
                    "chunk_size": chunk_size,
                    "ngram": f"{ngram_range}",
                    "threshold": round(threshold, 2),
                    "hit_at_3_rate": hits / total_answer_questions if total_answer_questions > 0 else 0,
                    "refusal_acc": correct_refusals / total_refusal_questions if total_refusal_questions > 0 else 0
                })
                
    results_df = pd.DataFrame(results)
    os.makedirs("outputs", exist_ok=True)
    results_df.to_csv("outputs/retrieval_sweep.csv", index=False)
    print("Sweep complete. Results saved to outputs/retrieval_sweep.csv")

if __name__ == "__main__":
    run_sweep()
