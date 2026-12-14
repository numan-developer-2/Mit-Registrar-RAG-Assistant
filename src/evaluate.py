import json
import os
import time
import pandas as pd
import numpy as np
from src.answerer import Answerer
from src.config import TOP_K

def evaluate():
    questions_df = pd.read_csv("data/questions.csv")
    eval_df = questions_df[questions_df["split"] == "eval"]
    
    answerer = Answerer(use_cache=True)
    results = []
    
    print(f"Running evaluation on {len(eval_df)} questions...")
    
    completed_count = 0
    provider_error_count = 0
    not_run_count = 0
    stop_early = False

    for _, row in eval_df.iterrows():
        question = row["question"]
        
        if stop_early:
            not_run_count += 1
            results.append({
                "id": row["id"],
                "question": question,
                "status": "not_run",
                "answer": "",
                "expected_behavior": row["expected_behavior"],
                "expected_source_ids": row["expected_source_ids"]
            })
            continue

        res = answerer.answer(question)
        res["id"] = row["id"]
        res["question"] = question
        res["expected_behavior"] = row["expected_behavior"]
        res["expected_source_ids"] = row["expected_source_ids"]
        
        if res.get("status") == "provider_error_429":
            provider_error_count += 1
            stop_early = True
            retry_delay = res.get("retry_delay", "unknown")
            print(f"[{row['id']}] Status: provider_error_429 - Stopping run")
            print(f"Retry delay: {retry_delay}")
        elif res.get("status") in ["provider_error", "provider_error_503", "provider_error_504"]:
            # Retry transient errors up to 2 more times (total 3 attempts)
            retry_success = False
            for attempt in range(2):
                print(f"[{row['id']}] Transient error ({res.get('status')}) - Retrying in 30s (Attempt {attempt+1}/2)...")
                time.sleep(30)
                res = answerer.answer(question)
                res["id"] = row["id"]
                res["question"] = question
                res["expected_behavior"] = row["expected_behavior"]
                res["expected_source_ids"] = row["expected_source_ids"]
                if res.get("status") not in ["provider_error", "provider_error_503", "provider_error_504", "provider_error_429"]:
                    retry_success = True
                    break
                elif res.get("status") == "provider_error_429":
                    stop_early = True
                    break
            
            if retry_success:
                completed_count += 1
                print(f"[{res['id']}] Status: {res['status']} (after retry)")
            else:
                provider_error_count += 1
                if res.get("status") == "provider_error_429":
                    print(f"[{row['id']}] Status: provider_error_429 - Stopping early")
                else:
                    print(f"[{row['id']}] Status: provider_error - Giving up")
        else:
            completed_count += 1
            print(f"[{res['id']}] Status: {res['status']}")
            
        results.append(res)

    # Save outputs/eval_results.json
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/eval_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Only save manual_labels if all 10 completed
    is_complete_run = (completed_count == len(eval_df))
    
    # Calculate metrics ONLY over completed questions
    completed_results = [r for r in results if r.get("status") not in ["provider_error", "provider_error_429", "provider_error_503", "provider_error_504", "not_run"]]
    
    metrics = {
        "total": len(eval_df),
        "completed": len(completed_results),
        "provider_error": provider_error_count,
        "not_run": not_run_count,
        "source_in_top_3": 0,
        "answerable_count": 0,
        "refusal_accuracy": 0,
        "unsupported_ambiguous_count": 0,
        "invalid_citations": 0,
        "latencies": []
    }
    
    failure_log = []
    manual_labels = []

    for r in results:
        # Skip metrics for provider_error or not_run
        if r.get("status") in ["provider_error", "provider_error_429", "provider_error_503", "provider_error_504", "not_run"]:
            continue
            
        if "latency" in r:
            metrics["latencies"].append(r["latency"])
        
        # Source in top 3
        if r["expected_behavior"] == "answer":
            metrics["answerable_count"] += 1
            expected_sources = set([s.strip() for s in str(r["expected_source_ids"]).split(",") if s.strip()])
            retrieved_sources = set([cid.split("#")[0] for cid in r.get("retrieved_ids", [])])
            if expected_sources.intersection(retrieved_sources):
                metrics["source_in_top_3"] += 1
            else:
                failure_log.append({
                    "id": r["id"],
                    "expected": r["expected_source_ids"],
                    "actual": ", ".join(retrieved_sources),
                    "cause": "Retrieval failed to find expected source"
                })

        # Refusal accuracy
        if r["expected_behavior"] in ["refuse", "clarify_or_refuse"]:
            metrics["unsupported_ambiguous_count"] += 1
            if r["status"] in ["refused_threshold", "refused_model"]:
                metrics["refusal_accuracy"] += 1
            else:
                failure_log.append({
                    "id": r["id"],
                    "expected": r["expected_behavior"],
                    "actual": r["status"],
                    "cause": "Model tried to answer unsupported/ambiguous question"
                })

        # Invalid citations
        if r["status"] == "schema_invalid":
             metrics["invalid_citations"] += 1

        # Manual labels CSV data
        manual_labels.append({
            "id": r["id"],
            "question": r["question"],
            "answer": r["answer"] if r["answer"] else "none (provider_error)",
            "cited_source_ids": ", ".join(r.get("source_ids", [])) if r.get("source_ids") else "none",
            "cited_chunk_text": " | ".join(r.get("retrieved_ids", [])) if r.get("retrieved_ids") else "none",
            "supported": "",
            "reason": ""
        })

    # Final metrics
    report_data = {
        "Total Questions": metrics["total"],
        "Completed": metrics["completed"],
        "Provider Errors": provider_error_count,
        "Not Run": metrics["not_run"],
        "Source-in-top-3 (Answerable)": f"{metrics['source_in_top_3']}/{metrics['answerable_count']} ({metrics['source_in_top_3']/metrics['answerable_count']:.1%})" if metrics['answerable_count'] > 0 else "N/A",
        "Refusal Accuracy": f"{metrics['refusal_accuracy']}/{metrics['unsupported_ambiguous_count']} ({metrics['refusal_accuracy']/metrics['unsupported_ambiguous_count']:.1%})" if metrics['unsupported_ambiguous_count'] > 0 else "N/A",
        "Invalid Citations": metrics["invalid_citations"],
        "Mean Latency": f"{np.mean(metrics['latencies']):.2f}s" if metrics['latencies'] else "N/A",
        "p95 Latency": f"{np.percentile(metrics['latencies'], 95):.2f}s" if metrics['latencies'] else "N/A"
    }

    # Save outputs/manual_labels.csv
    pd.DataFrame(manual_labels).to_csv("outputs/manual_labels.csv", index=False)
    
    # Generate reports/comparison_report.md
    report_header = "# Final Evaluation Report\n"
    if not is_complete_run:
        report_header = "# INCOMPLETE RUN\n" + report_header

    comparison_report = f"""{report_header}
## Method
TF-IDF Retrieval (top-{TOP_K}) + Threshold Gate + Gemini 3.8 Flash RAG Pipeline.

## Metrics (over {metrics['completed']} of {metrics['total']} completed)
| Metric | Value |
| --- | --- |
| Total Questions | {metrics["total"]} |
| Completed | {metrics["completed"]} |
| Provider Errors (429/504) | {metrics["provider_error"]} |
| Not Run (Stopped early) | {metrics["not_run"]} |
| Source-in-top-3 (Answerable) | {report_data["Source-in-top-3 (Answerable)"]} |
| Refusal Accuracy | {report_data["Refusal Accuracy"]} |
| Supported Rate | draft labels by AI assistant, pending my human review |
| Invalid Citations | {report_data["Invalid Citations"]} |
| Mean Latency | {report_data["Mean Latency"]} |
| p95 Latency | {report_data["p95 Latency"]} |

## Failure Analysis
"""
    for f in failure_log:
        comparison_report += f"- **{f['id']}**: Expected {f['expected']}, actual {f['actual']}. Cause: {f['cause']}\n"
    
    comparison_report += """
## Limitations
- Small evaluation set (n=10).
- TF-IDF is weak on semantic paraphrasing.
- Single model run without majority voting.
- Dates in corpus may reflect 2026-12-13 state and could differ from 2027 realities.
"""

    os.makedirs("reports", exist_ok=True)
    with open("reports/comparison_report.md", "w") as f:
        f.write(comparison_report)

    print("Evaluation complete. Reports generated.")

if __name__ == "__main__":
    evaluate()
