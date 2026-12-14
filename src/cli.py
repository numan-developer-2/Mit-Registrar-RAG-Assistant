import argparse
import json
import pandas as pd
import os
from src.answerer import Answerer

import utils.transport
import utils.session
def main():
    parser = argparse.ArgumentParser(description="University Information Assistant CLI")
    subparsers = parser.add_subparsers(dest="command")

    # Ask command
    ask_parser = subparsers.add_parser("ask", help="Ask a single question")
    ask_parser.add_argument("question", type=str, help="The question to ask")
    ask_parser.add_argument("--no-cache", action="store_true", help="Disable on-disk cache")

    # Run command
    run_parser = subparsers.add_parser("run", help="Run a batch of questions")
    run_parser.add_argument("--split", choices=["dev", "eval"], required=True, help="The question split to run")
    run_parser.add_argument("--no-cache", action="store_true", help="Disable on-disk cache")
    run_parser.add_argument("--verbose", action="store_true", help="Print detailed results")

    args = parser.parse_args()

    if args.command == "ask":
        answerer = Answerer(use_cache=not args.no_cache)
        result = answerer.answer(args.question)
        print(f"Q: {args.question}")
        print(f"A: {result['answer']}")
        if "source_ids" in result:
            print(f"Sources: {', '.join(result['source_ids'])}")
        print(f"Status: {result['status']}, Latency: {result['latency']:.2f}s")

    elif args.command == "run":
        questions_df = pd.read_csv("data/questions.csv")
        split_df = questions_df[questions_df["split"] == args.split]
        
        answerer = Answerer(use_cache=not args.no_cache)
        results = []
        
        print(f"Running {len(split_df)} questions from split: {args.split}")
        
        for _, row in split_df.iterrows():
            question = row["question"]
            res = answerer.answer(question)
            res["id"] = row["id"]
            res["question"] = question
            results.append(res)
            
            if args.verbose:
                print(f"[{res['id']}] Status: {res['status']}, Latency: {res['latency']:.2f}s")

        # Save outputs
        os.makedirs("outputs", exist_ok=True)
        json_path = f"outputs/answers_{args.split}.json"
        csv_path = f"outputs/answers_{args.split}.csv"
        
        with open(json_path, "w") as f:
            json.dump(results, f, indent=2)
            
        # Convert to flat CSV
        flat_results = []
        for r in results:
            flat_results.append({
                "id": r["id"],
                "question": r["question"],
                "retrieved_ids": ", ".join(r.get("retrieved_ids", [])),
                "scores": ", ".join([f"{s:.2f}" for s in r.get("scores", [])]),
                "answer": r["answer"],
                "citations": ", ".join(r.get("source_ids", [])),
                "status": r["status"],
                "latency": r["latency"]
            })
        pd.DataFrame(flat_results).to_csv(csv_path, index=False)
        print(f"Finished batch run. Results saved to {json_path} and {csv_path}")

if __name__ == "__main__":
    main()
