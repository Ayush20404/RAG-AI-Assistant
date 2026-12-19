
import json
from datetime import date

evaluation_summary = {
    "evaluation_date": str(date.today()),
    "dataset_size": 4,

    "retrieval_evaluation": {
        "metric": "Mean Reciprocal Rank (MRR)",
        "score": 0.875
    },

    "generation_evaluation": {
        "metric": "Average Token F1",
        "score": 0.6272
    },

    "limitations": [
        "Evaluation dataset contains only four questions.",
        "Token F1 measures lexical overlap, not semantic correctness.",
        "Results are an initial baseline, not production-level benchmarks."
    ]
}

with open("evaluation_summary.json", "w") as file:
    json.dump(evaluation_summary, file, indent=4)

print("\nEvaluation Summary")
print("-" * 40)
print(f"Dataset Size: {evaluation_summary['dataset_size']}")
print(f"Retrieval MRR: {evaluation_summary['retrieval_evaluation']['score']}")
print(f"Generation F1: {evaluation_summary['generation_evaluation']['score']}")
print("\nReport saved to evaluation_summary.json")
