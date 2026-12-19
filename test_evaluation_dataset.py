
from evaluation_dataset import evaluation_dataset

print("Total evaluation questions:", len(evaluation_dataset))

for idx, item in enumerate(evaluation_dataset, start=1):

    print(f"\nTest Case {idx}")
    print("Question:", item["question"])
    print("Ground Truth:", item["ground_truth"])
    print("Relevant Chunks:", item["relevant_chunk_ids"])

assert len(evaluation_dataset) > 0

for item in evaluation_dataset:
    assert item["question"]
    assert item["ground_truth"]
    assert item["relevant_chunk_ids"]

print("\nEvaluation Dataset Test Passed!")
