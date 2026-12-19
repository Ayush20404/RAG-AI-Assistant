
import re
import numpy as np

from pdf_loader import load_pdf_pages
from chunker import semantic_chunk_pages
from embedder import create_embeddings
from vector_store import create_vector_store
from retriever import retrieve_chunks
from reranker import rerank_chunks
from query_expansion import expand_query

from config import client
from models import CHAT_MODEL
from prompts import RAG_PROMPT

from evaluation_dataset import evaluation_dataset


# -----------------------------------------
# 1. Load PDF and build retrieval index
# -----------------------------------------

pdf_path = "uploaded.pdf"

print("\nLoading PDF...")

pages = load_pdf_pages(pdf_path)
page_chunks = semantic_chunk_pages(pages)

for chunk in page_chunks:
    chunk["source"] = pdf_path
    chunk["document_type"] = "pdf"

chunks = [chunk["text"] for chunk in page_chunks]

print(f"Total chunks: {len(chunks)}")

print("\nGenerating embeddings...")

embeddings = create_embeddings(chunks)
index = create_vector_store(embeddings)


# -----------------------------------------
# 2. Answer evaluation function
# -----------------------------------------

def calculate_f1(generated, expected):

    tokenize = lambda text: re.findall(r"\b\w+\b", text.lower())

    generated_tokens = tokenize(generated)
    expected_tokens = tokenize(expected)

    if not generated_tokens or not expected_tokens:
        return 0.0

    generated_counts = {}
    expected_counts = {}

    for word in generated_tokens:
        generated_counts[word] = generated_counts.get(word, 0) + 1

    for word in expected_tokens:
        expected_counts[word] = expected_counts.get(word, 0) + 1

    common = sum(
        min(count, expected_counts.get(word, 0))
        for word, count in generated_counts.items()
    )

    precision = common / len(generated_tokens)
    recall = common / len(expected_tokens)

    if precision + recall == 0:
        return 0.0

    return 2 * precision * recall / (precision + recall)


# -----------------------------------------
# 3. Evaluate generated answers
# -----------------------------------------

scores = []

for case in evaluation_dataset:

    query = case["question"]
    expected_answer = case["expected_answer"]

    print("\n" + "=" * 60)
    print("QUESTION:", query)

    # Generate expanded queries
    expanded_queries = expand_query(query)
    all_queries = [query] + expanded_queries

    # Retrieve and deduplicate chunks
    combined_chunks = {}

    for search_query in all_queries:

        results = retrieve_chunks(
            query=search_query,
            index=index,
            chunks=chunks,
            page_chunks=page_chunks,
            metadata_filter={
                "source": pdf_path,
                "document_type": "pdf"
            }
        )

        for chunk in results:
            combined_chunks.setdefault(chunk["chunk_id"], chunk)

    retrieved_chunks = list(combined_chunks.values())

    if not retrieved_chunks:
        print("No relevant context retrieved.")
        scores.append(0.0)
        continue

    # Rerank retrieved chunks
    retrieved_chunks = rerank_chunks(
        query,
        retrieved_chunks,
        top_n=3
    )

    context = "\n\n".join(
        f"Page {chunk['page']}:\n{chunk['text']}"
        for chunk in retrieved_chunks
    )

    # Generate answer
    final_prompt = RAG_PROMPT.format(
        context=context,
        question=query,
        conversation="",
        memory_context=""
    )

    response = client.models.generate_content(
        model=CHAT_MODEL,
        contents=final_prompt
    )

    generated_answer = response.text or ""

    # Calculate token-level F1
    score = calculate_f1(
        generated_answer,
        expected_answer
    )

    scores.append(score)

    print("\nExpected Answer:")
    print(expected_answer)

    print("\nGenerated Answer:")
    print(generated_answer)

    print(f"\nToken F1 Score: {score:.4f}")


# -----------------------------------------
# 4. Final evaluation
# -----------------------------------------

average_score = (
    sum(scores) / len(scores)
    if scores else 0.0
)

print("\n" + "=" * 60)
print("FINAL GENERATION EVALUATION")
print("=" * 60)

print(f"Evaluated Questions: {len(scores)}")
print(f"Average Token F1: {average_score:.4f}")

print("\nEvaluation Complete!")
