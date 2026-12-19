
from pdf_loader import load_pdf_pages
from chunker import semantic_chunk_pages
from embedder import create_embeddings
from vector_store import create_vector_store
from query_expansion import expand_query
from retriever import retrieve_chunks
from reranker import rerank_chunks

from evaluation_dataset import evaluation_dataset


# 1. Load evaluation document

pdf_path = "uploaded.pdf"

pages = load_pdf_pages(pdf_path)
page_chunks = semantic_chunk_pages(pages)

print("\n========== FULL CHUNK MAPPING ==========")

for idx, chunk in enumerate(page_chunks):
    print(f"\nChunk ID: {idx}")
    print(chunk["text"])
    print("-" * 60)

for chunk in page_chunks:
    chunk["source"] = pdf_path
    chunk["document_type"] = "pdf"

chunks = [chunk["text"] for chunk in page_chunks]


# 2. Build FAISS index

embeddings = create_embeddings(chunks)
index = create_vector_store(embeddings)


# 3. Evaluate retrieval


reciprocal_ranks = []

print("\n========== RAG RETRIEVAL EVALUATION ==========")

for case in evaluation_dataset:

    query = case["question"]
    relevant_ids = set(case["relevant_chunk_ids"])

    print(f"\nQuestion: {query}")

    # Query expansion
    expanded_queries = expand_query(query)
    all_queries = [query] + expanded_queries

    # Retrieve and combine chunks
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
            combined_chunks.setdefault(
                chunk["chunk_id"], chunk
            )

    retrieved_chunks = list(combined_chunks.values())

    # Reranking
    retrieved_chunks = rerank_chunks(
        query,
        retrieved_chunks,
        top_n=3
    )

    retrieved_ids = [
        chunk["chunk_id"] for chunk in retrieved_chunks
    ]

    # Reciprocal Rank
    reciprocal_rank = 0

    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant_ids:
            reciprocal_rank = 1 / rank
            break

    reciprocal_ranks.append(reciprocal_rank)

    print("Relevant IDs:", relevant_ids)
    print("Retrieved IDs:", retrieved_ids)
    print(f"Reciprocal Rank: {reciprocal_rank:.3f}")


# 4. Calculate MRR

mrr = sum(reciprocal_ranks) / len(reciprocal_ranks)

print("\n========== FINAL RESULTS ==========")
print(f"Mean Reciprocal Rank: {mrr:.3f}")

