
import os
import json
import hashlib
import faiss
import numpy as np


def get_document_hash(pdf_path):
    """Generate a SHA-256 fingerprint for a PDF."""

    sha256 = hashlib.sha256()

    with open(pdf_path, "rb") as file:
        for block in iter(lambda: file.read(65536), b""):
            sha256.update(block)

    return sha256.hexdigest()


def create_vector_store(embeddings):
    """Create a FAISS vector index."""

    vectors = np.array(embeddings).astype("float32")

    if vectors.ndim != 2 or len(vectors) == 0:
        raise ValueError("Embeddings must be a non-empty 2D array.")

    dimension = vectors.shape[1]

    index = faiss.IndexFlatL2(dimension)
    index.add(vectors)

    return index


def save_vector_store(
    index,
    page_chunks,
    document_hash,
    storage_dir="storage"
):
    """Save FAISS index and document metadata."""

    os.makedirs(storage_dir, exist_ok=True)

    index_path = os.path.join(storage_dir, "index.faiss")
    metadata_path = os.path.join(storage_dir, "metadata.json")

    faiss.write_index(index, index_path)

    metadata = {
        "document_hash": document_hash,
        "chunks": page_chunks
    }

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=4)

    print("Vector store and metadata saved successfully.")


def load_vector_store(
    document_hash,
    storage_dir="storage"
):
    """Load a matching FAISS index and metadata."""

    index_path = os.path.join(storage_dir, "index.faiss")
    metadata_path = os.path.join(storage_dir, "metadata.json")

    if not os.path.exists(index_path) or not os.path.exists(metadata_path):
        return None, None

    with open(metadata_path, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    if metadata.get("document_hash") != document_hash:
        return None, None

    index = faiss.read_index(index_path)
    page_chunks = metadata.get("chunks")

    if not isinstance(page_chunks, list):
        return None, None

    if index.ntotal != len(page_chunks) or len(page_chunks) == 0:
        return None, None

    return index, page_chunks
