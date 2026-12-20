
import os
import tempfile
import numpy as np

from vector_store import (
    create_vector_store,
    save_vector_store,
    load_vector_store
)

print("\nTesting FAISS Persistence...")

# 1. Create sample embeddings (no API call)
embeddings = [
    [0.1, 0.2, 0.3],
    [0.4, 0.5, 0.6],
    [0.7, 0.8, 0.9]
]

# 2. Create sample chunk metadata
page_chunks = [
    {
        "text": "This is the first sample chunk.",
        "page": 1,
        "source": "sample.pdf",
        "document_type": "pdf"
    },
    {
        "text": "This is the second sample chunk.",
        "page": 1,
        "source": "sample.pdf",
        "document_type": "pdf"
    },
    {
        "text": "This is the third sample chunk.",
        "page": 2,
        "source": "sample.pdf",
        "document_type": "pdf"
    }
]

# 3. Create temporary storage
with tempfile.TemporaryDirectory() as temp_dir:

    # Create FAISS index
    index = create_vector_store(embeddings)

    # Save index and metadata
    save_vector_store(index, page_chunks, temp_dir)

    # 4. Load saved data
    loaded_index, loaded_chunks = load_vector_store(temp_dir)

    # 5. Verify results
    assert loaded_index is not None
    assert loaded_chunks is not None

    assert loaded_index.ntotal == 3
    assert len(loaded_chunks) == 3

    assert loaded_chunks == page_chunks

    # Verify vector search still works
    query = np.array([[0.1, 0.2, 0.3]], dtype="float32")
    distances, indices = loaded_index.search(query, 1)

    assert indices[0][0] == 0

    print("\nFAISS index loaded successfully.")
    print("Vectors:", loaded_index.ntotal)
    print("Chunks:", len(loaded_chunks))
    print("Search result:", indices[0][0])

print("\nAll persistence tests passed!")
