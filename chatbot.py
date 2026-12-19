
from httpx2 import query

from memory import save_memory, load_memory
from long_term_memory import extract_memory, save_long_term_memory, load_long_term_memory

from config import client
from prompts import RAG_PROMPT

from pdf_loader import load_pdf, load_pdf_pages
from chunker import chunk_text, chunk_pages, semantic_chunk_pages
from embedder import create_embeddings
from vector_store import create_vector_store
from retriever import retrieve_chunks
from models import CHAT_MODEL

from query_rewritter import rewrite_query

from agent import decide_action

from reranker import rerank_chunks

from query_expansion import expand_query




class RAGChatbot:

    def __init__(self, pdf_path=None):

        self.history = load_memory()

        if pdf_path is not None:

            self.pdf_path = pdf_path

            print("\nLoading PDF...")

            self.pages = load_pdf_pages(pdf_path)

            self.text = "\n".join(
                page["text"]
                for page in self.pages
                if page["text"]
            )

            print("✓ PDF Loaded")

            print("\nCreating Chunks...")

            self.page_chunks = semantic_chunk_pages(self.pages)

            for chunk in self.page_chunks:
                chunk["source"] = pdf_path
                chunk["document_type"] = "pdf"

            self.chunks = [chunk["text"] for chunk in self.page_chunks]

            print(f"✓ {len(self.chunks)} Chunks Created")


            print("\n--- CHUNK ID MAPPING ---")

            for idx, chunk in enumerate(self.page_chunks):
                print(f"Chunk ID: {idx}")
                print(f"Page: {chunk['page']}")
                print(f"Text: {chunk['text'][:200]}")
                print("-" * 50)

            print("\nGenerating Embeddings...")

            self.embeddings = create_embeddings(self.chunks)

            print("✓ Embeddings Generated")

            print("\nBuilding Vector Store...")

            self.index = create_vector_store(self.embeddings)

            print("✓ Vector Store Ready")

    def chat(self, query):

        action = decide_action(query)

        print(f"Agent decision: {action}")

        self.history.append({
            "role": "user",
            "content": query
        })

        recent_history = self.history[-6:]

        long_term_memory = load_long_term_memory()

        memory_context = ""

        for key, value in long_term_memory.items():
            memory_context += f"{key}: {value}\n"

        if action == "GENERAL_QUERY":

            conversation = ""

            conversation += f"User information:\n{memory_context}\n"


            for message in recent_history:
                conversation += f"{message['role']}: {message['content']}\n"

            response = client.models.generate_content(
                model=CHAT_MODEL,
                contents=conversation
            )

            answer = response.text

           
            self.history.append({
                "role": "assistant",
                "content": answer
            })

            save_memory(self.history)

            memory = extract_memory(query)

            if memory:
                save_long_term_memory(memory)

            return answer
        

        if not hasattr(self, "index") or not hasattr(self, "chunks"):
            return "Please upload a PDF to ask questions about a document."
        


        rewritten_query = rewrite_query(
            query,
            self.history
        )

        print(f"\nOriginal query: {query}")
        print(f"Rewritten query: {rewritten_query}")


        # Generate alternative queries
        expanded_queries = expand_query(rewritten_query)

        print("\nExpanded Queries:")
        for expanded_query in expanded_queries:
            print(expanded_query)


        # Retrieve chunks using original and expanded queries
        all_queries = [rewritten_query] + expanded_queries

        combined_chunks = {}

        for search_query in all_queries:

            results = retrieve_chunks(
                query=search_query,
                index=self.index,
                chunks=self.chunks,
                page_chunks=self.page_chunks,
                metadata_filter={
                    "source": self.pdf_path,
                    "document_type": "pdf"
                }
            )

            for chunk in results:
                chunk_id = chunk["chunk_id"]

                combined_chunks.setdefault(chunk_id, chunk)


        # Remove duplicate chunks
        retrieved_chunks = list(combined_chunks.values())

        print(f"\nTotal unique chunks retrieved: {len(retrieved_chunks)}")

        if not retrieved_chunks:
            return "I couldn't find this information in the uploaded PDF."


        print("\n--- BEFORE RERANKING ---")

        for rank, chunk in enumerate(retrieved_chunks, start=1):
            print(f"Rank {rank}: {chunk['text'][:150]}")

        retrieved_chunks = rerank_chunks(
            rewritten_query,
            retrieved_chunks,
            top_n=3
        )

        print("\n--- AFTER RERANKING ---")

        for rank, chunk in enumerate(retrieved_chunks, start=1):
            print(f"Rank {rank}: {chunk['text'][:150]}")
            print(f"Rerank Score: {chunk['rerank_score']:.4f}")



        context = "\n\n".join(
                    f"Page {chunk['page']}:\n{chunk['text']}"
                    for chunk in retrieved_chunks
        )

        conversation = ""


        for message in recent_history:
            conversation += f"{message['role']}: {message['content']}\n"


        final_prompt = RAG_PROMPT.format(
            context=context,
            question=rewritten_query,
            conversation=conversation,
            memory_context=memory_context

        )

        response = client.models.generate_content(
            model=CHAT_MODEL,
            contents=final_prompt
        )

        answer = response.text


        self.history.append({
            "role": "assistant",
            "content": answer
        })

        save_memory(self.history)

        return answer