# 🤖 RAG AI Assistant

A Generative AI-powered assistant built with **Python, Google Gemini API, Streamlit, and FAISS**, supporting both general conversations and context-aware question answering over uploaded PDF documents.

The project implements an advanced **Retrieval-Augmented Generation (RAG)** pipeline with semantic and hybrid retrieval, query rewriting, reranking, agent-based routing, conversational memory, and page-level source citations. It also incorporates retrieval evaluation, hallucination mitigation, and persistent vector storage to improve retrieval quality, reliability, and efficiency.

---

## 🚀 Live Demo

**[RAG AI Assistant – Try the Live Application](https://rag-ai-assistant-j2fugsswqypaphtcy3fevy.streamlit.app/)**

Upload a PDF, ask document-related questions, explore conversational follow-ups, or use the assistant for general queries.

> **Note:** The application uses the Gemini API free tier. Temporary quota or rate-limit errors may occur during periods of heavy usage.

---

## ✨ Key Features

- 💬 **General AI Conversations:** Handles general questions without requiring an uploaded document.
- 📄 **PDF Processing:** Extracts and processes text from uploaded PDF documents.
- 🧩 **Advanced Chunking:** Implements recursive and semantic chunking strategies with page metadata preservation.
- 🔍 **Semantic Retrieval:** Uses Gemini embeddings and FAISS for vector-based similarity search.
- 🔎 **Hybrid Search:** Combines dense vector retrieval and BM25 keyword retrieval using Reciprocal Rank Fusion (RRF).
- 🎯 **Retrieval Reranking:** Reorders retrieved chunks to prioritize more relevant context.
- 🔄 **Query Rewriting & Expansion:** Improves conversational follow-up queries and expands search coverage.
- 🤖 **Agent-Based Routing:** Intelligently routes queries between general conversations and document-based question answering.
- 📊 **Retrieval Evaluation:** Includes retrieval diagnostics and evaluation using Precision@K, Recall@K, and Mean Reciprocal Rank (MRR).
- 🛡️ **Grounded Responses:** Uses retrieved document context and prompt-level safeguards to reduce unsupported answers.
- 🧠 **Conversational Memory:** Supports short-term conversation history and long-term memory.
- 📚 **Source Citations:** Preserves document page information to provide page-level references in answers.
- 💾 **Persistent Vector Storage:** Saves FAISS indexes and document metadata for reuse across application sessions.
- ⚡ **Document Caching:** Uses SHA-256 document fingerprinting to identify previously processed PDFs and reuse their stored indexes and chunks instead of regenerating embeddings.
- 🎨 **Interactive UI:** Provides a dark-themed Streamlit interface with document information, processing status, and chat controls.

---

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| LLM & Embeddings | Google Gemini API |
| Application Interface | Streamlit |
| Vector Database / Search | FAISS |
| Keyword Retrieval | BM25 |
| Numerical Processing | NumPy |
| PDF Processing | PyPDF |
| Configuration | python-dotenv |
| Version Control | Git, GitHub |

---

## 🏗️ RAG Architecture

The application follows an enhanced RAG workflow:

```text
                 PDF Upload
                     ↓
              PDF Text Extraction
                     ↓
             Advanced Chunking
          (Recursive / Semantic)
                     ↓
              Gemini Embeddings
                     ↓
              FAISS Vector Store
                     ↓
              Persistent Storage
                     ↓
User Query → Agent-Based Routing
                     ↓
              Query Rewriting
              & Query Expansion
                     ↓
              Retrieval Pipeline
               ↙           ↘
        Dense Search      BM25 Search
          (FAISS)          (Keyword)
               ↘           ↙
            Hybrid Fusion
                (RRF)
                  ↓
               Reranking
                  ↓
          Relevant Document Context
                  ↓
             Gemini LLM
                  ↓
       Grounded Answer + Citations
```

General queries follow a separate conversational path and do not require document retrieval.

---

## 🔬 Advanced RAG Implementations

Beyond a basic RAG pipeline, the project explores several techniques for improving retrieval quality and system reliability.

**1. Advanced Chunking**
- Recursive chunking with hierarchical separators and overlapping text.
- Semantic chunking using sentence embeddings and cosine similarity.
- Page-aware chunk generation to preserve document references.

**2. Retrieval Optimization**
- Configurable Top-K retrieval and distance thresholds.
- FAISS retrieval diagnostics using squared L2 distances.
- Dense vector search combined with BM25 keyword retrieval.
- Reciprocal Rank Fusion (RRF) for combining retrieval rankings.
- Reranking to improve the relevance of retrieved context.

**3. Query Processing**
- Query rewriting to resolve conversational follow-up questions.
- Query expansion to improve retrieval coverage.
- Agent-based routing to distinguish general and document-related queries.

**4. Evaluation and Reliability**
- Retrieval evaluation using Precision@K, Recall@K, and MRR.
- Comparison of dense, BM25, and hybrid retrieval approaches.
- Prompt-level grounding and hallucination mitigation.

**5. Persistence and Efficiency**
- SHA-256 document fingerprinting for document identification.
- Persistent FAISS index and metadata storage.
- Cached chunk reuse when the same PDF is uploaded again.
- Avoids unnecessary embedding generation for previously processed documents.

---

## 📂 Project Structure

```text
RAG-AI-Assistant/
│
├── app.py                  # Streamlit application interface
├── chatbot.py              # Main chatbot orchestration
├── agent.py                # Query classification and routing
├── config.py               # Gemini API configuration
├── models.py               # Model configuration
├── prompts.py               # LLM prompt templates
│
├── pdf_loader.py            # PDF text extraction
├── chunker.py               # Recursive and semantic chunking
├── embedder.py              # Embedding generation
├── vector_store.py          # FAISS index and persistence
├── retriever.py              # Dense vector retrieval
├── bm25_retriever.py         # BM25 keyword retrieval
├── hybrid_retriever.py       # Hybrid retrieval and RRF
├── reranker.py               # Retrieved chunk reranking
├── query_rewritter.py        # Conversational query rewriting
├── query_expansion.py        # Query expansion
│
├── memory.py                 # Short-term conversation memory
├── long_term_memory.py       # Long-term memory handling
├── utils.py                  # Utility functions
│
├── requirements.txt
├── .gitignore
└── README.md
```

*The structure above highlights the main application and retrieval modules; additional evaluation and testing scripts are also included in the repository.*

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Ayush20404/RAG-AI-Assistant.git
cd RAG-AI-Assistant
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the Gemini API key

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Never commit your `.env` file or API key to GitHub.

### 5. Run the application

```bash
streamlit run app.py
```

The application will be available in your browser.

---

## 🔐 Security & Data Storage

- API credentials are maintained through environment variables.
- `.env`, uploaded documents, and local memory files are excluded from version control.
- FAISS indexes and document metadata are stored locally for persistence and reuse.
- Conversation and long-term memory currently use local JSON-based storage.

---

## ⚠️ Limitations

- The application depends on Gemini API availability and applicable rate limits.
- Response latency can vary depending on query processing, retrieval, and LLM generation.
- Local JSON-based memory and file-based vector storage are suitable for the current implementation but are not designed for robust multi-user production deployment.
- Retrieval performance depends on document quality, chunking configuration, and retrieval parameters.

---

## 🔮 Future Scope

- Replace local JSON memory with a database-backed persistence layer.
- Introduce authentication and user-specific document and conversation management.
- Improve scalability through FastAPI and a production-oriented backend architecture.
- Add broader document-format support and further OCR/multimodal capabilities.
- Optimize retrieval latency, API usage, caching, and system monitoring.
- Explore more advanced agentic workflows and tool-calling capabilities.

---

## 🎯 Project Objective

Built as a hands-on exploration of **Generative AI, Retrieval-Augmented Generation, and advanced information retrieval**, this project focuses on understanding and implementing the components behind reliable LLM-powered applications.

The goal was not just to build a PDF chatbot, but to progressively improve retrieval quality, contextual understanding, evaluation, persistence, and response grounding through practical implementation and testing.