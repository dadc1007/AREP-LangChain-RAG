# Repository 2 - RAG with LangChain + Pinecone + Groq

This repository contains a Retrieval-Augmented Generation (RAG) implementation based on LangChain tutorials, using:

- **Groq** for LLM.
- **Local HuggingFace embeddings** for vectorization.
- **Pinecone** as vector database.

## 1) Project architecture

### Components

- `src/ingest.py`: Loads local documents, chunks them, creates embeddings, and stores vectors in Pinecone.
- `src/query.py`: Retrieves relevant chunks and generates an answer using a RAG chain.
- `data/sample_knowledge.txt`: Sample knowledge base file for indexing.

### RAG flow

1. Load source documents (`.txt` files).
2. Split documents into chunks.
3. Generate embeddings using HuggingFace (`sentence-transformers/all-MiniLM-L6-v2`).
4. Store vectors in Pinecone index.
5. For each question, retrieve top-k chunks.
6. Send context + question to Groq chat model (`llama-3.1-8b-instant`).
7. Return grounded answer.

## 2) Setup and execution

### Prerequisites

- Python 3.10+
- Groq API key
- Pinecone API key

### Installation

```bash
python -m venv .venv

.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### Configuration

```bash
copy .env.example .env
```

Edit `.env`:

```env
GROQ_API_KEY=your_groq_api_key_here
PINECONE_API_KEY=your_pinecone_api_key_here
PINECONE_INDEX_NAME=langchain-rag-lab
PINECONE_CLOUD=aws
PINECONE_REGION=us-east-1
```

### Ingest documents

```bash
python src/ingest.py
```

### Ask questions (RAG query)

```bash
python src/query.py
```

## 3) Example interaction

```text
Write your question: What are the benefits of RAG?

=== RAG Answer ===
RAG improves factual grounding, traceability, and can reduce hallucinations...
```

## 4) Evidence (screenshots)

[Evidencia](README.md) ![Evidencia](assets/image.png)

## 5) Tutorial references

- LangChain RAG tutorial: https://python.langchain.com/docs/tutorials/rag/
- Pinecone integration docs: https://python.langchain.com/docs/integrations/vectorstores/pinecone
- Groq integration docs: https://python.langchain.com/docs/integrations/chat/groq/
