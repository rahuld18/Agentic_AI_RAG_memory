# 💾 RAG with Long-Term Memory

An implementation of Retrieval-Augmented Generation that focuses on maintaining a persistent memory of past interactions and documents.

## 📦 Components
- **FAISS Vector Store**: For high-speed document retrieval.
- **Recursive Ingestion**: Automatically chunks and indexes markdown files.

## 🛠️ Setup
1. `pip install -r requirements.txt`
2. Run `python ingest.py` to index your documents.
3. Run `python chat_agent.py` to start.
