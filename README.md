# 📚 StudyAssistAI

A Retrieval-Augmented Generation (RAG) based AI system that answers academic doubts using uploaded PDFs.

## 🚀 Features

- 📄 Upload multiple PDFs
- 🔍 Semantic search using FAISS
- 🧠 Local LLM (Phi3 via Ollama)
- 💬 Chat-based interface
- ⚡ Fast and optimized for local machines
- 📊 Confidence score
- 📄 Source citation (PDF + page)

## 🛠 Tech Stack

- Python
- Streamlit
- FAISS
- SentenceTransformers
- Ollama (Phi3)

## ▶️ How to Run

```bash
ollama serve
ollama pull phi3
streamlit run app.py