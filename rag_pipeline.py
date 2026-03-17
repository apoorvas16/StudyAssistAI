import os
import faiss
import numpy as np
import torch
import streamlit as st
import re
import requests
import pickle

from sentence_transformers import SentenceTransformer
from pypdf import PdfReader

torch.set_num_threads(1)

# -------------------------------
# Load embedding model
# -------------------------------
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

embed_model = load_embedding_model()

# -------------------------------
# Storage
# -------------------------------
text_chunks = []
metadata = []
index = None

INDEX_FILE = "faiss.index"
META_FILE = "meta.pkl"

# -------------------------------
# Load PDFs + Save index
# -------------------------------
def load_notes(file_paths):
    global text_chunks, metadata, index

    text_chunks = []
    metadata = []

    for file_path in file_paths:
        reader = PdfReader(file_path)
        filename = os.path.basename(file_path)

        for page_num, page in enumerate(reader.pages):
            page_text = page.extract_text()

            if page_text:
                page_text = re.sub(r"\s+", " ", page_text)

                chunk_size = 400
                for i in range(0, len(page_text), chunk_size):
                    chunk = page_text[i:i + chunk_size]

                    text_chunks.append(chunk)
                    metadata.append({
                        "source": filename,
                        "page": page_num + 1
                    })

    embeddings = embed_model.encode(text_chunks)

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings))

    # SAVE
    faiss.write_index(index, INDEX_FILE)
    with open(META_FILE, "wb") as f:
        pickle.dump((text_chunks, metadata), f)

# -------------------------------
# Load existing index
# -------------------------------
def load_saved_index():
    global index, text_chunks, metadata

    if os.path.exists(INDEX_FILE) and os.path.exists(META_FILE):
        index = faiss.read_index(INDEX_FILE)

        with open(META_FILE, "rb") as f:
            text_chunks, metadata = pickle.load(f)

        return True

    return False

# -------------------------------
# Retrieval
# -------------------------------
def retrieve(query, k=1):
    global index

    query_vector = embed_model.encode([query])
    distances, indices = index.search(np.array(query_vector), k)

    idx = indices[0][0]

    chunk = text_chunks[idx]
    meta = metadata[idx]

    distance = distances[0][0]
    confidence = 1 / (1 + distance)

    return chunk, meta, round(confidence * 100, 2)

# -------------------------------
# LLM (phi3)
# -------------------------------
def generate_llm_answer(prompt):

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "phi3",
            "prompt": prompt,
            "stream": False
        }
    )

    return response.json()["response"]

# -------------------------------
# RAG
# -------------------------------
def generate_answer(query):

    context, meta, confidence = retrieve(query)

    prompt = f"""
You are a helpful AI tutor.

Explain simply in 2 sentences.

Context:
{context}

Question:
{query}

Answer:
"""

    response = generate_llm_answer(prompt)

    return response.strip(), confidence, meta