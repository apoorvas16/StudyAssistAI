import streamlit as st
from rag_pipeline import load_notes, generate_answer, load_saved_index
import os
import time

st.set_page_config(page_title="StudyAssistAI", page_icon="📚")

# -------------------------------
# Sidebar
# -------------------------------
with st.sidebar:
    st.header("📂 Upload PDFs")

    uploaded_files = st.file_uploader(
        "Upload study material",
        type=["pdf"],
        accept_multiple_files=True
    )

    if uploaded_files:

        if not os.path.exists("temp"):
            os.makedirs("temp")

        file_paths = []

        for file in uploaded_files:
            path = os.path.join("temp", file.name)

            with open(path, "wb") as f:
                f.write(file.getbuffer())

            file_paths.append(path)

        with st.spinner("Indexing PDFs..."):
            load_notes(file_paths)

        st.success("✅ Indexed!")

# -------------------------------
# Load existing index
# -------------------------------
if "indexed" not in st.session_state:
    if load_saved_index():
        st.session_state.indexed = True

# -------------------------------
# Main UI
# -------------------------------
st.title("📚 StudyAssistAI")
st.caption("Your AI-powered study assistant")

if prompt := st.chat_input("Ask your doubt..."):

    if "indexed" not in st.session_state:
        st.warning("Upload PDFs first")
        st.stop()

    # User
    with st.chat_message("user"):
        st.write(prompt)

    # Assistant (typing effect)
    with st.chat_message("assistant"):

        placeholder = st.empty()
        placeholder.markdown("⏳ *Thinking...*")

        answer, confidence, meta = generate_answer(prompt)

        # typing effect
        displayed_text = ""
        for char in answer:
            displayed_text += char
            placeholder.markdown(displayed_text)
            time.sleep(0.01)

        st.markdown(f"**Confidence: {confidence:.2f}%**")
        st.caption(f"📄 Source: {meta['source']} (Page {meta['page']})")