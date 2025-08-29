import os
import time
import pathlib
import hashlib
import streamlit as st

from src.config import VECTOR_DB_PATH, TOP_K
from src.utils.github_fetcher import parse_repo_url, download_repo_zip, extract_text_files
from src.utils.text_splitter import make_chunks
from src.utils.embeddings import embed_texts, get_embedder
from src.utils.vectorstore import init_db, add_chunks
from rag.pipeline import answer_question


# ===============================
# Page Config
# ===============================
st.set_page_config(
    page_title="📚 GitHub Knowledge Explorer",
    page_icon="🤖",
    layout="wide"
)

st.title("📚 GitHub Knowledge Explorer (RAG-based)")
st.caption("Crawl a GitHub repo → embed with Gemini → store in SQLite → ask questions interactively")

# Ensure DB exists
init_db()

# ===============================
# Sidebar
# ===============================
with st.sidebar:
    st.header("⚙️ Settings")
    st.write(f"📂 SQLite DB: `{VECTOR_DB_PATH}`")
    st.info("🔑 Make sure you set `GOOGLE_API_KEY` in your `.env` before running.")
    # top_k = st.slider("Number of context chunks (Top-K)", min_value=1, max_value=20, value=TOP_K, step=1)
    if st.button("🧹 Clear Chat History"):
        st.session_state['chat_history'] = []
        st.success("Chat history cleared.")


# ===============================
# Tabs
# ===============================
tab_ingest, tab_qa = st.tabs(["🧩 Ingest Repo", "❓ Q&A"])

# -------------------------------
# Repo Ingestion
# -------------------------------
with tab_ingest:
    st.subheader("📥 Add a GitHub Repository")
    repo_url = st.text_input("Repository URL", placeholder="https://github.com/owner/repo")
    do_ingest = st.button("🚀 Ingest Repository", type="primary")
    status = st.empty()

    if do_ingest and repo_url.strip():
        try:
            owner, repo = parse_repo_url(repo_url.strip())
            repo_id = f"{owner}/{repo}"

            # Progress feedback
            progress = st.progress(0, "Fetching repository...")

            zip_bytes = download_repo_zip(owner, repo, branch=None)
            progress.progress(25, "Extracting text files...")
            text_files = extract_text_files(zip_bytes, cache_dir=os.path.join('data', 'repo_cache'))

            total_files = len(text_files)
            if total_files == 0:
                st.warning("⚠️ No supported text files found in this repository.")
            else:
                progress.progress(50, f"Preparing {total_files} files...")
                all_chunks = []
                for rel, txt in text_files:
                    docs = make_chunks(txt, rel)
                    for d in docs:
                        all_chunks.append((rel, d.page_content))

                if not all_chunks:
                    st.warning("⚠️ No chunks produced. Try a different repository.")
                else:
                    progress.progress(75, "Embedding chunks with Gemini...")

                    vectors = embed_texts([c[1] for c in all_chunks])
                    payload = [(path, chunk_text, vec) for (path, chunk_text), vec in zip(all_chunks, vectors)]
                    add_chunks(repo_id, payload)

                    progress.progress(100, "Ingestion complete ✅")
                    st.success(f"✅ Ingested {len(payload)} chunks from {total_files} files for `{repo_id}`")

                    # Store repo id in session
                    st.session_state['last_repo_id'] = repo_id

                    # Show repo summary card
                    with st.container():
                        st.markdown("### 📊 Repository Summary")
                        st.info(f"**Repo ID:** {repo_id}\n\n"
                                f"**Total Files:** {total_files}\n"
                                f"**Chunks Embedded:** {len(payload)}")

        except Exception as e:
            st.error(f"❌ Error: {e}")

# -------------------------------
# Q&A Section
# -------------------------------
with tab_qa:
    st.subheader("💬 Ask Questions About Your Repository")

    default_repo = st.session_state.get('last_repo_id', '')
    repo_id = st.text_input("Repo (owner/repo)", value=default_repo, placeholder="owner/repo")
    question = st.text_area("Your question", placeholder="e.g., What does main.py do?")
    ask = st.button("Ask ➡️")

    # Initialize chat history if not present
    if 'chat_history' not in st.session_state:
        st.session_state['chat_history'] = []

    if ask and repo_id.strip() and question.strip():
        with st.spinner("🤔 Thinking..."):
            ans = answer_question(repo_id.strip(), question.strip())
        # Append Q&A to history
        st.session_state['chat_history'].append({
            "question": question.strip(),
            "answer": ans
        })

    # Display chat history in a chat-like format
    st.markdown("### 📝 Conversation")
    for i, chat in enumerate(st.session_state['chat_history']):
        with st.chat_message("user"):
            st.markdown(chat['question'])
        with st.chat_message("assistant"):
            st.markdown(chat['answer'])
