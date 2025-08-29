# GitHub Knowledge Explorer (RAG-based)

A **Streamlit** app that lets you paste a GitHub repository URL, **crawls** its files (README, code, docs),
creates **embeddings** using **Google Gemini** (via `langchain-google-genai`), persists them in a **SQLite** vector DB,
and provides **RAG**-style Q&A (e.g., “What does `main.py` do?”).

## Architecture

- **Frontend**: Streamlit (`app/main.py`)
- **Repo Crawling**: `requests` (optionally `PyGithub`) → downloads repo archive and extracts text files
- **Chunking**: LangChain `RecursiveCharacterTextSplitter`
- **Embeddings**: `GoogleGenerativeAIEmbeddings` (model: `models/embedding-001`)
- **Vector DB (SQLite)**: Custom lightweight store (`app/src/utils/vectorstore.py`)
  - Stores: `id`, `repo_id`, `path`, `chunk`, `vector` (JSON), `md5`
  - Retrieves by cosine similarity (computed in Python) — fast enough for a PUC/small repos
- **RAG**: `app/rag/pipeline.py` builds a retriever over the SQLite store and asks Gemini chat model

## Quickstart

1. **Clone / unzip** this project locally.
2. Create `.env` from the example:
   ```bash
   cp .env.example .env
   ```
   Put your **Google Generative AI** API key in `GOOGLE_API_KEY`.
3. (Optional) Add a `GITHUB_TOKEN` to `.env` to improve GitHub API limits.
4. Install deps (use a fresh virtualenv recommended):
   ```bash
   pip install -r requirements.txt
   ```
5. Run the app:
   ```bash
   streamlit run app/main.py
   ```
6. In the UI, paste a GitHub repo URL (e.g., `https://github.com/streamlit/streamlit`) and click **Ingest**.
7. Ask questions in the **Q&A** tab.

## Notes

- The SQLite DB file is created at `app/data/vector_db.sqlite`. It’s pre-initialized with the correct schema.
- This is intentionally minimal and **component-based**:
  - `app/src/config.py` – tunables
  - `app/src/utils/*` – helper utilities (fetching, text split, embeddings, vectorstore)
  - `app/rag/pipeline.py` – retrieval + LLM answering
  - `app/main.py` – UI only
- No extra services required (no external vector DB). Good for PUC and demos.
- You can change the Gemini model in `config.py` if desired.

## Troubleshooting

- If GitHub rate limits you, add a `GITHUB_TOKEN` in `.env`.
- Some very large repos can take a while; start with smaller ones for PUC.
- Only text-like files are indexed (e.g., `.md`, `.py`, `.txt`, `.js`, `.ts`, `.json`, `.java`, `.go`, `.rb`, `.rs`, `.cpp`, `.c`).

## License

MIT (for demo purposes)
