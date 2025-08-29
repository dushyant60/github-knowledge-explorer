import os
from dotenv import load_dotenv

load_dotenv()

# --- API Keys ---
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "")

# --- Embeddings & LLM ---
GEMINI_EMBED_MODEL = "models/embedding-001"
GEMINI_CHAT_MODEL = "gemini-1.5-flash" 

# --- Chunking ---
CHUNK_SIZE = 120000
CHUNK_OVERLAP = 200

# --- Vector DB ---
VECTOR_DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "vector_db.sqlite")

# --- Crawl ---
ALLOWED_EXTS = {
    ".md", ".txt", ".py", ".js", ".ts", ".json",
    ".java", ".go", ".rb", ".rs", ".cpp", ".c"
}

# --- Retrieval ---
TOP_K = 5
MAX_INPUT_TOKENS = 12000  # lightweight guardrail for context size
