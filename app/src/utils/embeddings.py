from typing import List
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from ..config import GOOGLE_API_KEY, GEMINI_EMBED_MODEL

def get_embedder():
    if not GOOGLE_API_KEY:
        raise RuntimeError("GOOGLE_API_KEY is missing. Add it to your .env file.")
    return GoogleGenerativeAIEmbeddings(
        model=GEMINI_EMBED_MODEL,
        google_api_key=GOOGLE_API_KEY,
    )

def embed_texts(texts: List[str]) -> List[List[float]]:
    embedder = get_embedder()
    return embedder.embed_documents(texts)
