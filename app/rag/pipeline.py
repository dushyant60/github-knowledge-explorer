import os
import json
from typing import List
from langchain_google_genai import ChatGoogleGenerativeAI
from src.config import GOOGLE_API_KEY, GEMINI_CHAT_MODEL, TOP_K, MAX_INPUT_TOKENS
from src.utils.embeddings import get_embedder
from src.utils.vectorstore import query

# Path for storing evaluation logs
EVAL_LOG_PATH = os.path.join("app", "evaluation", "qa_log.jsonl")

# Max chars per snippet for logging (keeps evaluation light)
MAX_CHARS_PER_CHUNK = 500

# System prompt to guide model responses
SYS_PROMPT = """
You are an expert AI assistant that helps developers understand GitHub repositories.

Your task:
- Use ONLY the provided context snippets from the repository to answer questions.
- If the answer is not found in the context, respond with:
  "I could not find that information in the repository context."
- Always cite the file(s) where you found the information. Format: [filename].
- Provide clear explanations with examples whenever possible, not just short answers.
- If the question is about overall repo structure, summarize relevant files and their roles.
- Do NOT invent functions, classes, or files that are not present in the provided context.
"""

def build_context_snippets(repo_id: str, question: str) -> List[str]:
    """Retrieve top-k context snippets from vector store for a given question."""
    embedder = get_embedder()
    qv = embedder.embed_query(question)
    hits = query(repo_id, qv, top_k=TOP_K)
    return [
        f"[{h['path']}]\n{h['chunk'][:MAX_CHARS_PER_CHUNK]}..."
        for h in hits
    ]

def log_qa_pair(question: str, answer: str, contexts: List[str], ground_truth: str = ""):
    """Log Q/A pairs for evaluation"""
    record = {
        "question": question,
        "answer": answer,
        "contexts": contexts,
        "ground_truth": ground_truth,
    }
    with open(EVAL_LOG_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")

def answer_question(repo_id: str, question: str, ground_truth: str = "") -> str:
    """Generate an answer using Gemini model based on repo context."""
    if not GOOGLE_API_KEY:
        return "Missing GOOGLE_API_KEY. Please set it in .env and restart."

    ctx = build_context_snippets(repo_id, question)
    joined = "\n\n---\n\n".join(ctx)

    if len(joined) > MAX_INPUT_TOKENS:
        joined = joined[:MAX_INPUT_TOKENS]

    prompt = (
        f"{SYS_PROMPT}\n\n"
        f"User Question:\n{question}\n\n"
        f"Repository Context (top {TOP_K} relevant snippets):\n"
        f"{joined}\n\n"
        f"Final Answer (based ONLY on the repository context above):"
    )

    llm = ChatGoogleGenerativeAI(
        model=GEMINI_CHAT_MODEL,
        google_api_key=GOOGLE_API_KEY
    )

    resp = llm.invoke(prompt)
    answer = resp.content if hasattr(resp, "content") else str(resp)

    log_qa_pair(question, answer, ctx, ground_truth)
    return answer
