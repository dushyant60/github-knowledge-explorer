import os
import json
import math
import hashlib
import sqlite3
from typing import List, Tuple, Dict, Any, Optional
from ..config import VECTOR_DB_PATH

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS chunks (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  repo_id TEXT NOT NULL,
  path TEXT NOT NULL,
  chunk TEXT NOT NULL,
  vector TEXT NOT NULL, -- JSON array of floats
  md5 TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_repo ON chunks(repo_id);
CREATE INDEX IF NOT EXISTS idx_chunks_md5 ON chunks(md5);
"""

def _connect():
    os.makedirs(os.path.dirname(VECTOR_DB_PATH), exist_ok=True)
    conn = sqlite3.connect(VECTOR_DB_PATH)
    return conn

def init_db():
    conn = _connect()
    try:
        conn.executescript(SCHEMA_SQL)
        conn.commit()
    finally:
        conn.close()

def _md5(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()

def add_chunks(repo_id: str, items: List[Tuple[str, str, List[float]]]):
    """items: list of (path, chunk_text, vector)"""
    conn = _connect()
    try:
        cur = conn.cursor()
        for path, chunk, vec in items:
            md5 = _md5(repo_id + "|" + path + "|" + chunk)
            cur.execute(
                "INSERT INTO chunks (repo_id, path, chunk, vector, md5) VALUES (?, ?, ?, ?, ?)",
                (repo_id, path, chunk, json.dumps(vec), md5),
            )
        conn.commit()
    finally:
        conn.close()

def _cosine(a: List[float], b: List[float]) -> float:
    num = sum(x*y for x, y in zip(a, b))
    da = math.sqrt(sum(x*x for x in a)) or 1e-9
    db = math.sqrt(sum(y*y for y in b)) or 1e-9
    return num / (da * db)

def query(repo_id: str, query_vec: List[float], top_k: int = 5) -> List[Dict[str, Any]]:
    conn = _connect()
    try:
        cur = conn.cursor()
        cur.execute("SELECT path, chunk, vector FROM chunks WHERE repo_id = ?", (repo_id,))
        rows = cur.fetchall()
        scored = []
        for path, chunk, vec_json in rows:
            vec = json.loads(vec_json)
            score = _cosine(vec, query_vec)
            scored.append((score, path, chunk))
        scored.sort(reverse=True, key=lambda x: x[0])
        out = []
        for score, path, chunk in scored[:top_k]:
            out.append({"path": path, "chunk": chunk, "score": float(score)})
        return out
    finally:
        conn.close()
