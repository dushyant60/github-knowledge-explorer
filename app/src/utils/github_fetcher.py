import os
import re
import io
import zipfile
import time
import hashlib
import pathlib
import requests
from typing import List, Tuple, Dict, Optional
from ..config import GITHUB_TOKEN, ALLOWED_EXTS

GITHUB_API = "https://api.github.com"

def parse_repo_url(url: str) -> Tuple[str, str]:
    # Accept forms like: https://github.com/owner/repo(.git)?
    m = re.search(r"github\.com[:/](?P<owner>[\w.-]+)/(?P<repo>[\w.-]+)(?:\.git)?/?", url)
    if not m:
        raise ValueError("Please provide a valid GitHub repo URL (e.g., https://github.com/owner/repo).")
    return m.group("owner"), m.group("repo")

def _headers() -> Dict[str, str]:
    h = {"Accept": "application/vnd.github+json"}
    if GITHUB_TOKEN:
        h["Authorization"] = f"Bearer {GITHUB_TOKEN}"
    return h

def get_default_branch(owner: str, repo: str) -> str:
    resp = requests.get(f"{GITHUB_API}/repos/{owner}/{repo}", headers=_headers(), timeout=30)
    resp.raise_for_status()
    data = resp.json()
    return data.get("default_branch", "main")

def download_repo_zip(owner: str, repo: str, branch: Optional[str] = None) -> bytes:
    if branch is None:
        branch = get_default_branch(owner, repo)
    # Use codeload to fetch a zip archive of the branch
    url = f"https://codeload.github.com/{owner}/{repo}/zip/refs/heads/{branch}"
    resp = requests.get(url, headers=_headers(), timeout=60)
    resp.raise_for_status()
    return resp.content

def extract_text_files(zip_bytes: bytes, cache_dir: str) -> List[Tuple[str, str]]:
    # Returns list of (relative_path, text_content)
    out: List[Tuple[str, str]] = []
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as z:
        # top-level folder inside zip is like repo-branch/
        top_prefix = None
        for name in z.namelist():
            if name.endswith("/") and top_prefix is None:
                top_prefix = name
                break
        for name in z.namelist():
            if name.endswith("/"):
                continue
            rel = name[len(top_prefix):] if top_prefix and name.startswith(top_prefix) else name
            ext = pathlib.Path(rel).suffix.lower()
            if ext in ALLOWED_EXTS:
                with z.open(name) as f:
                    try:
                        content = f.read().decode("utf-8", errors="ignore")
                    except Exception:
                        content = ""
                out.append((rel, content))
    # Optionally, cache extracted files on disk for transparency/debug
    repo_folder = os.path.join(cache_dir, time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(repo_folder, exist_ok=True)
    for rel, txt in out:
        out_path = os.path.join(repo_folder, rel)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        try:
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(txt)
        except Exception:
            pass
    return out
