# utils.py
import os
import json
import numpy as np
import faiss
from typing import List
from sentence_transformers import SentenceTransformer

# Embeddings provider configuration
# EMBEDDINGS_PROVIDER: "local" (default) or "openai"
EMBEDDINGS_PROVIDER = os.environ.get("EMBEDDINGS_PROVIDER", "local").lower()
MODEL_NAME = os.environ.get("LOCAL_EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# OpenAI (optional) settings (used when EMBEDDINGS_PROVIDER=="openai")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
OPENAI_EMBEDDING_MODEL = os.environ.get("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")

_model = None

def _get_local_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model

def embed_texts_local(texts: List[str]) -> np.ndarray:
    model = _get_local_model()
    emb = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    # normalize for cosine similarity with faiss.IndexFlatIP
    faiss.normalize_L2(emb)
    return emb

def embed_texts_openai(texts: List[str]) -> np.ndarray:
    # Minimal OpenAI embeddings wrapper (v1 embeddings). Requires OPENAI_API_KEY set.
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY must be set to use openai embeddings provider.")
    import requests
    headers = {"Authorization": f"Bearer {OPENAI_API_KEY}", "Content-Type": "application/json"}
    url = f"{OPENAI_BASE_URL}/embeddings"
    # OpenAI accepts batches; we send all texts in one call (beware token limits)
    payload = {"model": OPENAI_EMBEDDING_MODEL, "input": texts}
    resp = requests.post(url, headers=headers, json=payload, timeout=60)
    resp.raise_for_status()
    data = resp.json()
    embs = [item["embedding"] for item in data["data"]]
    arr = np.array(embs, dtype=np.float32)
    faiss.normalize_L2(arr)
    return arr

def embed_texts(texts: List[str]) -> np.ndarray:
    """
    Returns embeddings as numpy array (float32), L2-normalized.
    Provider is selected via EMBEDDINGS_PROVIDER env var.
    """
    if isinstance(texts, str):
        texts = [texts]
    if EMBEDDINGS_PROVIDER == "openai":
        return embed_texts_openai(texts)
    else:
        return embed_texts_local(texts)

def load_meta(meta_path="meta.jsonl"):
    metas = []
    if not os.path.exists(meta_path):
        return metas
    with open(meta_path, "r", encoding="utf-8") as f:
        for line in f:
            metas.append(json.loads(line))
    return metas

def append_meta(records, meta_path="meta.jsonl"):
    """records: list of dicts to append to meta file"""
    with open(meta_path, "a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
