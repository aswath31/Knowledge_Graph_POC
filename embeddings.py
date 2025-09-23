import requests
from typing import List, Union
import numpy as np

# Local embeddings API
LOCAL_EMBED_URL = "http://localhost:8000/embed"

def get_embeddings(texts: Union[str, List[str]]) -> List[List[float]]:
    """
    Get embeddings from local SentenceTransformer API.
    Accepts a single string or list of strings.
    Returns a list of embeddings.
    """
    if isinstance(texts, str):
        texts = [texts]

    embeddings = []
    batch_size = 10  # process in batches to avoid large payloads
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        resp = requests.post(LOCAL_EMBED_URL, json={"texts": batch}, timeout=60)
        resp.raise_for_status()
        embeddings.extend(resp.json()["embeddings"])
    return embeddings

def generate_answer(query: str, context: str) -> str:
    """
    Placeholder for generating answers.
    Can replace with local LLM later.
    """
    return f"Query: {query}\nContext: {context}\nAnswer: (LLM integration pending)"
