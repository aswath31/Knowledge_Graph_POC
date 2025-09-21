# rag_query.py
import os
import json
from typing import List
import faiss
import networkx as nx
from utils import embed_texts, load_meta
from openai import OpenAI
from pathlib import Path
import networkx as nx


# -------------------------
# NIM / LLM configuration
# -------------------------
NIM_API_KEY = os.environ.get(
    "NIM_API_KEY",
    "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"
)
NIM_BASE_URL = os.environ.get("NIM_BASE_URL", "https://integrate.api.nvidia.com/v1")
NIM_MODEL = os.environ.get("NIM_MODEL", "meta/llama-3.3-70b-instruct")  # example model

client = OpenAI(base_url=NIM_BASE_URL, api_key=NIM_API_KEY)

# -------------------------
# Paths
# -------------------------
FAISS_INDEX_PATH = os.environ.get("FAISS_INDEX_PATH", "faiss.index")
META_PATH = os.environ.get("META_PATH", "meta.jsonl")
GRAPH_PATH = os.environ.get("GRAPH_PATH", "kg.graphml")

# -------------------------
# FAISS search
# -------------------------
def search_faiss(query: str, index_path=FAISS_INDEX_PATH, meta_path=META_PATH, k=5):
    if not os.path.exists(index_path):
        raise FileNotFoundError(f"FAISS index not found at {index_path}. Build index first.")
    index = faiss.read_index(index_path)
    emb = embed_texts([query])
    D, I = index.search(emb, k)
    metas = load_meta(meta_path)
    results = []
    for idx in I[0]:
        if idx < len(metas):
            results.append(metas[idx])
    return results

# -------------------------
# Knowledge graph expansion
# -------------------------
def expand_with_graph(paper_meta_list: List[dict], graph_path=GRAPH_PATH, max_concepts=10):
    if not os.path.exists(graph_path):
        return [], []
    G = nx.read_graphml(graph_path)
    concepts = []
    papers = [m["id"] for m in paper_meta_list]
    for pid in papers:
        if pid not in G:
            continue
        for nbr in G.neighbors(pid):
            if G.nodes[nbr].get("type") == "concept":
                concepts.append(nbr)
    concepts = list(dict.fromkeys(concepts))[:max_concepts]
    related_papers = set()
    for c in concepts:
        if c not in G:
            continue
        for nbr in G.neighbors(c):
            if G.nodes[nbr].get("type") == "paper":
                related_papers.add(nbr)
    return concepts, list(related_papers)

# -------------------------
# Prompt crafting
# -------------------------
def craft_prompt(query, top_papers, concepts, related_papers, max_context_chars=3000):
    lines = []
    lines.append("You are an assistant specialized in surveying research papers.")
    lines.append(f"User query: {query}\n")
    lines.append("Top relevant papers (titles only):")
    for p in top_papers:
        lines.append(f"- {p['title']} (id: {p['id']})")
    if concepts:
        lines.append("\nKey concepts:")
        for c in concepts:
            lines.append(f"- {c}")
    lines.append("\nTask: Provide a concise answer to the user's query referencing the listed findings and suggest 2-3 follow-ups.")
    prompt = "\n".join(lines)
    if len(prompt) > max_context_chars:
        prompt = prompt[:max_context_chars]
    return prompt

# -------------------------
# NIM LLM caller
# -------------------------
def call_nim_llm(prompt: str, temperature=0.2, max_tokens=512):
    """
    Calls NVIDIA NIM API via OpenAI-compatible client.
    """
    try:
        completion = client.chat.completions.create(
            model=NIM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            top_p=0.7,
            max_tokens=max_tokens,
            stream=False
        )
        text = completion.choices[0].message.content.strip()
        return {"raw": completion, "text": text}
    except Exception as e:
        return {"raw": None, "text": f"Error calling NIM: {str(e)}"}

# -------------------------
# High-level query API
# -------------------------
def answer_query(query: str, k=5):
    top = search_faiss(query, k=k)
    concepts, related_papers = expand_with_graph(top)
    prompt = craft_prompt(query, top, concepts, related_papers)
    resp = call_nim_llm(prompt)
    return {
        "query": query,
        "prompt": prompt,
        "nim_response": resp.get("text"),
        "nim_raw": resp.get("raw"),
        "top_papers": top,
        "concepts": concepts,
        "related_papers": related_papers
    }



# --- Existing imports ---
# from faiss_utils import search_faiss
# from nim_api import query_nim

# -------------------------
# New helper to expand search results using Knowledge Graph
def expand_with_graph(paper_meta_list, graph_path="kg.graphml", max_concepts=10):
    if not Path(graph_path).exists():
        return [], []
    G = nx.read_graphml(graph_path)

    papers = [m["id"] for m in paper_meta_list]
    concepts = []
    for pid in papers:
        if pid not in G:
            continue
        for nbr in G.neighbors(pid):
            if G.nodes[nbr].get("type") == "concept":
                concepts.append(G.nodes[nbr].get("name", nbr))

    # Deduplicate and limit
    concepts = list(dict.fromkeys(concepts))[:max_concepts]

    related_papers = set()
    for c in concepts:
        node_id = f"concept:{c}"
        if node_id not in G:
            continue
        for nbr in G.neighbors(node_id):
            if G.nodes[nbr].get("type") == "paper" and nbr not in papers:
                related_papers.add(nbr)

    return concepts, list(related_papers)



# -------------------------
# CLI / test
# -------------------------
if __name__ == "__main__":
    q = "best approaches for low-resource NER in medical text"
    out = answer_query(q)
    print(out["nim_response"])
