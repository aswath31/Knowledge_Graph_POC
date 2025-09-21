# build_kg.py
import json
import networkx as nx
from pathlib import Path

# Input: meta.jsonl (same file you used for FAISS indexing)
META_PATH = "meta.jsonl"
OUTPUT_GRAPH = "kg.graphml"

def extract_concepts(paper):
    """
    Simple concept extractor:
    - Splits title into keywords (filtering stopwords).
    - You can replace this with more advanced NLP if needed.
    """
    title = paper.get("title", "")
    keywords = [w.strip(".,:;()").lower() for w in title.split() if len(w) > 3]
    stopwords = {"with", "this", "from", "that", "into", "using", "about"}
    return [k for k in keywords if k not in stopwords]

def build_graph(meta_file=META_PATH, output_file=OUTPUT_GRAPH):
    G = nx.Graph()

    # Load paper metadata
    papers = []
    with open(meta_file) as f:
        for line in f:
            papers.append(json.loads(line))

    for paper in papers:
        pid = paper["id"]
        title = paper.get("title", "Untitled")
        G.add_node(pid, type="paper", title=title, url=paper.get("url", ""))

        # Extract concepts and add relationships
        for concept in extract_concepts(paper):
            cid = f"concept:{concept}"
            if cid not in G:
                G.add_node(cid, type="concept", name=concept)
            G.add_edge(pid, cid, relation="MENTIONS")

    # Save graph
    nx.write_graphml(G, output_file)
    print(f"Knowledge graph saved as {output_file} with {len(G.nodes)} nodes and {len(G.edges)} edges.")

if __name__ == "__main__":
    build_graph()
