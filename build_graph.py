# build_graph.py
import networkx as nx
import json
from collections import defaultdict
import os

def build_graph_from_papers(jsonl_path="papers_with_concepts.jsonl", graph_path="kg.graphml"):
    G = nx.Graph()
    papers = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            papers.append(json.loads(line))
    # add paper nodes
    for p in papers:
        pid = p["id"]
        G.add_node(pid, type="paper", title=p["title"], summary=p["summary"], published=p["published"])
        for c in p["concepts"]:
            # concept node
            if not G.has_node(c):
                G.add_node(c, type="concept")
            # edge paper->concept
            G.add_edge(pid, c, type="mentions")
        # add co-occurrence edges between concepts
        concepts = p["concepts"]
        for i in range(len(concepts)):
            for j in range(i+1, len(concepts)):
                a,b = concepts[i], concepts[j]
                if G.has_edge(a,b):
                    G[a][b]['weight'] += 1
                else:
                    G.add_edge(a,b, type="cooccurs", weight=1)
    nx.write_graphml(G, graph_path)
    print(f"Saved graph to {graph_path}")
    return G

if __name__ == "__main__":
    build_graph_from_papers()
