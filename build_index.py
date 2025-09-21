# build_index.py
import faiss, json, numpy as np
from embeddings import get_embeddings  # your function calling NIM API
INDEX_PATH = "faiss.index"

# Load processed papers
with open("papers_with_concepts.jsonl") as f:
    docs = [json.loads(l) for l in f]

texts = [d["abstract"] for d in docs]
ids = [d["id"] for d in docs]

# Get embeddings from NIM API
vectors = [get_embeddings(t) for t in texts]
vectors = np.array(vectors).astype("float32")

# Create FAISS index
d = vectors.shape[1]
index = faiss.IndexFlatL2(d)
index.add(vectors)

# Save the index and mapping
faiss.write_index(index, INDEX_PATH)
with open("id_map.json", "w") as f:
    json.dump(ids, f)

print(f"Built FAISS index with {len(ids)} papers → {INDEX_PATH}")
