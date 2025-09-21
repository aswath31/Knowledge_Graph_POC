# vector_index.py
import os
import json
import numpy as np
import faiss
from tqdm import tqdm
from utils import embed_texts, load_meta, append_meta
from sentence_transformers import SentenceTransformer

INDEX_PATH = os.environ.get("FAISS_INDEX_PATH", "faiss.index")
META_PATH = os.environ.get("META_PATH", "meta.jsonl")
EMB_PATH = os.environ.get("EMB_PATH", "embeddings.npy")
MODEL_NAME = os.environ.get("LOCAL_EMBEDDING_MODEL", "all-MiniLM-L6-v2")

def _create_faiss_index(dim: int):
    # Using inner-product on normalized vectors -> cosine similarity
    index = faiss.IndexFlatIP(dim)
    return index

def build_or_update_index(input_jsonl="papers_with_concepts.jsonl", overwrite=False):
    """
    Build a fresh index (overwrite=True) or update incrementally.
    - meta stored in META_PATH (meta.jsonl)
    - embeddings stored in EMB_PATH (embeddings.npy) aligned to metas
    - faiss index persisted in INDEX_PATH
    """
    existing_metas = load_meta(META_PATH)
    existing_ids = {m["id"] for m in existing_metas}
    new_records = []

    # Load incoming records
    incoming = []
    with open(input_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            incoming.append(rec)

    to_index = []
    new_meta_entries = []
    for rec in incoming:
        if rec["id"] not in existing_ids or overwrite:
            content = rec["title"] + ". " + rec["summary"]
            to_index.append(content)
            new_meta_entries.append({"id": rec["id"], "title": rec["title"], "concepts": rec.get("concepts", []), "published": rec.get("published")})

    # If overwrite -> rebuild from scratch using incoming
    if overwrite or not os.path.exists(META_PATH):
        print("Building fresh index (overwrite or no existing meta)...")
        contents = [r["title"] + ". " + r["summary"] for r in incoming]
        metas = [{"id": r["id"], "title": r["title"], "concepts": r.get("concepts", []), "published": r.get("published")} for r in incoming]
        embeddings = embed_texts(contents)
        dim = embeddings.shape[1]
        index = _create_faiss_index(dim)
        index.add(embeddings)
        faiss.write_index(index, INDEX_PATH)
        np.save(EMB_PATH, embeddings)
        # overwrite meta
        with open(META_PATH, "w", encoding="utf-8") as f:
            for m in metas:
                f.write(json.dumps(m) + "\n")
        print(f"Fresh index built: {INDEX_PATH}, {EMB_PATH}, {META_PATH}")
        return

    # If nothing to add
    if len(to_index) == 0:
        print("No new documents to index.")
        return

    # encode new entries
    print(f"Encoding {len(to_index)} new documents...")
    new_embeddings = embed_texts(to_index)  # returns normalized vectors
    dim = new_embeddings.shape[1]

    # load or create faiss index
    if os.path.exists(INDEX_PATH):
        index = faiss.read_index(INDEX_PATH)
        # verify dim matches
        if index.d != dim:
            raise ValueError(f"Existing index dim {index.d} != new embeddings dim {dim}")
    else:
        index = _create_faiss_index(dim)

    # load existing embeddings if present and append
    if os.path.exists(EMB_PATH):
        old_emb = np.load(EMB_PATH)
        # NOTE: we don't need to reconstruct old index because it already exists on disk.
        # We'll add new embeddings to index and append embeddings.npy
    else:
        # if embeddings file missing but index exists, we won't try to read old emb; only add new ones
        old_emb = None

    # add to faiss
    index.add(new_embeddings)
    faiss.write_index(index, INDEX_PATH)

    # append embeddings.npy
    if old_emb is None:
        np.save(EMB_PATH, new_embeddings)
    else:
        merged = np.vstack([old_emb, new_embeddings])
        np.save(EMB_PATH, merged)

    # append meta
    append_meta(new_meta_entries, META_PATH)
    print(f"Appended {len(new_meta_entries)} docs to index. Index saved to {INDEX_PATH}.")

def load_index(index_path=INDEX_PATH, meta_path=META_PATH):
    if not os.path.exists(index_path):
        raise FileNotFoundError(f"{index_path} not found. Build index first.")
    index = faiss.read_index(index_path)
    metas = load_meta(meta_path)
    return index, metas

if __name__ == "__main__":
    # quick CLI
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="input", default="papers_with_concepts.jsonl")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    build_or_update_index(args.input, overwrite=args.overwrite)
