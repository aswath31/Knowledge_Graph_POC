# build_graph.py

import pandas as pd
import numpy as np
from tqdm import tqdm
from faiss_manager import FAISSManager
from neo4j_ops import populate_neo4j
from embeddings import get_embeddings



def extract_entities_and_relationships(text):
    """
    Splits text into unique words as 'entities'
    and creates simple relationships between consecutive words.
    """
    words = list(set(text.split()))
    entities = words[:min(len(words), 50)]  # max 50 entities
    relationships = []
    for i in range(len(entities) - 1):
        relationships.append((entities[i], entities[i + 1], "related_to"))
    return entities, relationships


# --- Process uploaded file ---


def process_documents(file_path, faiss_mgr):
    # Try UTF-8 first, then fall back to Latin-1 if decoding fails
    try:
        if file_path.endswith(".csv"):
            df = pd.read_csv(file_path, encoding="utf-8")
        else:
            df = pd.read_csv(file_path, sep="\t", encoding="utf-8")
    except UnicodeDecodeError:
        # Fallback for non-UTF-8 files
        if file_path.endswith(".csv"):
            df = pd.read_csv(file_path, encoding="latin1")
        else:
            df = pd.read_csv(file_path, sep="\t", encoding="latin1")

    # --- Convert each row to a single text string ---
    texts = df.apply(lambda x: " ".join(map(str, x)), axis=1).tolist()

    # --- Dummy entity extraction ---
    entities = list({word for text in texts for word in text.split()})
    relationships = [
        (entities[i], "related_to", entities[(i + 1) % len(entities)])
        for i in range(len(entities))
    ]

    # --- Prepare fake vectors and IDs ---
    vectors = []
    ids = []
    for idx, text in enumerate(texts):
        vec = [float(hash(text) % 1000) / 1000.0] * 128  # fake 128-dim vector
        vectors.append(vec)
        ids.append(f"row_{idx}")

    import numpy as np
    faiss_mgr.add_vectors(np.array(vectors, dtype="float32"), ids)

    return len(texts), len(set(entities)), len(relationships), ids


# --- Build or update FAISS index separately ---
def build_or_update_index(faiss_mgr: FAISSManager, texts, ids):
    vectors = np.array(get_embeddings(texts)).astype("float32")
    faiss_mgr.add_vectors(vectors, ids)
