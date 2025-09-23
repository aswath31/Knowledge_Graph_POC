# faiss_manager.py
import faiss
import numpy as np
import json
import os

class FAISSManager:
    def __init__(self, index_path="faiss.index", id_map_path="id_map.json"):
        self.index_path = index_path
        self.id_map_path = id_map_path
        self.index = None
        self.ids = []
        if os.path.exists(index_path) and os.path.exists(id_map_path):
            self.load_index()

    def load_index(self):
        self.index = faiss.read_index(self.index_path)
        with open(self.id_map_path, "r", encoding="utf-8") as f:
            self.ids = json.load(f)

    def save_index(self):
        if self.index is not None:
            faiss.write_index(self.index, self.index_path)
        with open(self.id_map_path, "w", encoding="utf-8") as f:
            json.dump(self.ids, f)

    def add_vectors(self, vectors: np.ndarray, new_ids: list):
        """Add new vectors and IDs to the FAISS index."""
        if self.index is None:
            dim = vectors.shape[1]
            self.index = faiss.IndexFlatL2(dim)
        self.index.add(vectors)
        self.ids.extend(new_ids)
        self.save_index()

    def search(self, query_vector: np.ndarray, k=5):
        if self.index is None or len(self.ids) == 0:
            return []
        D, I = self.index.search(query_vector, k)
        return [self.ids[i] for i in I[0] if i < len(self.ids)]

    def get_all_ids(self):
        return self.ids
