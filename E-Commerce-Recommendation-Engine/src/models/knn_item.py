import numpy as np
import pandas as pd
from collections import defaultdict

class ItemKNN:
    """Item-based CF with cosine similarity on centered ratings."""
    def __init__(self, k_neighbors=50, min_overlap=3):
        self.k_neighbors = k_neighbors
        self.min_overlap = min_overlap
        self.item_user = None  # dict item -> {user: rating}
        self.user_items = None # dict user -> set(items)

    def fit(self, interactions, user_col='user_id', item_col='item_id', rating_col='rating'):
        self.item_user = defaultdict(dict)
        self.user_items = defaultdict(set)
        for _, r in interactions[[user_col, item_col, rating_col]].iterrows():
            u, i, v = int(r[user_col]), int(r[item_col]), float(r[rating_col])
            self.item_user[i][u] = v
            self.user_items[u].add(i)
        return self

    @staticmethod
    def _cosine(a, b):
        users = set(a.keys()) & set(b.keys())
        if len(users) == 0:
            return 0.0
        va = np.array([a[u] for u in users], dtype=float)
        vb = np.array([b[u] for u in users], dtype=float)
        va = va - va.mean()
        vb = vb - vb.mean()
        na = np.linalg.norm(va); nb = np.linalg.norm(vb)
        if na == 0 or nb == 0:
            return 0.0
        return float(np.dot(va, vb) / (na * nb))

    def recommend(self, user_id, seen_items, k=10):
        # candidate items: neighbors of items seen by user
        scores = {}
        for i in seen_items:
            vec_i = self.item_user.get(i, {})
            # compute similarity to all items
            for j, vec_j in self.item_user.items():
                if j in seen_items:
                    continue
                sim = self._cosine(vec_i, vec_j)
                if sim > 0:
                    scores[j] = scores.get(j, 0.0) + sim
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [i for i, _ in ranked[:k]]