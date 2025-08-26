import numpy as np
import pandas as pd
from collections import defaultdict

class UserKNN:
    """User-based CF with cosine similarity on centered ratings."""
    def __init__(self, k_neighbors=30, min_overlap=3):
        self.k_neighbors = k_neighbors
        self.min_overlap = min_overlap
        self.user_item = None  # dict user -> {item: rating}
        self.item_users = None # dict item -> set(users)

    def fit(self, interactions, user_col='user_id', item_col='item_id', rating_col='rating'):
        self.user_item = defaultdict(dict)
        self.item_users = defaultdict(set)
        for _, r in interactions[[user_col, item_col, rating_col]].iterrows():
            u, i, v = int(r[user_col]), int(r[item_col]), float(r[rating_col])
            self.user_item[u][i] = v
            self.item_users[i].add(u)
        return self

    @staticmethod
    def _cosine(a, b):
        # a, b are dict item->rating aligned implicitly by keys intersection
        keys = set(a.keys()) & set(b.keys())
        if len(keys) == 0:
            return 0.0
        va = np.array([a[k] for k in keys], dtype=float)
        vb = np.array([b[k] for k in keys], dtype=float)
        if va.size < 1:
            return 0.0
        # mean-center
        va = va - va.mean()
        vb = vb - vb.mean()
        na = np.linalg.norm(va)
        nb = np.linalg.norm(vb)
        if na == 0 or nb == 0:
            return 0.0
        return float(np.dot(va, vb) / (na * nb))

    def recommend(self, user_id, seen_items, k=10):
        # compute neighbors
        target = self.user_item.get(user_id, {})
        sims = []
        for u, vec in self.user_item.items():
            if u == user_id:
                continue
            overlap = len(set(target.keys()) & set(vec.keys()))
            if overlap < self.min_overlap:
                continue
            sims.append((u, self._cosine(target, vec)))
        sims.sort(key=lambda x: x[1], reverse=True)
        sims = sims[: self.k_neighbors]

        # score candidate items by weighted sum
        scores = {}
        for nbr, s in sims:
            for i, r in self.user_item[nbr].items():
                if i in seen_items:
                    continue
                scores[i] = scores.get(i, 0.0) + s * r
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [i for i, _ in ranked[:k]]