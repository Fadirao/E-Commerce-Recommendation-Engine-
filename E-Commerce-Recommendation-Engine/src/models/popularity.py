import numpy as np
import pandas as pd

class PopularityModel:
    """Non-personalized baseline: top items by average rating and support."""
    def __init__(self, min_count=5):
        self.min_count = min_count
        self.item_scores_ = None

    def fit(self, interactions, item_col='item_id', rating_col='rating'):
        g = interactions.groupby(item_col)[rating_col].agg(['mean', 'count']).reset_index()
        g['score'] = g['mean'] * np.log1p(g['count'])
        g = g[g['count'] >= self.min_count]
        self.item_scores_ = g[[item_col, 'score']].sort_values('score', ascending=False).reset_index(drop=True)
        return self

    def recommend(self, user_id, seen_items, k=10, item_col='item_id'):
        # filter seen
        cand = self.item_scores_[~self.item_scores_[item_col].isin(seen_items)]
        return cand.head(k)[item_col].tolist()