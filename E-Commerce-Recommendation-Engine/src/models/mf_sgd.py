import numpy as np

class MatrixFactorizationSGD:
    """Biased Matrix Factorization trained with SGD on explicit ratings."""
    def __init__(self, n_users, n_items, n_factors=40, lr=0.01, reg=0.02, n_epochs=15, seed=42):
        self.n_users = n_users
        self.n_items = n_items
        self.n_factors = n_factors
        self.lr = lr
        self.reg = reg
        self.n_epochs = n_epochs
        self.seed = seed
        self.global_mean_ = 0.0
        self.P = None  # user factors (n_users x n_factors)
        self.Q = None  # item factors (n_items x n_factors)
        self.bu = None # user bias (n_users)
        self.bi = None # item bias (n_items)
        self.loss_history_ = []

    def fit(self, interactions, user_map, item_map):
        rng = np.random.default_rng(self.seed)
        self.P = 0.01 * rng.standard_normal((self.n_users, self.n_factors))
        self.Q = 0.01 * rng.standard_normal((self.n_items, self.n_factors))
        self.bu = np.zeros(self.n_users)
        self.bi = np.zeros(self.n_items)

        # map to idx
        u_idx = interactions['user_id'].map(user_map).values
        i_idx = interactions['item_id'].map(item_map).values
        r = interactions['rating'].values.astype(float)
        self.global_mean_ = float(r.mean())

        for epoch in range(self.n_epochs):
            # SGD loop (shuffle)
            order = np.arange(len(r))
            rng.shuffle(order)
            se = 0.0
            for t in order:
                u = u_idx[t]; i = i_idx[t]; rt = r[t]
                pred = self.predict_idx(u, i)
                e = rt - pred

                # gradients
                self.bu[u] += self.lr * (e - self.reg * self.bu[u])
                self.bi[i] += self.lr * (e - self.reg * self.bi[i])
                Pu = self.P[u, :].copy()
                Qi = self.Q[i, :].copy()
                self.P[u, :] += self.lr * (e * Qi - self.reg * Pu)
                self.Q[i, :] += self.lr * (e * Pu - self.reg * Qi)

                se += e * e
            rmse = np.sqrt(se / len(r))
            self.loss_history_.append(rmse)

    def predict_idx(self, u, i):
        return self.global_mean_ + self.bu[u] + self.bi[i] + np.dot(self.P[u, :], self.Q[i, :])

    def predict(self, user_id, item_id, user_map, item_map):
        u = user_map.get(user_id, None)
        i = item_map.get(item_id, None)
        if u is None or i is None:
            return self.global_mean_
        return float(self.predict_idx(u, i))

    def recommend(self, user_id, seen_items, user_map, item_map, k=10):
        u = user_map.get(user_id, None)
        if u is None:
            return []
        # score unseen items
        scores = []
        for item_orig, i in item_map.items():
            if item_orig in seen_items:
                continue
            s = self.predict_idx(u, i)
            scores.append((item_orig, float(s)))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:k]