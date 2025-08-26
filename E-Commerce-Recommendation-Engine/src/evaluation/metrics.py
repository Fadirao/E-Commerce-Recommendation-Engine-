import numpy as np

def rmse(y_true, y_pred):
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    return np.sqrt(np.mean((y_true - y_pred) ** 2))

def precision_at_k(actual, predicted, k=10):
    if k <= 0:
        return 0.0
    actual_set = set(actual)
    pred_k = predicted[:k]
    hits = sum(1 for x in pred_k if x in actual_set)
    return hits / k

def recall_at_k(actual, predicted, k=10):
    if not actual:
        return 0.0
    actual_set = set(actual)
    pred_k = predicted[:k]
    hits = sum(1 for x in pred_k if x in actual_set)
    return hits / len(actual_set)

def dcg_at_k(relevance, k):
    rel = np.asfarray(relevance)[:k]
    if rel.size:
        return rel[0] + np.sum(rel[1:] / np.log2(np.arange(2, rel.size + 1)))
    return 0.0

def ndcg_at_k(actual, predicted, k=10):
    actual_set = set(actual)
    rel = [1.0 if p in actual_set else 0.0 for p in predicted[:k]]
    dcg = dcg_at_k(rel, k)
    ideal_rel = sorted(rel, reverse=True)
    idcg = dcg_at_k(ideal_rel, k)
    return (dcg / idcg) if idcg > 0 else 0.0

def map_at_k(list_of_actual, list_of_predicted, k=10):
    # Mean Average Precision at K
    def apk(actual, predicted, k):
        if not actual:
            return 0.0
        actual = set(actual)
        score = 0.0
        hits = 0
        for i, p in enumerate(predicted[:k], start=1):
            if p in actual:
                hits += 1
                score += hits / i
        return score / min(k, len(actual)) if actual else 0.0

    return float(np.mean([apk(a, p, k) for a, p in zip(list_of_actual, list_of_predicted)]))