from src.evaluation.metrics import rmse, precision_at_k, recall_at_k, ndcg_at_k, map_at_k

def test_rmse():
    assert round(rmse([1,2,3], [1,2,3]), 6) == 0.0

def test_precision_recall_ndcg_map():
    actual = [[1,2,3],[2,3],[3]]
    predicted = [[1,4,5],[3,2],[3,1]]
    assert 0.0 <= precision_at_k(actual[0], predicted[0], k=3) <= 1.0
    assert 0.0 <= recall_at_k(actual[1], predicted[1], k=2) <= 1.0
    assert 0.0 <= ndcg_at_k(actual[2], predicted[2], k=2) <= 1.0
    assert 0.0 <= map_at_k(actual, predicted, k=3) <= 1.0