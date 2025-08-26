import argparse, os, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.utils.config import RecsysConfig
from src.utils.logger import log
from src.utils.data_io import save_json, load_csv
from src.evaluation.validation import train_test_split_per_user
from src.evaluation.metrics import precision_at_k, recall_at_k, ndcg_at_k, map_at_k, rmse
from src.models.popularity import PopularityModel
from src.models.mf_sgd import MatrixFactorizationSGD

def build_id_maps(df, user_col='user_id', item_col='item_id'):
    users = sorted(df[user_col].unique().tolist())
    items = sorted(df[item_col].unique().tolist())
    user_map = {u: i for i, u in enumerate(users)}
    item_map = {m: i for i, m in enumerate(items)}
    return user_map, item_map

def evaluate_topk(model, test_df, train_df, user_map, item_map, k=10):
    # actual items in user's test set
    actual_list = []
    pred_list = []
    for u, grp in test_df.groupby('user_id'):
        actual = grp['item_id'].tolist()
        seen = set(train_df[train_df['user_id'] == u]['item_id'].tolist())
        preds = [i for i, _ in model.recommend(u, seen, user_map, item_map, k=k)]
        actual_list.append(actual)
        pred_list.append(preds)
    prec = np.mean([precision_at_k(a, p, k=k) for a, p in zip(actual_list, pred_list)])
    rec = np.mean([recall_at_k(a, p, k=k) for a, p in zip(actual_list, pred_list)])
    ndcg = np.mean([ndcg_at_k(a, p, k=k) for a, p in zip(actual_list, pred_list)])
    mapk = map_at_k(actual_list, pred_list, k=k)
    return dict(precision=prec, recall=rec, ndcg=ndcg, map=mapk)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--factors", type=int, default=40)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--reg", type=float, default=0.02)
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()

    cfg = RecsysConfig()
    os.makedirs(cfg.artifacts_dir, exist_ok=True)

    # Load data
    log("Loading data...")
    users = load_csv(cfg.data_users)
    items = load_csv(cfg.data_items)
    inter = load_csv(cfg.data_interactions)

    # Train/val split
    log("Splitting train/test per-user...")
    train_df, test_df = train_test_split_per_user(inter, test_ratio=0.2)

    # Build maps
    user_map, item_map = build_id_maps(train_df)
    save_json(cfg.user_map, user_map)
    save_json(cfg.item_map, item_map)
    # Save catalog for app
    items[['item_id','title']].to_csv(cfg.item_catalog, index=False)

    # Train popularity for baseline
    log("Training baseline Popularity model...")
    pop = PopularityModel().fit(train_df)

    # Train MF
    log("Training MatrixFactorizationSGD...")
    n_users = len(user_map); n_items = len(item_map)
    mf = MatrixFactorizationSGD(n_users, n_items, n_factors=args.factors, lr=args.lr, reg=args.reg, n_epochs=args.epochs)
    mf.fit(train_df, user_map, item_map)

    # Persist model
    log("Saving artifacts...")
    np.savez(cfg.model_file, P=mf.P, Q=mf.Q, bu=mf.bu, bi=mf.bi,
             global_mean=mf.global_mean_, n_users=n_users, n_items=n_items, n_factors=args.factors)

    # Plot loss curve
    plt.figure()
    plt.plot(mf.loss_history_)
    plt.title("MF Training RMSE per Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("RMSE")
    plt.grid(True)
    plt.savefig("results/loss_curve_mf.png", bbox_inches="tight")
    plt.close()

    if args.evaluate:
        log("Evaluating Top-K metrics...")
        metrics_mf = evaluate_topk(mf, test_df, train_df, user_map, item_map, k=args.topk)

        # Popularity as fallback recommender for eval
        actual_list = []
        pred_list = []
        for u, grp in test_df.groupby('user_id'):
            actual = grp['item_id'].tolist()
            seen = set(train_df[train_df['user_id'] == u]['item_id'].tolist())
            preds = pop.recommend(u, seen, k=args.topk)
            actual_list.append(actual); pred_list.append(preds)
        metrics_pop = {
            "precision": float(np.mean([precision_at_k(a, p, k=args.topk) for a, p in zip(actual_list, pred_list)])),
            "recall": float(np.mean([recall_at_k(a, p, k=args.topk) for a, p in zip(actual_list, pred_list)])),
            "ndcg": float(np.mean([ndcg_at_k(a, p, k=args.topk) for a, p in zip(actual_list, pred_list)])),
            "map": float(np.mean([precision_at_k(a, p, k=args.topk) for a, p in zip(actual_list, pred_list)])), # simple proxy
        }

        # Save summary
        summary = pd.DataFrame([
            dict(model="MF", **metrics_mf),
            dict(model="Popularity", **metrics_pop),
        ])
        summary.to_csv("results/metrics_summary.csv", index=False)

        # Precision/Recall @ different k
        ks = [5, 10, 20]
        pr = []
        ndcgs = []
        for K in ks:
            m = evaluate_topk(mf, test_df, train_df, user_map, item_map, k=K)
            pr.append((K, m['precision'], m['recall']))
            ndcgs.append((K, m['ndcg']))
        pr = np.array(pr)
        ndcgs = np.array(ndcgs, dtype=float).flatten()

        # Plot P/R@K
        plt.figure()
        plt.plot(pr[:,0], pr[:,1], marker='o', label='Precision')
        plt.plot(pr[:,0], pr[:,2], marker='o', label='Recall')
        plt.title("Precision/Recall @ K (MF)")
        plt.xlabel("K")
        plt.ylabel("Score")
        plt.legend()
        plt.grid(True)
        plt.savefig("results/precision_recall_at_k.png", bbox_inches="tight")
        plt.close()

        # Plot NDCG@K
        plt.figure()
        plt.plot(ks, ndcgs, marker='o')
        plt.title("NDCG @ K (MF)")
        plt.xlabel("K")
        plt.ylabel("NDCG")
        plt.grid(True)
        plt.savefig("results/ndcg_at_k.png", bbox_inches="tight")
        plt.close()

        # Example recs for first 5 users in test
        ex_rows = []
        for uid in test_df['user_id'].unique()[:5]:
            seen = set(train_df[train_df['user_id'] == uid]['item_id'].tolist())
            recs = mf.recommend(uid, seen, user_map, item_map, k=10)
            for rank, (iid, score) in enumerate(recs, start=1):
                ex_rows.append(dict(user_id=uid, rank=rank, item_id=iid, score=score))
        pd.DataFrame(ex_rows).to_csv("results/example_recommendations.csv", index=False)

    log("Done. Artifacts and results written to src/artifacts and results/.")

if __name__ == "__main__":
    main()