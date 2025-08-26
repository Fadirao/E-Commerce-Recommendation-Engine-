# E-Commerce Recommendation Engine (CF + MF | Flask + Analytics)

**Production-style, MS-level project** implementing Collaborative Filtering (user/item KNN) and
Matrix Factorization (biased SGD) with offline evaluation (RMSE, Precision@K, Recall@K, MAP@K, NDCG@K),
and a Flask web app to serve recommendations.

## Highlights
- Modular codebase with pipelines, evaluation suite, and artifacts persistence.
- Realistic synthetic dataset with 2,000 users, 1,000 items, ~60k interactions w/ timestamps.
- Reproducible training / evaluation scripts.
- Ready to run locally or in Docker.
- Results and plots included in `results/`.

## Quickstart
```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

# Train MF & evaluate
python src/pipelines/train_pipeline.py --epochs 15 --factors 40 --topk 10 --evaluate

# Run app
export FLASK_APP=src/app.py
flask run --port 8000
```

Open http://127.0.0.1:8000 and query with a user id from `data/interactions.csv`.

## Structure
```
src/
  app.py                 # Flask app
  models/                # Popularity, UserKNN, ItemKNN, MF (SGD)
  evaluation/            # Metrics, validation, plotting
  pipelines/             # Train/evaluate pipeline
  utils/                 # Config, IO, logger
  db/                    # Optional DB schema/loader
  artifacts/             # Saved models & mappings
data/                    # Synthetic users/items/interactions
results/                 # Metrics, plots, example recs
tests/                   # Unit tests
docs/                    # Architecture/API docs
```

## Included Results
- `results/metrics_summary.csv`
- `results/loss_curve_mf.png`
- `results/precision_recall_at_k.png`
- `results/ndcg_at_k.png`
- `results/example_recommendations.csv`