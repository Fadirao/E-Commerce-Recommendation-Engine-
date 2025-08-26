# Architecture

## Models
- **PopularityModel**: Non-personalized baseline.
- **UserKNN**: Cosine similarity over user vectors.
- **ItemKNN**: Cosine similarity over item vectors.
- **MatrixFactorizationSGD**: Biased MF with SGD and L2 regularization.

## Pipelines
`src/pipelines/train_pipeline.py` handles:
1. Data load & preprocessing
2. Train/val split (per-user stratified)
3. Train MF
4. Evaluate MF & baselines
5. Persist artifacts
6. Plot results

## Serving
`src/app.py` loads artifacts and exposes `/recommend?user_id=...&k=10`.