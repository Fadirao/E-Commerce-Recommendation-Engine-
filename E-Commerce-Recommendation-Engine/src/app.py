import os, json
import pandas as pd
from flask import Flask, request, render_template
from src.utils.config import RecsysConfig
from src.utils.data_io import load_json
from src.models.mf_sgd import MatrixFactorizationSGD

app = Flask(__name__)

cfg = RecsysConfig()
# Lazy load artifacts on first request
_model = None
_user_map = None
_item_map = None
_catalog = None

def load_artifacts():
    global _model, _user_map, _item_map, _catalog
    if _model is not None:
        return
    _user_map = load_json(cfg.user_map)
    _item_map = load_json(cfg.item_map)
    _catalog = pd.read_csv(cfg.item_catalog)
    data = dict(**{k: v for k, v in zip(['P','Q','bu','bi','global_mean','n_users','n_items','n_factors'],
                                        [None]*7)})
    # model file is npz
    npz = dict()
    import numpy as np
    with np.load(cfg.model_file) as f:
        npz = {k: f[k] for k in f.files}
    m = MatrixFactorizationSGD(int(npz['n_users']), int(npz['n_items']), int(npz['n_factors']))
    m.P = npz['P']; m.Q = npz['Q']; m.bu = npz['bu']; m.bi = npz['bi']
    m.global_mean_ = float(npz['global_mean'])
    _model = m

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/recommend", methods=["GET"])
def recommend():
    load_artifacts()
    user_id = int(request.args.get("user_id"))
    k = int(request.args.get("k", 10))

    # read interactions to compute seen items quickly
    inter = pd.read_csv(RecsysConfig().data_interactions)
    seen = set(inter[inter['user_id'] == user_id]['item_id'].tolist())

    recs = _model.recommend(user_id, seen, _user_map, _item_map, k=k)
    # attach titles
    cat = _catalog.set_index('item_id')['title'].to_dict()
    payload = [dict(item_id=i, title=cat.get(i, f"Item {i}"), score=s) for i, s in recs]
    return render_template("index.html", user_id=user_id, recs=payload)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)