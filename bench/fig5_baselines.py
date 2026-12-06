"""T-B11: Figure 5 baselines on the same split as fig5_dense.json.

Same cells, same 60/40 split (seed from attribution_sanity.SEED), same chord AUC
(standardise, L2 logistic regression fitted on the 60% selection split, AUC on the other
40%). Three gene sets of 60, each chosen on the selection split only:
  top_t        the 60 genes with the largest |Welch t| between the two classes
  abund_match  60 genes matched one to one on mean expression to the attribution top 60,
               drawn at random within the same expression bin (20 draws)
  random       60 genes drawn uniformly among genes expressed in the selection split (20 draws)
The attribution top 60 come from fig5_dense_panels.npz (occlusion, which equals IG-zero
here; see fig5_dense_occlusion_vs_ig_NOTE.md) and saliency.

Run: python bench/fig5_baselines.py   (from ~/Dev/GeneChords)
Out: results/attribution_de/fig5_baselines.json
"""
from __future__ import annotations
import json, sys
sys.path.insert(0, "bench")
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from attribution_sanity import SEED

TOPK, NDRAW, NBIN = 60, 20, 50
OUT = "results/attribution_de/fig5_baselines.json"


def marginal_t(X, y):
    A, B = X[y == 1], X[y == 0]
    se = np.sqrt(A.var(0, ddof=1)/len(A) + B.var(0, ddof=1)/len(B)); se[se == 0] = np.inf
    return (A.mean(0) - B.mean(0)) / se


def chord_auc(Xtr, ytr, Xte, yte, cols):
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=4000, C=1.0))
    m.fit(Xtr[:, cols], ytr)
    return float(roc_auc_score(yte, m.predict_proba(Xte[:, cols])[:, 1]))


def main():
    z = np.load("cache/cd4_sanity_input.npz", allow_pickle=True)
    X, y = z["X"], z["y"].astype(np.int64)
    genes = np.array([str(g) for g in z["genes"]])
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(y)); cut = int(0.6*len(y))
    tr, te = np.sort(idx[:cut]), np.sort(idx[cut:])
    Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]

    p = np.load("results/attribution_de/fig5_dense_panels.npz", allow_pickle=True)
    attr_sets = {m: p[f"{m}__top"].astype(int) for m in ("occlusion", "saliency")}
    for m, s in attr_sets.items():
        assert list(genes[s]) == [str(g) for g in p[f"{m}__member_genes"]], m

    t = marginal_t(Xtr, ytr)
    top_t = np.argsort(-np.abs(np.nan_to_num(t)))[:TOPK]
    mu = Xtr.mean(0); expressed = np.where(mu > 0)[0]
    edges = np.quantile(mu[expressed], np.linspace(0, 1, NBIN + 1))
    bin_of = np.full(len(mu), -1); bin_of[expressed] = np.clip(np.searchsorted(edges, mu[expressed], "right") - 1, 0, NBIN - 1)

    res = {"n_cells": int(len(y)), "n_select_fit": int(len(tr)), "n_scored": int(len(te)),
           "top_k": TOPK, "n_draws": NDRAW, "split_seed": SEED, "sets": {}}
    res["sets"]["top_abs_t"] = {"auc": round(chord_auc(Xtr, ytr, Xte, yte, top_t), 4),
                                "genes": list(genes[top_t[:10]])}
    for m, s in attr_sets.items():
        res["sets"][f"attribution_{m}"] = {"auc": round(chord_auc(Xtr, ytr, Xte, yte, s), 4),
                                           "overlap_with_top_abs_t": int(len(set(s) & set(top_t)))}
        aucs = []
        for d in range(NDRAW):
            r = np.random.default_rng(1000 + d); pick = []
            for g in s:
                pool = np.setdiff1d(np.where(bin_of == bin_of[g])[0], np.r_[s, pick])
                pick.append(int(r.choice(pool)) if len(pool) else int(g))
            aucs.append(chord_auc(Xtr, ytr, Xte, yte, np.array(pick)))
        res["sets"][f"abundance_matched_to_{m}"] = {"auc_mean": round(float(np.mean(aucs)), 4),
            "auc_min": round(float(np.min(aucs)), 4), "auc_max": round(float(np.max(aucs)), 4)}
    aucs = [chord_auc(Xtr, ytr, Xte, yte, np.random.default_rng(2000 + d).choice(expressed, TOPK, replace=False))
            for d in range(NDRAW)]
    res["sets"]["random_expressed"] = {"auc_mean": round(float(np.mean(aucs)), 4),
        "auc_min": round(float(np.min(aucs)), 4), "auc_max": round(float(np.max(aucs)), 4)}
    json.dump(res, open(OUT, "w"), indent=2)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
