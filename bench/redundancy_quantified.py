"""How many disjoint gene sets can separate the same cell state?

Every negative result in this paper points the same way. An abundance-matched null
matches the ribosomal set. A matched coding set matches the lncRNA set. Permuting
two thousand arbitrary genes barely moves a trained model. Each is usually read as
a failure of a specific claim, and together they are evidence for a positive one:
the information that distinguishes a cell state is spread so widely that many
disjoint sets of genes each carry enough of it.

This measures that directly. Genes are ranked once on a training split, then
partitioned into disjoint blocks of equal size, taking the strongest genes first,
then the next, and so on. Each block is fitted and scored on cells that took no
part in ranking or fitting. If the state were carried by a small number of
informative genes, the first block would separate well and the rest would fall to
chance. The shape of that curve is the result.

Run: conda run -n deepmapper python bench/redundancy_quantified.py
Out: results/attribution_de/redundancy_quantified.json
"""
from __future__ import annotations
import json, os
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

OUT = "results/attribution_de"; os.makedirs(OUT, exist_ok=True)
BLOCK = int(os.environ.get("BLOCK", 200))
N_BLOCKS = int(os.environ.get("N_BLOCKS", 25))
SEED = 0


def welch_t(X, y):
    A, B = X[y == 1], X[y == 0]
    se = np.sqrt(A.var(0, ddof=1)/len(A) + B.var(0, ddof=1)/len(B)); se[se == 0] = np.inf
    return np.abs((A.mean(0) - B.mean(0)) / se)


def fit_auc(Xtr, ytr, Xte, yte, cols):
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0))
    m.fit(Xtr[:, cols], ytr)
    return float(roc_auc_score(yte, m.predict_proba(Xte[:, cols])[:, 1]))


def main():
    z = np.load("cache/cd4_sanity_input.npz", allow_pickle=True)
    X, y, genes = z["X"], z["y"].astype(int), np.array([str(g) for g in z["genes"]])
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(y)); cut = int(0.6*len(y))
    tr, te = np.sort(idx[:cut]), np.sort(idx[cut:])
    det = (X[tr] > 0).mean(0) >= 0.05
    elig = np.where(det)[0]
    t = welch_t(X[tr], y[tr])
    order = elig[np.argsort(-t[elig])]          # ranked on the training split only
    print(f"{len(y)} cells, {len(elig)} genes detected in >=5% of training cells; "
          f"rank and fit on {len(tr)}, score on {len(te)}", flush=True)

    full = fit_auc(X[tr], y[tr], X[te], y[te], elig)
    print(f"all {len(elig)} detected genes: AUC {full:.4f}\n", flush=True)
    print(f"{'block':>6s} {'genes ranked':>14s} {'AUC':>7s} {'best single in block':>22s}")
    res = {"n_cells": int(len(y)), "n_genes_eligible": int(len(elig)),
           "block_size": BLOCK, "all_genes_auc": round(full, 4), "blocks": []}
    for b in range(N_BLOCKS):
        cols = order[b*BLOCK:(b+1)*BLOCK]
        if len(cols) < BLOCK: break
        a = fit_auc(X[tr], y[tr], X[te], y[te], cols)
        singles = [max(roc_auc_score(y[te], X[te][:, g]), 1-roc_auc_score(y[te], X[te][:, g]))
                   for g in cols]
        best = float(max(singles))
        res["blocks"].append({"block": b+1, "rank_range": [int(b*BLOCK+1), int((b+1)*BLOCK)],
                              "auc": round(a, 4), "best_single_auc": round(best, 4)})
        print(f"{b+1:6d} {f'{b*BLOCK+1}-{(b+1)*BLOCK}':>14s} {a:7.4f} {best:22.4f}", flush=True)

    aucs = [x["auc"] for x in res["blocks"]]
    over = [i+1 for i,a in enumerate(aucs) if a >= 0.90]
    res["n_blocks_over_0.90"] = len(over)
    res["n_blocks_over_0.80"] = int(sum(a >= 0.80 for a in aucs))
    res["last_block_auc"] = aucs[-1] if aucs else None
    print(f"\ndisjoint blocks of {BLOCK} genes reaching AUC 0.90: {len(over)} of {len(aucs)}")
    print(f"reaching 0.80: {res['n_blocks_over_0.80']} of {len(aucs)}")
    with open(f"{OUT}/redundancy_quantified.json", "w") as fh:
        json.dump(res, fh, indent=2)
    print(f"wrote {OUT}/redundancy_quantified.json")


if __name__ == "__main__":
    main()
