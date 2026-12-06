"""DeepMapper attribution vs univariate selection, on the SW480 bortezomib anchor.

The one comparison that ties the cancer paper to the T-cell paper's method.
Same contrast, same splits, same downstream fit; only the selector differs.

  Arm A (as used throughout the cancer work): top-60 genes by univariate
        rank-sum AUC on the TRAIN split.
  Arm B (as used in the T-cell paper): DeepMapper trained on the TRAIN split
        with no feature filtering, read by integrated gradients; top-60
        attributed genes.

Both arms then fit the identical L2 logistic regression on TRAIN and score
held-out TEST cells, so any difference is the selector's. Reports per-seed
AUCs, membership Jaccard between arms, and each arm's top genes.

Cells are subsampled per split to keep the dense matrix in memory (62,710
features, no gene filtering, which is DeepMapper's premise).

Run: ~/miniconda3/envs/dmcmp/bin/python tahoe_dm_compare.py
Out: results/tahoe_dm_vs_univariate.json
"""
from __future__ import annotations
import json, os, time
import numpy as np
from scipy import sparse
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

OUTD = "/media/tansel/PHEAVEN2/GeneChords"
CACHE = f"{OUTD}/cache/CVCL_0546_bortezomib_v2"
SEEDS = [0, 1, 2]
TOPK = 60
N_CELLS = 6000            # per split-balanced subsample, keeps 62,710-feature dense arrays sane
t0 = time.time()


def log(m):
    print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)


def normalize(X):
    c = np.asarray(X.sum(axis=1)).ravel(); c[c == 0] = 1
    Xn = sparse.diags(1e4 / c) @ X
    Xn.data = np.log1p(Xn.data)
    return Xn.tocsr()


def mass_auc(Xtr, ytr):
    n1 = int(ytr.sum()); n0 = len(ytr) - n1
    aucs = np.zeros(Xtr.shape[1])
    for lo in range(0, Xtr.shape[1], 3000):
        block = np.asarray(Xtr[:, lo:lo + 3000].todense())
        r = np.apply_along_axis(rankdata, 0, block)
        u = r[ytr == 1].sum(axis=0) - n1 * (n1 + 1) / 2
        aucs[lo:lo + 3000] = np.maximum(u / (n1 * n0), 1 - u / (n1 * n0))
    return aucs


def fit_score(Xtr, ytr, Xte, yte, cols):
    a = np.asarray(Xtr[:, cols].todense())
    b = np.asarray(Xte[:, cols].todense())
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)).fit(a, ytr)
    return float(roc_auc_score(yte, clf.decision_function(b)))


def main():
    z = np.load(f"{CACHE}_meta.npz", allow_pickle=True)
    X = sparse.load_npz(f"{CACHE}_X.npz")
    y_all, plates = z["y"], z["plates"]
    genes = np.load(f"{OUTD}/cache/adagrasib/genes.npy", allow_pickle=True).astype(str)
    rng = np.random.default_rng(0)

    # plate-matched balanced contrast, as in the paper
    pos = np.where(y_all == 1)[0]
    keep = [pos]
    for p in np.unique(plates[pos]):
        cand = np.where((y_all == 0) & (plates == p))[0]
        if len(cand):
            keep.append(rng.choice(cand, min(int((plates[pos] == p).sum()), len(cand)), replace=False))
    sel = rng.permutation(np.concatenate(keep))
    Xb, yb = normalize(X[sel]), y_all[sel]
    log(f"balanced contrast: {Xb.shape[0]} cells x {Xb.shape[1]} genes (no filtering)")

    from pydeepmapper.config import DeepMapperConfig, BackboneSpec
    from pydeepmapper.runner import run as dm_run

    res = {"contrast": "SW480 bortezomib vs plate-matched DMSO",
           "n_cells_balanced": int(Xb.shape[0]), "n_features": int(Xb.shape[1]),
           "cells_per_split": N_CELLS, "topK": TOPK, "seeds": SEEDS,
           "protocol": "identical splits and identical downstream logistic fit; only the "
                       "selector differs (univariate rank-sum AUC vs DeepMapper attribution)",
           "per_seed": []}
    for s in SEEDS:
        idx = np.arange(len(yb))
        if len(idx) > N_CELLS:
            idx, _ = train_test_split(idx, train_size=N_CELLS, stratify=yb, random_state=s)
        itr, ite = train_test_split(idx, test_size=0.4, stratify=yb[idx], random_state=s)
        Xtr, Xte, ytr, yte = Xb[itr], Xb[ite], yb[itr], yb[ite]

        # --- arm A: univariate ---
        colsA = np.argsort(mass_auc(Xtr, ytr))[::-1][:TOPK]
        aucA = fit_score(Xtr, ytr, Xte, yte, colsA)
        log(f"seed {s} arm A (univariate): held-out AUC {aucA:.4f}")

        # --- arm B: DeepMapper attribution on the same TRAIN cells ---
        cfg = DeepMapperConfig(n_passes=3, epochs=25, top_k=Xtr.shape[1], seed=s,
                               backbone=BackboneSpec(kind="cnn"))
        dense_tr = np.asarray(Xtr.todense(), dtype=np.float32)
        f = dm_run(dense_tr, ytr, cfg, feature_names=list(genes))
        top = [str(n) for n, _sc, _mi in f.ranking(TOPK)]
        gi = {g: i for i, g in enumerate(genes)}
        colsB = np.array([gi[g] for g in top if g in gi])
        aucB = fit_score(Xtr, ytr, Xte, yte, colsB)
        log(f"seed {s} arm B (DeepMapper):  held-out AUC {aucB:.4f}")

        setA, setB = {genes[c] for c in colsA}, set(top)
        jac = len(setA & setB) / len(setA | setB)
        res["per_seed"].append({
            "seed": s, "univariate_auc": round(aucA, 4), "deepmapper_auc": round(aucB, 4),
            "membership_jaccard": round(jac, 3),
            "shared_genes": sorted(setA & setB)[:20],
            "univariate_top15": [str(genes[c]) for c in colsA[:15]],
            "deepmapper_top15": top[:15]})
        log(f"seed {s}: membership Jaccard {jac:.3f}")

    A = [r["univariate_auc"] for r in res["per_seed"]]
    B = [r["deepmapper_auc"] for r in res["per_seed"]]
    J = [r["membership_jaccard"] for r in res["per_seed"]]
    res["summary"] = {"univariate_auc_mean": round(float(np.mean(A)), 4),
                      "deepmapper_auc_mean": round(float(np.mean(B)), 4),
                      "membership_jaccard_mean": round(float(np.mean(J)), 3)}
    json.dump(res, open(f"{OUTD}/results/tahoe_dm_vs_univariate.json", "w"), indent=2)
    log(f"SUMMARY univariate {np.mean(A):.4f} | deepmapper {np.mean(B):.4f} | "
        f"Jaccard {np.mean(J):.3f}")
    log("DM COMPARE COMPLETE")


if __name__ == "__main__":
    main()
