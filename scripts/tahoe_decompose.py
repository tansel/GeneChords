"""Does the shared core carry the separation, or is the signal redundant?

Jaccard measures list agreement, not where the discrimination lives. This
decomposes the SW480 bortezomib chord on identical splits:

  full-60            the paper's chord (baseline)
  intersection       only the genes BOTH selectors chose (from the DM run)
  univariate-only    the 60 minus the intersection
  rank bands         1-20, 21-40, 41-60 (disjoint slices of the same ranking)
  deep bands         61-120, 121-300, 301-600 (genes the chord never used)
  random-60          60 detected genes drawn at random (null control)

If intersection-only ~ full-60 AND the exclusive/deep sets collapse, the
separation is localised in the shared core. If the disjoint sets each stay
high, the signal is redundant and no particular subset owns it - which is
the chord claim, and it also explains a low Jaccard between selectors.

Run: ~/miniconda3/envs/tahoe/bin/python tahoe_decompose.py
Out: results/tahoe_chord_decomposition.json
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


def fit_auc(Xtr, ytr, Xte, yte, cols):
    if len(cols) == 0:
        return None
    a = np.asarray(Xtr[:, cols].todense())
    b = np.asarray(Xte[:, cols].todense())
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0)).fit(a, ytr)
    return float(roc_auc_score(yte, clf.decision_function(b)))


def main():
    z = np.load(f"{CACHE}_meta.npz", allow_pickle=True)
    X = sparse.load_npz(f"{CACHE}_X.npz")
    y_all, plates = z["y"], z["plates"]
    genes = np.load(f"{OUTD}/cache/adagrasib/genes.npy", allow_pickle=True).astype(str)
    dm = json.load(open(f"{OUTD}/results/tahoe_dm_vs_univariate.json"))
    shared_by_seed = {r["seed"]: set(r["shared_genes"]) for r in dm["per_seed"]}

    rng = np.random.default_rng(0)
    pos = np.where(y_all == 1)[0]
    keep = [pos]
    for p in np.unique(plates[pos]):
        cand = np.where((y_all == 0) & (plates == p))[0]
        if len(cand):
            keep.append(rng.choice(cand, min(int((plates[pos] == p).sum()), len(cand)), replace=False))
    sel = rng.permutation(np.concatenate(keep))
    Xb, yb = normalize(X[sel]), y_all[sel]
    det = np.asarray((Xb > 0).mean(axis=0)).ravel()
    detected = np.where(det >= 0.01)[0]
    log(f"{Xb.shape[0]} cells; {len(detected)} genes detected >=1%")

    res = {"contrast": "SW480 bortezomib vs plate-matched DMSO", "topK": TOPK, "seeds": SEEDS,
           "question": "is the separation localised in the genes both selectors chose, "
                       "or is it redundant across the ranking?",
           "per_seed": []}
    for s in SEEDS:
        itr, ite = train_test_split(np.arange(len(yb)), test_size=0.4, stratify=yb, random_state=s)
        Xtr, Xte, ytr, yte = Xb[itr], Xb[ite], yb[itr], yb[ite]
        order = np.argsort(mass_auc(Xtr, ytr))[::-1]
        top60 = order[:TOPK]
        names60 = [genes[c] for c in top60]
        shared = shared_by_seed.get(s, set())
        inter_cols = np.array([c for c in top60 if genes[c] in shared])
        excl_cols = np.array([c for c in top60 if genes[c] not in shared])
        row = {
            "seed": s,
            "n_intersection_genes": int(len(inter_cols)),
            "full_60": fit_auc(Xtr, ytr, Xte, yte, top60),
            "intersection_only": fit_auc(Xtr, ytr, Xte, yte, inter_cols),
            "univariate_exclusive": fit_auc(Xtr, ytr, Xte, yte, excl_cols),
            "rank_1_20": fit_auc(Xtr, ytr, Xte, yte, order[:20]),
            "rank_21_40": fit_auc(Xtr, ytr, Xte, yte, order[20:40]),
            "rank_41_60": fit_auc(Xtr, ytr, Xte, yte, order[40:60]),
            "rank_61_120": fit_auc(Xtr, ytr, Xte, yte, order[60:120]),
            "rank_121_300": fit_auc(Xtr, ytr, Xte, yte, order[120:300]),
            "rank_301_600": fit_auc(Xtr, ytr, Xte, yte, order[300:600]),
            "random_60_detected": fit_auc(Xtr, ytr, Xte, yte,
                                          rng.choice(detected, 60, replace=False)),
            "best_single_in_top60": max(
                fit_auc(Xtr, ytr, Xte, yte, np.array([c])) for c in top60[:10]),
            "intersection_genes": sorted(genes[c] for c in inter_cols),
        }
        res["per_seed"].append(row)
        log(f"seed {s}: full {row['full_60']:.4f} | inter({len(inter_cols)}) "
            f"{row['intersection_only']:.4f} | excl {row['univariate_exclusive']:.4f} | "
            f"41-60 {row['rank_41_60']:.4f} | 121-300 {row['rank_121_300']:.4f} | "
            f"random60 {row['random_60_detected']:.4f}")

    keys = ["full_60", "intersection_only", "univariate_exclusive", "rank_1_20", "rank_21_40",
            "rank_41_60", "rank_61_120", "rank_121_300", "rank_301_600", "random_60_detected"]
    res["summary"] = {k: round(float(np.mean([r[k] for r in res["per_seed"] if r[k] is not None])), 4)
                      for k in keys}
    json.dump(res, open(f"{OUTD}/results/tahoe_chord_decomposition.json", "w"), indent=2)
    log("SUMMARY " + json.dumps(res["summary"]))
    log("DECOMPOSITION COMPLETE")


if __name__ == "__main__":
    main()
