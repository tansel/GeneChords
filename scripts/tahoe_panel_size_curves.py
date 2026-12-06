"""Held-out AUC against panel size, 1 to 180 genes, for selected contrasts.

The paper asserts that sixty genes is a generous but arbitrary setting and
that the number matters less than it looks. That claim currently rests on
scattered points: a few k values for two drugs, and three sizes for line
identity. This produces the actual curve, on contrasts chosen to span the
range from "one gene nearly suffices" to "sixty is not enough".

Every curve carries a random-gene control at the same sizes, because the
interesting question is not whether more features help but whether the
SELECTED features are doing the work at each size.

Selection is on the training split only at every k, so the curves are honest
at every point rather than only at the reported one.

Contrasts:
  responses  bortezomib (strong), tofacitinib (strong), dexamethasone (weak),
             adagrasib within HOP62 (weak, allele-selective)
  identity   PANC-1 (easy), NCI-H661 (hardest well-sampled),
             NCI-H596 (under-sampled, 345 cells)

Run: ~/miniconda3/envs/tahoe/bin/python tahoe_panel_size_curves.py
Out: results/tahoe_panel_size_curves.json
"""
from __future__ import annotations
import json, time
import numpy as np
from scipy import sparse
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

OUTD = "/media/tansel/PHEAVEN2/GeneChords"
KS = [1, 2, 3, 5, 8, 12, 20, 30, 45, 60, 90, 120, 150, 180]
SEEDS = [0, 1, 2]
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
    a = np.zeros(Xtr.shape[1])
    for lo in range(0, Xtr.shape[1], 4000):
        b = np.asarray(Xtr[:, lo:lo + 4000].todense())
        r = np.apply_along_axis(rankdata, 0, b)
        u = r[ytr == 1].sum(axis=0) - n1 * (n1 + 1) / 2
        a[lo:lo + 4000] = np.maximum(u / (n1 * n0), 1 - u / (n1 * n0))
    return a


def curve(name, X, y, res, rng_seed=0):
    """AUC at each k, selected genes and random genes, averaged over seeds."""
    sel = {k: [] for k in KS}
    rnd = {k: [] for k in KS}
    for s in SEEDS:
        itr, ite = train_test_split(np.arange(len(y)), test_size=0.4,
                                    stratify=y, random_state=s)
        Xtr, Xte, ytr, yte = X[itr], X[ite], y[itr], y[ite]
        au = mass_auc(Xtr, ytr)
        order = np.argsort(au)[::-1]
        rng = np.random.default_rng(1000 + s)
        det = np.where(np.asarray((Xtr > 0).sum(axis=0)).ravel()
                       >= 0.01 * Xtr.shape[0])[0]
        for k in KS:
            for cols, store in ((order[:k], sel),
                                (rng.choice(det, min(k, len(det)), replace=False), rnd)):
                a = np.asarray(Xtr[:, cols].todense()); b = np.asarray(Xte[:, cols].todense())
                m = make_pipeline(StandardScaler(),
                                  LogisticRegression(max_iter=3000)).fit(a, ytr)
                store[k].append(float(roc_auc_score(yte, m.decision_function(b))))
        log(f"  {name}: seed {s} done")
    res["curves"][name] = {
        "n_cells": int(X.shape[0]),
        "selected": {k: round(float(np.mean(v)), 4) for k, v in sel.items()},
        "selected_sd": {k: round(float(np.std(v)), 4) for k, v in sel.items()},
        "random": {k: round(float(np.mean(v)), 4) for k, v in rnd.items()},
    }
    sc = res["curves"][name]["selected"]
    log(f"{name}: k=1 {sc[1]:.3f}  k=10ish {sc[12]:.3f}  k=60 {sc[60]:.3f}  k=180 {sc[180]:.3f}")


def plate_matched(Xraw, pos_idx, ctrl_idx, plates, rng, cap=8000):
    """Controls drawn per plate in proportion to the treated cells on that
    plate, which is the construction used everywhere else in this work. Taking
    controls at random instead lets plate composition separate the classes: an
    earlier version of this script did that and reported a single gene
    separating dexamethasone at 0.999, which is an artefact, not a result.
    Normalisation happens AFTER stacking raw counts, as elsewhere."""
    pp = plates[pos_idx]
    keep = []
    for pl in np.unique(pp):
        c = ctrl_idx[plates[ctrl_idx] == pl]
        if len(c):
            keep.append(rng.choice(c, min(int((pp == pl).sum()), len(c)), replace=False))
    if not keep:
        raise SystemExit("ABORT: no plate overlap between treated and control cells")
    ctl = np.concatenate(keep)
    n = min(len(pos_idx), len(ctl), cap)
    p = rng.choice(pos_idx, n, replace=False); q = rng.choice(ctl, n, replace=False)
    X = normalize(sparse.vstack([Xraw[p], Xraw[q]]).tocsr())
    y = np.concatenate([np.ones(n, np.int8), np.zeros(n, np.int8)])
    o = rng.permutation(len(y))
    return X[o], y[o]


def balanced_identity(Xraw, mask_pos, rng, cap=8000):
    """Identity contrasts need no plate matching: all lines share every well
    by the Mosaic design, so plate cannot separate one line from the rest."""
    p = np.where(mask_pos)[0]; q = np.where(~mask_pos)[0]
    n = min(len(p), len(q), cap)
    idx = np.concatenate([rng.choice(p, n, replace=False), rng.choice(q, n, replace=False)])
    X = normalize(Xraw[idx])
    y = np.concatenate([np.ones(n, np.int8), np.zeros(n, np.int8)])
    o = rng.permutation(len(y))
    return X[o], y[o]


def main():
    res = {"ks": KS, "seeds": SEEDS,
           "note": "selection on TRAIN only at every k; random control drawn from "
                   "genes detected in >=1% of training cells",
           "curves": {}}
    rng = np.random.default_rng(0)

    z = np.load(f"{OUTD}/cache/CVCL_0546_bortezomib_v2_meta.npz", allow_pickle=True)
    Xb = sparse.load_npz(f"{OUTD}/cache/CVCL_0546_bortezomib_v2_X.npz")   # raw counts
    pl = z["plates"]
    X, y = plate_matched(Xb, np.where(z["y"] == 1)[0], np.where(z["y"] == 0)[0], pl, rng)
    curve("bortezomib (SW480)", X, y, res)

    # immune drug cells live in their own cache; their controls are the DMSO
    # cells of the bortezomib cache, matched plate by plate. The two caches
    # share the atlas gene axis, so columns correspond.
    zi = np.load(f"{OUTD}/cache/CVCL_0546_immune_meta.npz", allow_pickle=True)
    Xi = sparse.load_npz(f"{OUTD}/cache/CVCL_0546_immune_X.npz")
    Xc = Xb[np.where(z["y"] == 0)[0]]
    cpl = pl[z["y"] == 0]
    for full, short in (("Dexamethasone", "dexamethasone (SW480)"),
                        ("Tofacitinib", "tofacitinib (SW480)")):
        m = np.where(zi["drug"] == full)[0]
        stack = sparse.vstack([Xi[m], Xc]).tocsr()
        plates = np.concatenate([zi["plates"][m], cpl])
        X, y = plate_matched(stack, np.arange(len(m)),
                             np.arange(len(m), stack.shape[0]), plates, rng)
        curve(short, X, y, res)

    za = np.load(f"{OUTD}/cache/adagrasib/CVCL_1285_meta.npz", allow_pickle=True)
    Xa = sparse.load_npz(f"{OUTD}/cache/adagrasib/CVCL_1285_X.npz")
    X, y = plate_matched(Xa, np.where(za["y"] == 1)[0], np.where(za["y"] == 0)[0],
                         za["plates"], rng)
    curve("adagrasib (HOP62)", X, y, res)

    lines = np.load(f"{OUTD}/cache/dmso_atlas/meta.npz", allow_pickle=True)["line"].astype(str)
    Xd = sparse.load_npz(f"{OUTD}/cache/dmso_atlas/X.npz")
    for cid, nm in (("CVCL_0480", "PANC-1 identity"),
                    ("CVCL_1577", "NCI-H661 identity"),
                    ("CVCL_1571", "NCI-H596 identity (345 cells)")):
        X, y = balanced_identity(Xd, lines == cid, rng)
        curve(nm, X, y, res)

    json.dump(res, open(f"{OUTD}/results/tahoe_panel_size_curves.json", "w"), indent=2)
    log("PANEL SIZE CURVES COMPLETE")


if __name__ == "__main__":
    main()
