"""Line identity one-vs-rest across ALL 50 atlas lines, not the pilot's 14.

The pilot (tahoe_baseline_identity.py) ran on the 14 lines whose DMSO cells
were already cached from the drug panels, because it avoided a scan. The
full-atlas DMSO extraction exists now (cache/dmso_atlas, 96,955 cells, 50
lines), so the "every one of 14 lines" claim can be replaced with every one
of 50 at no extraction cost. A reviewer who reads "14 of 50" will ask which
14 and why, and the honest answer was "the ones already on disk".

Design: per line, one-vs-rest, balanced by subsampling the rest to the line's
own count (capped), selection on TRAIN only by univariate AUC, logistic
regression on the top 60, scored on held-out cells, three seeds.

No plate matching is possible or needed here: this is DMSO-only, and the
Mosaic design pools all lines into the same wells, so line identity cannot be
a well or batch effect by construction.

Run: ~/miniconda3/envs/tahoe/bin/python tahoe_line_identity_all50.py
Out: results/tahoe_line_identity_all50.json (chord, best single, random-60 control, rank 61-120)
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
CDIR = f"{OUTD}/cache/dmso_atlas"
CAP = 1500          # per class, per seed
TOPK = 60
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
    """Returns (direction-agnostic AUC, raw AUC). The raw value keeps the
    direction, which the caller needs: a gene that is DOWN in the positive
    class scores below 0.5 raw, and scoring it on test without flipping it
    reports a number below chance for what is by construction the best gene.
    An earlier version of this script returned only the folded value and did
    exactly that, reporting a best single gene at 0.185."""
    n1 = int(ytr.sum()); n0 = len(ytr) - n1
    raw = np.zeros(Xtr.shape[1])
    for lo in range(0, Xtr.shape[1], 4000):
        b = np.asarray(Xtr[:, lo:lo + 4000].todense())
        r = np.apply_along_axis(rankdata, 0, b)
        u = r[ytr == 1].sum(axis=0) - n1 * (n1 + 1) / 2
        raw[lo:lo + 4000] = u / (n1 * n0)
    return np.maximum(raw, 1 - raw), raw


def main():
    genes = np.load(f"{CDIR}/genes.npy", allow_pickle=True).astype(str)
    lines = np.load(f"{CDIR}/meta.npz", allow_pickle=True)["line"].astype(str)
    X = normalize(sparse.load_npz(f"{CDIR}/X.npz"))
    uniq = sorted(set(lines))
    log(f"{X.shape[0]} DMSO cells, {len(uniq)} lines, {X.shape[1]} genes")

    res = {"n_cells": int(X.shape[0]), "n_lines": len(uniq), "topK": TOPK,
           "cap_per_class": CAP, "seeds": SEEDS,
           "protocol": "DMSO cells only, one-vs-rest, balanced; selection on TRAIN only; "
                       "no plate matching needed because all lines share wells by design",
           "lines": {}}
    for li in uniq:
        pos = np.where(lines == li)[0]
        neg_all = np.where(lines != li)[0]
        if len(pos) < 200:
            res["lines"][li] = {"n_cells": int(len(pos)), "skipped": "under 200 cells"}
            log(f"{li}: only {len(pos)} cells, skipped")
            continue
        ch, si, rnd, nxt, t120, t180 = [], [], [], [], [], []
        for s in SEEDS:
            rng = np.random.default_rng(s)
            n = min(len(pos), CAP)
            p = rng.choice(pos, n, replace=False)
            q = rng.choice(neg_all, n, replace=False)
            idx = np.concatenate([p, q])
            y = np.concatenate([np.ones(n, np.int8), np.zeros(n, np.int8)])
            itr, ite = train_test_split(np.arange(len(y)), test_size=0.4,
                                        stratify=y, random_state=s)
            Xtr, Xte = X[idx[itr]], X[idx[ite]]
            ytr, yte = y[itr], y[ite]
            au, raw = mass_auc(Xtr, ytr)
            top = np.argsort(au)[::-1][:TOPK]
            def fit(cols):
                a = np.asarray(Xtr[:, cols].todense()); b = np.asarray(Xte[:, cols].todense())
                m = make_pipeline(StandardScaler(),
                                  LogisticRegression(max_iter=3000)).fit(a, ytr)
                return float(roc_auc_score(yte, m.decision_function(b)))
            ch.append(fit(top))
            # CONTROL: does the chord's membership matter, or would any 60 genes do?
            # Without this, "60 features beat 1 feature" is indistinguishable from
            # "these 60 genes carry identity". Drawn from genes detected in the
            # training cells so the comparison is size- and detectability-matched.
            det = np.where(np.asarray((Xtr > 0).sum(axis=0)).ravel() >= 0.01 * Xtr.shape[0])[0]
            rnd.append(fit(rng.choice(det, min(TOPK, len(det)), replace=False)))
            # and the next band down, to test redundancy as we do for the drugs
            order = np.argsort(au)[::-1]
            nxt.append(fit(order[TOPK:2 * TOPK]))
            # cumulative sizes: does adding more of the ranking still buy anything?
            t120.append(fit(order[:120]))
            t180.append(fit(order[:180]))
            g = int(top[0])
            sign = 1.0 if raw[g] >= 0.5 else -1.0      # direction fixed on TRAIN
            si.append(float(roc_auc_score(yte, sign * np.asarray(Xte[:, g].todense()).ravel())))
            if s == 0:
                members = [str(genes[c]) for c in top[:12]]
        res["lines"][li] = {"n_cells": int(len(pos)),
                            "chord_auc": round(float(np.mean(ch)), 4),
                            "chord_sd": round(float(np.std(ch)), 4),
                            "best_single_auc": round(float(np.mean(si)), 4),
                            "random60_auc": round(float(np.mean(rnd)), 4),
                            "rank61_120_auc": round(float(np.mean(nxt)), 4),
                            "top120_auc": round(float(np.mean(t120)), 4),
                            "top180_auc": round(float(np.mean(t180)), 4),
                            "top_members": members}
        log(f"{li}: chord {np.mean(ch):.4f} single {np.mean(si):.4f} "
            f"random60 {np.mean(rnd):.4f} next60 {np.mean(nxt):.4f} "
            f"top120 {np.mean(t120):.4f} top180 {np.mean(t180):.4f} (n={len(pos)})")

    ok = [v for v in res["lines"].values() if "chord_auc" in v]
    res["summary"] = {
        "n_scored": len(ok),
        "chord_median": round(float(np.median([v["chord_auc"] for v in ok])), 4),
        "chord_min": round(float(min(v["chord_auc"] for v in ok)), 4),
        "chord_max": round(float(max(v["chord_auc"] for v in ok)), 4),
        "single_median": round(float(np.median([v["best_single_auc"] for v in ok])), 4),
        "single_min": round(float(min(v["best_single_auc"] for v in ok)), 4),
        "n_lines_chord_above_0.99": int(sum(v["chord_auc"] >= 0.99 for v in ok)),
        "random60_median": round(float(np.median([v["random60_auc"] for v in ok])), 4),
        "rank61_120_median": round(float(np.median([v["rank61_120_auc"] for v in ok])), 4),
        "top120_median": round(float(np.median([v["top120_auc"] for v in ok])), 4),
        "top180_median": round(float(np.median([v["top180_auc"] for v in ok])), 4),
    }
    log(f"SUMMARY {res['summary']}")
    json.dump(res, open(f"{OUTD}/results/tahoe_line_identity_all50.json", "w"), indent=2)
    log("LINE IDENTITY ALL-50 COMPLETE")


if __name__ == "__main__":
    main()
