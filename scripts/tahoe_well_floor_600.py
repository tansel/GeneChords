"""C-B2: the replicate-well floor with the survey's own protocol at the survey's cell count.

The survey (tahoe_chord_survey.py) fits a top-60 chord and picks the best single gene on the
training 60% of a balanced contrast with at most 600 drug cells, and reports the chord AUC,
the best-single-gene AUC and their gap on the other 40%. tahoe_well_floor_by_n.py measured
only the chord on vehicle-against-vehicle pairs. This script runs the survey protocol on every
pair of replicate DMSO_TF wells of SW480 (same plate, two wells) at 600 and 2,400 cells a side,
so chord, single gene and gap all have a floor at matched size. Seed 0 is the survey's single
split; seeds 1 and 2 give the spread.

Run: ~/miniconda3/envs/tahoe/bin/python tahoe_well_floor_600.py
Out: results/tahoe_well_floor_600.json
"""
import json, time
import numpy as np
from scipy import sparse
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

C = "/media/tansel/PHEAVEN2/GeneChords/cache/well_effect"
OUT = "/media/tansel/PHEAVEN2/GeneChords/results/tahoe_well_floor_600.json"
TOPK, SEEDS, DET = 60, [0, 1, 2], 0.01
t0 = time.time()


def log(m):
    print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)


def norm(M):
    c = np.asarray(M.sum(axis=1)).ravel(); c[c == 0] = 1
    Y = sparse.diags(1e4 / c) @ M; Y.data = np.log1p(Y.data); return Y.tocsc()


def mass_auc_cols(Xtr, ytr, cols):
    n1 = int(ytr.sum()); n0 = len(ytr) - n1
    aucs = np.zeros(len(cols))
    for lo in range(0, len(cols), 4000):
        sel = cols[lo:lo + 4000]
        r = rankdata(np.asarray(Xtr[:, sel].todense()), axis=0)
        u = r[ytr == 1].sum(axis=0) - n1 * (n1 + 1) / 2
        aucs[lo:lo + 4000] = np.maximum(u / (n1 * n0), 1 - u / (n1 * n0))
    return aucs


def single_auc(x, y):
    a = roc_auc_score(y, x); return max(a, 1 - a)


def one(X, ia, ib, k, rng):
    ia = rng.choice(ia, k, replace=False); ib = rng.choice(ib, k, replace=False)
    idx = np.concatenate([ib, ia]); y = np.r_[np.zeros(k, int), np.ones(k, int)]
    Xn = norm(X[idx])
    det = np.asarray((Xn > 0).mean(axis=0)).ravel()
    feat = np.where(det >= DET)[0]
    out = []
    for s in SEEDS:
        tr, te = train_test_split(np.arange(len(y)), test_size=0.4, stratify=y, random_state=s)
        aucs = mass_auc_cols(Xn[tr], y[tr], feat)
        order = feat[np.argsort(aucs)[::-1][:TOPK]]
        Xtr_d = np.asarray(Xn[tr][:, order].todense()); Xte_d = np.asarray(Xn[te][:, order].todense())
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)).fit(Xtr_d, y[tr])
        c = roc_auc_score(y[te], clf.decision_function(Xte_d))
        bi = int(np.argmax([single_auc(Xtr_d[:, j], y[tr]) for j in range(TOPK)]))
        sg = single_auc(Xte_d[:, bi], y[te])
        out.append({"seed": s, "chord_auc": round(float(c), 4), "best_single_auc": round(float(sg), 4),
                    "gap": round(float(c - sg), 4), "best_single_gene": str(genes[order[bi]]),
                    "n_features": int(len(feat))})
    return out


genes = np.load(f"{C}/genes.npy", allow_pickle=True).astype(str)
z = np.load(f"{C}/meta.npz", allow_pickle=True)
drug, plate, samp = (z[k].astype(str) for k in ("drug", "plate", "sample"))
X = sparse.load_npz(f"{C}/X.npz").tocsr()
log(f"cache loaded: {X.shape[0]} cells, {X.shape[1]} genes")

pairs = []
for p in sorted(set(plate[drug == "DMSO_TF"])):
    ss = sorted(set(samp[(drug == "DMSO_TF") & (plate == p)]))
    if len(ss) < 2:
        continue
    pairs.append((p, np.where((drug == "DMSO_TF") & (plate == p) & (samp == ss[0]))[0],
                  np.where((drug == "DMSO_TF") & (plate == p) & (samp == ss[1]))[0]))
log(f"{len(pairs)} replicate vehicle-well pairs")

res = {"design": "SW480 vehicle well against its replicate vehicle well on the same plate, survey "
                 "protocol (tahoe_chord_survey.py): balanced, 60/40 stratified split, top-60 by "
                 "folded train AUC among genes detected in >=1% of the pair's cells, L2 logistic "
                 "regression, best single gene chosen on train among the 60; seed 0 is the survey's "
                 "split, seeds 1 and 2 the spread", "cells_per_side": {}}
rng = np.random.default_rng(0)
for k in (600, 2400):
    rows = []
    for p, a, b in pairs:
        if min(len(a), len(b)) < k:
            continue
        r = one(X, a, b, k, rng)
        rows.append({"plate": p, "n_well_a": int(len(a)), "n_well_b": int(len(b)), "seeds": r})
        s0 = r[0]
        log(f"k={k} plate {p}: seed0 chord {s0['chord_auc']:.3f} single {s0['best_single_auc']:.3f} "
            f"gap {s0['gap']:+.3f} ({s0['best_single_gene']}); 3-seed chord "
            f"{np.mean([q['chord_auc'] for q in r]):.3f} gap {np.mean([q['gap'] for q in r]):+.3f}")
    def summ(key, which):
        v = [row["seeds"][0][key] if which == "seed0" else np.mean([q[key] for q in row["seeds"]]) for row in rows]
        return {"median": round(float(np.median(v)), 4), "min": round(float(min(v)), 4),
                "max": round(float(max(v)), 4), "n_pairs": len(v)}
    res["cells_per_side"][k] = {"pairs": rows,
                                "seed0": {m: summ(m, "seed0") for m in ("chord_auc", "best_single_auc", "gap")},
                                "mean_of_3_seeds": {m: summ(m, "mean") for m in ("chord_auc", "best_single_auc", "gap")},
                                "gap_positive_seed0": int(sum(row["seeds"][0]["gap"] > 0 for row in rows))}
    s = res["cells_per_side"][k]["seed0"]
    log(f"SUMMARY k={k}: {len(rows)} pairs; seed0 chord median {s['chord_auc']['median']} "
        f"({s['chord_auc']['min']} to {s['chord_auc']['max']}), single median {s['best_single_auc']['median']}, "
        f"gap median {s['gap']['median']} ({s['gap']['min']} to {s['gap']['max']})")
json.dump(res, open(OUT, "w"), indent=2)
log(f"WELL FLOOR 600 COMPLETE, wrote {OUT}")
