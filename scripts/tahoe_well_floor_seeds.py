"""Author item 7 (3 December 2026): the replicate-well floor over more splits.

tahoe_well_floor_600.py ran the survey protocol on every pair of replicate DMSO_TF wells of
SW480 with seeds 0, 1 and 2, and the paper quotes seed 0 (gap median 0.100) with the three-seed
mean (0.107) as the spread. The survey's own gap on SW480 is 0.103, between the two, so the
direction of the comparison depends on the seed. This script runs the same protocol over N
splits (default 10) and reports, per seed, the across-plate median of chord AUC, best single
gene and gap, plus the median and range of those medians over seeds. Same cache, same
protocol, same cell counts (600 and 2,400 a side). tahoe_well_floor_600.json is left alone.

Run: ~/miniconda3/envs/tahoe/bin/python tahoe_well_floor_seeds.py [N_SEEDS]
Out: results/tahoe_well_floor_600_seeds.json
"""
import json, sys, time
import numpy as np
from scipy import sparse
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

C = "/media/tansel/PHEAVEN2/GeneChords/cache/well_effect"
OUT = "/media/tansel/PHEAVEN2/GeneChords/results/tahoe_well_floor_600_seeds.json"
N_SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 10
TOPK, SEEDS, DET = 60, list(range(N_SEEDS)), 0.01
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
    # the cell draw uses the same generator sequence as tahoe_well_floor_600.py, so seed 0 here
    # reproduces that record's seed-0 row for the first pair at each k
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
log(f"cache loaded: {X.shape[0]} cells, {X.shape[1]} genes; {N_SEEDS} seeds")

pairs = []
for p in sorted(set(plate[drug == "DMSO_TF"])):
    ss = sorted(set(samp[(drug == "DMSO_TF") & (plate == p)]))
    if len(ss) < 2:
        continue
    pairs.append((p, np.where((drug == "DMSO_TF") & (plate == p) & (samp == ss[0]))[0],
                  np.where((drug == "DMSO_TF") & (plate == p) & (samp == ss[1]))[0]))
log(f"{len(pairs)} replicate vehicle-well pairs")

res = {"design": "as tahoe_well_floor_600.json (SW480 vehicle well against its replicate on the same "
                 "plate, survey protocol), repeated over more 60/40 splits; per seed the across-plate "
                 "median, then the spread of those medians over seeds", "n_seeds": N_SEEDS,
       "cells_per_side": {}}
rng = np.random.default_rng(0)
for k in (600, 2400):
    rows = []
    for p, a, b in pairs:
        if min(len(a), len(b)) < k:
            continue
        r = one(X, a, b, k, rng)
        rows.append({"plate": p, "n_well_a": int(len(a)), "n_well_b": int(len(b)), "seeds": r})
        log(f"k={k} plate {p}: seed0 gap {r[0]['gap']:+.3f}; {N_SEEDS}-seed mean gap "
            f"{np.mean([q['gap'] for q in r]):+.3f} (min {min(q['gap'] for q in r):+.3f})")
    per_seed = {}
    for s in SEEDS:
        per_seed[s] = {m: round(float(np.median([row["seeds"][s][m] for row in rows])), 4)
                       for m in ("chord_auc", "best_single_auc", "gap")}
        per_seed[s]["gap_positive_pairs"] = int(sum(row["seeds"][s]["gap"] > 0 for row in rows))
    def over_seeds(m):
        v = [per_seed[s][m] for s in SEEDS]
        return {"median": round(float(np.median(v)), 4), "mean": round(float(np.mean(v)), 4),
                "min": round(float(min(v)), 4), "max": round(float(max(v)), 4)}
    def mean_then_median(m):
        v = [np.mean([q[m] for q in row["seeds"]]) for row in rows]
        return round(float(np.median(v)), 4)
    res["cells_per_side"][k] = {
        "n_pairs": len(rows), "pairs": rows,
        "per_seed_median_over_plates": {str(s): per_seed[s] for s in SEEDS},
        "spread_of_medians_over_seeds": {m: over_seeds(m) for m in ("chord_auc", "best_single_auc", "gap")},
        "median_over_plates_of_seed_means": {m: mean_then_median(m) for m in ("chord_auc", "best_single_auc", "gap")}}
    g = res["cells_per_side"][k]["spread_of_medians_over_seeds"]["gap"]
    log(f"SUMMARY k={k}: {len(rows)} pairs; gap median over plates per seed runs {g['min']} to {g['max']} "
        f"(median of medians {g['median']}); seed0 {per_seed[0]['gap']}; "
        f"median of seed means {res['cells_per_side'][k]['median_over_plates_of_seed_means']['gap']}")
    json.dump(res, open(OUT, "w"), indent=2)
log(f"WELL FLOOR SEEDS COMPLETE, wrote {OUT}")
