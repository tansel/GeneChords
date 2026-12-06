"""T-B14: disjoint abundance-matched gene sets of the ribosomal set's size, each fitted on its own.

The reliance argument says many sets of modest genes each suffice to separate CD4+ memory. This
measures it directly: the detected non-ribosomal genes are partitioned, without replacement, into as
many disjoint sets of 89 genes as the abundance bins allow, each matched gene for gene on mean
log-normalised expression to the 89 cytoplasmic ribosomal genes (twenty quantile bins), and an L2
logistic regression is fitted on each set alone: five stratified folds over cells in the sorted data,
four folds grouped on donor in Hao and OneK1K. The ribosomal set is scored on the same folds.

Run: /opt/anaconda3/envs/deepmapper/bin/python bench/disjoint_matched_subsets.py
Out: results/attribution_de/disjoint_matched_subsets.json
"""
import json, os, sys, time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chord_transfer import load, DATASETS  # noqa: E402

OUT = "results/attribution_de/disjoint_matched_subsets.json"
CYTO = set(open("data/rev1201/cyto_ribo_hgnc.txt").read().split())
MITO = set(open("data/rev1201/mito_ribo_hgnc.txt").read().split())
N_BINS, DETECT, MAX_SETS, SEED = 20, 0.01, 20, 0
t0 = time.time()


def auc_cv(X, y, cols, groups):
    Xd = np.asarray(X[:, cols], dtype=np.float64)
    folds = (GroupKFold(4).split(Xd, y, groups) if groups is not None else StratifiedKFold(5, shuffle=True, random_state=0).split(Xd, y))
    a = []
    for tr, te in folds:
        sc = StandardScaler().fit(Xd[tr])
        clf = LogisticRegression(max_iter=3000, C=1.0).fit(sc.transform(Xd[tr]), y[tr])
        a.append(roc_auc_score(y[te], clf.decision_function(sc.transform(Xd[te]))))
    return float(np.mean(a)), [round(float(v), 4) for v in a]


def main():
    res = {"n_bins": N_BINS, "detect_frac": DETECT, "max_sets": MAX_SETS, "datasets": {}}
    for name, (path, flip) in DATASETS.items():
        X, y, genes = load(name)
        z = np.load(path, allow_pickle=True)
        groups = np.array([str(d) for d in z["donor"]]) if "donor" in z.files else None
        mean = X.mean(0, dtype=np.float64)
        det = (X > 0).mean(0)
        target = np.array([i for i, g in enumerate(genes) if g in CYTO])
        pool = np.array([i for i, g in enumerate(genes) if det[i] >= DETECT and g not in CYTO and g not in MITO])
        q = np.quantile(mean[np.concatenate([pool, target])], np.linspace(0, 1, N_BINS + 1)); q[-1] += 1e-9
        bins = np.digitize(mean, q[1:-1])
        need = np.bincount(bins[target], minlength=N_BINS)
        cap = min(int(np.bincount(bins[pool], minlength=N_BINS)[b] // need[b]) for b in range(N_BINS) if need[b])
        n_sets = min(cap, MAX_SETS)
        rng = np.random.default_rng(SEED)
        remaining = {b: list(rng.permutation(pool[bins[pool] == b])) for b in range(N_BINS)}
        sets = []
        for _ in range(n_sets):
            cols = []
            for b in range(N_BINS):
                for _k in range(need[b]):
                    cols.append(int(remaining[b].pop()))
            sets.append(np.array(cols))
        ribo_auc, ribo_folds = auc_cv(X, y, target, groups)
        aucs = []
        for k, cols in enumerate(sets):
            a, _ = auc_cv(X, y, cols, groups); aucs.append(a)
        d = {"n_cells": int(X.shape[0]), "folds": "GroupKFold(4) on donor" if groups is not None else "StratifiedKFold(5) over cells",
             "n_target": int(len(target)), "n_pool": int(len(pool)), "max_disjoint_sets_possible": int(cap), "n_sets_fitted": n_sets,
             "ribosomal_auc": round(ribo_auc, 4), "ribosomal_per_fold": ribo_folds,
             "disjoint_matched_aucs": [round(a, 4) for a in aucs],
             "disjoint_matched_summary": {"median": round(float(np.median(aucs)), 4), "min": round(float(min(aucs)), 4), "max": round(float(max(aucs)), 4),
                                          "n_above_0.8": int(sum(a > 0.8 for a in aucs)), "n_above_0.9": int(sum(a > 0.9 for a in aucs))},
             "genes_used_in_sets": int(sum(len(s) for s in sets))}
        res["datasets"][name] = d
        print(f"[{time.time()-t0:5.0f}s] {name}: ribosomal {ribo_auc:.3f}; {n_sets} disjoint matched sets (max possible {cap}): "
              f"median {np.median(aucs):.3f} ({min(aucs):.3f} to {max(aucs):.3f}), {d['disjoint_matched_summary']['n_above_0.8']} above 0.8", flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(OUT, "w"), indent=2); print("wrote", OUT)


if __name__ == "__main__":
    main()
