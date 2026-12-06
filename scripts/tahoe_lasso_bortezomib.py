"""L1 stability selection on the bortezomib contrast, against the other selectors.

First real-data test of pydeepmapper.lasso, which so far is validated only on
synthetic planted truth. The question is whether an L1 penalty picks the same
genes as univariate ranking and attribution, or different ones.

It should differ in a specific way. Univariate ranks each gene alone, so it
fills its list with correlated members of one strong group. L1 penalises the
group: it keeps a representative and zeros the neighbours, so a sparse fit
should spread across groups rather than within one. Stability selection then
recovers the group membership by refitting on resamples.

Arms, all on the SAME split with the SAME downstream logistic fit, so the
only thing differing is the selector:

  univariate       top-k by rank-sum AUC on the training split
  lasso            top-k by L1 selection frequency over resamples
  lasso single     one L1 fit, to show what the resampling buys
  random           k random detected genes, the floor

Cross-referenced against the attribution lists already saved by
tahoe_stable_core_compare.json, so all three selectors meet on one contrast.

Run: ~/miniconda3/envs/tahoe/bin/python tahoe_lasso_bortezomib.py
Out: results/tahoe_lasso_bortezomib_3seeds.json
"""
from __future__ import annotations
import json, sys, time
import numpy as np
from scipy import sparse
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "/home/tansel/deepmapper-pkg")
from pydeepmapper.lasso import stability_select, fit as lasso_fit

OUTD = "/media/tansel/PHEAVEN2/GeneChords"
V2 = f"{OUTD}/cache/CVCL_0546_bortezomib_v2"
KS = [60, 180]
SPLIT_SEEDS = [0, 1, 2]   # matched to every other selector comparison here
N_CELLS = 6000
C_L1 = 0.05
N_RESAMPLES = 30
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


def main():
    z = np.load(f"{V2}_meta.npz", allow_pickle=True)
    genes = z["genes"].astype(str)
    Xall = sparse.load_npz(f"{V2}_X.npz")
    rng = np.random.default_rng(0)
    pos = np.where(z["y"] == 1)[0]
    keep = [pos]
    for p in np.unique(z["plates"][pos]):
        c = np.where((z["y"] == 0) & (z["plates"] == p))[0]
        if len(c):
            keep.append(rng.choice(c, min(int((z["plates"][pos] == p).sum()), len(c)),
                                   replace=False))
    sel = rng.permutation(np.concatenate(keep))
    X = normalize(Xall[sel]); y = z["y"][sel]
    gi = {g: i for i, g in enumerate(genes)}

    res = {"contrast": "SW480 bortezomib vs plate-matched DMSO",
           "split_seeds": SPLIT_SEEDS, "C": C_L1, "n_resamples": N_RESAMPLES,
           "why_three_splits": "a single split cannot be compared against the "
                               "paper's +-0.007 tolerance, which is a spread "
                               "across seeds. This matches the seeds used by "
                               "every other selector comparison in this work.",
           "per_split": [], "per_k": {}}
    acc = {k: {"univariate": [], "lasso_stability": [], "lasso_single": [],
               "random_detected": [], "jaccard": []} for k in KS}

    for sd in SPLIT_SEEDS:
        idx = np.arange(len(y))
        if len(idx) > N_CELLS:
            idx, _ = train_test_split(idx, train_size=N_CELLS, stratify=y, random_state=sd)
        itr, ite = train_test_split(idx, test_size=0.4, stratify=y[idx], random_state=sd)
        Xtr, Xte, ytr, yte = X[itr], X[ite], y[itr], y[ite]

        def score(names):
            cols = np.array([gi[g] for g in names if g in gi])
            if len(cols) < 2:
                return None
            a = np.asarray(Xtr[:, cols].todense()); b = np.asarray(Xte[:, cols].todense())
            m = make_pipeline(StandardScaler(),
                              LogisticRegression(max_iter=4000)).fit(a, ytr)
            return round(float(roc_auc_score(yte, m.decision_function(b))), 4)

        au = mass_auc(Xtr, ytr)
        order = np.argsort(au)[::-1]
        one = lasso_fit(Xtr, ytr, C=C_L1, feature_names=list(genes))
        st = stability_select(Xtr, ytr, C=C_L1, n_resamples=N_RESAMPLES,
                              feature_names=list(genes), seed=sd)
        det = np.where(np.asarray((Xtr > 0).sum(axis=0)).ravel() >= 0.01 * Xtr.shape[0])[0]
        rr = np.random.default_rng(100 + sd)
        entry = {"split_seed": sd, "lasso_single_n_selected": one.n_selected,
                 "lasso_stability_n_at_threshold": st.n_selected, "auc": {}}
        for k in KS:
            univ = [str(g) for g in genes[order[:k]]]
            las = [n for n, _f, _c in st.ranking(k)]
            one_k = [n for n, _f, _c in sorted(
                [(genes[i], 0.0, abs(v)) for i, v in enumerate(one.coefficients) if v != 0],
                key=lambda t: -t[2])[:k]]
            rnd = [str(genes[i]) for i in rr.choice(det, k, replace=False)]
            vals = {"univariate": score(univ), "lasso_stability": score(las),
                    "lasso_single": score(one_k), "random_detected": score(rnd)}
            entry["auc"][k] = vals
            for nm in vals:
                acc[k][nm].append(vals[nm])
            acc[k]["jaccard"].append(round(len(set(las) & set(univ)) / len(set(las) | set(univ)), 3))
            if sd == SPLIT_SEEDS[0]:
                res["per_k"].setdefault(k, {})["genes_split0"] = {
                    "lasso_stability": las, "univariate": univ}
        res["per_split"].append(entry)
        log(f"split {sd}: " + " | ".join(
            f"k{k} univ {entry['auc'][k]['univariate']} lasso {entry['auc'][k]['lasso_stability']}"
            for k in KS))

    for k in KS:
        d = res["per_k"].setdefault(k, {})
        for nm in ("univariate", "lasso_stability", "lasso_single", "random_detected"):
            v = np.array(acc[k][nm], dtype=float)
            d[nm] = {"mean": round(float(v.mean()), 4), "sd": round(float(v.std()), 4),
                     "per_split": [round(float(x), 4) for x in v]}
        gap = np.array(acc[k]["lasso_stability"]) - np.array(acc[k]["univariate"])
        d["lasso_minus_univariate"] = {
            "mean": round(float(gap.mean()), 4), "sd": round(float(gap.std()), 4),
            "per_split": [round(float(x), 4) for x in gap],
            "consistent_sign": bool((gap > 0).all() or (gap < 0).all())}
        d["jaccard_lasso_vs_univariate"] = {
            "mean": round(float(np.mean(acc[k]["jaccard"])), 3),
            "per_split": acc[k]["jaccard"]}
        log(f"k={k}: univ {d['univariate']['mean']}+-{d['univariate']['sd']} | "
            f"lasso {d['lasso_stability']['mean']}+-{d['lasso_stability']['sd']} | "
            f"gap {d['lasso_minus_univariate']['mean']}+-{d['lasso_minus_univariate']['sd']} "
            f"(consistent sign: {d['lasso_minus_univariate']['consistent_sign']})")

    json.dump(res, open(f"{OUTD}/results/tahoe_lasso_bortezomib_3seeds.json", "w"), indent=2)
    log("LASSO BORTEZOMIB COMPLETE")


if __name__ == "__main__":
    main()
