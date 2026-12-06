"""If each selector's unstable picks are dropped, do the selectors still differ?

Curiosity question, not for the paper. The n=30 comparison found attribution
agreeing with itself at 0.714 while the two selectors agree at only 0.261. So
part of the between-method gap could be attribution's leftover noise. Strip
that out and ask again.

  DM stable core   genes attribution picks in BOTH arrangement seeds on the
                   same split, i.e. its own reproducible signal
  univariate       deterministic given the split, so its list IS its core

Then: does the stable core agree with univariate any better than the full
list does, and does dropping the unstable picks cost or gain held-out AUC?

Also reports the intersection and each side's exclusive genes, scored, so the
question "are the agreed genes the ones doing the work" gets an answer rather
than an inference from overlap.

SAVES THE GENE LISTS. The previous script computed Jaccards and threw the
sets away, which is why this rerun was needed at all.

Run: ~/miniconda3/envs/dmcmp/bin/python tahoe_stable_core_compare.py
Out: results/tahoe_stable_core_compare.json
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
from pydeepmapper.config import DeepMapperConfig, BackboneSpec
from pydeepmapper.runner import run as dm_run

OUTD = "/media/tansel/PHEAVEN2/GeneChords"
V2 = f"{OUTD}/cache/CVCL_0546_bortezomib_v2"
KS = [60, 180]
SPLIT_SEED = 0
ARR_SEEDS = [100, 200]
N_PASSES = 30
N_CELLS = 6000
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

    idx = np.arange(len(y))
    if len(idx) > N_CELLS:
        idx, _ = train_test_split(idx, train_size=N_CELLS, stratify=y,
                                  random_state=SPLIT_SEED)
    itr, ite = train_test_split(idx, test_size=0.4, stratify=y[idx],
                                random_state=SPLIT_SEED)
    Xtr, Xte, ytr, yte = X[itr], X[ite], y[itr], y[ite]
    gi = {g: i for i, g in enumerate(genes)}
    log(f"{len(itr)} train, {len(ite)} test cells")

    def score(names):
        names = [g for g in names if g in gi]
        if len(names) < 2:
            return None
        cols = np.array([gi[g] for g in names])
        a = np.asarray(Xtr[:, cols].todense()); b = np.asarray(Xte[:, cols].todense())
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=4000)).fit(a, ytr)
        return round(float(roc_auc_score(yte, m.decision_function(b))), 4)

    order = np.argsort(mass_auc(Xtr, ytr))[::-1]
    univ = {k: [str(g) for g in genes[order[:k]]] for k in KS}
    log(f"univariate: k60 {score(univ[60])}, k180 {score(univ[180])}")

    dense = np.asarray(Xtr.todense(), dtype=np.float32)
    dm = {}
    for a in ARR_SEEDS:
        cfg = DeepMapperConfig(n_passes=N_PASSES, epochs=25, top_k=Xtr.shape[1],
                               seed=a, backbone=BackboneSpec(kind="cnn"))
        f = dm_run(dense, ytr, cfg, feature_names=list(genes))
        top = [str(n) for n, _s, _m in f.ranking(max(KS))]
        dm[a] = {k: top[:k] for k in KS}
        log(f"DeepMapper arr {a}: k60 {score(dm[a][60])}, k180 {score(dm[a][180])}")

    res = {"question": "if each selector's unstable picks are dropped, do the "
                       "selectors still disagree, and what does it cost?",
           "split_seed": SPLIT_SEED, "arrangement_seeds": ARR_SEEDS,
           "n_passes": N_PASSES, "ks": KS, "per_k": {}}

    def jac(a, b):
        a, b = set(a), set(b)
        return round(len(a & b) / len(a | b), 3) if (a | b) else 0.0

    for k in KS:
        A, B = set(dm[ARR_SEEDS[0]][k]), set(dm[ARR_SEEDS[1]][k])
        core = sorted(A & B)              # attribution's reproducible signal
        drop = sorted(A ^ B)              # picked by one arrangement only
        U = set(univ[k])
        shared = sorted(U & set(core))    # agreed by BOTH selectors, stably
        u_only = sorted(U - set(core))
        d_only = sorted(set(core) - U)
        res["per_k"][k] = {
            "sizes": {"univariate": k, "dm_run_a": k, "dm_stable_core": len(core),
                      "dm_unstable": len(drop), "agreed_by_both": len(shared)},
            "jaccard_univ_vs_dm_full_run": jac(univ[k], dm[ARR_SEEDS[0]][k]),
            "jaccard_univ_vs_dm_stable_core": jac(univ[k], core),
            "auc": {
                "univariate_full": score(univ[k]),
                "dm_full_run_a": score(dm[ARR_SEEDS[0]][k]),
                "dm_stable_core": score(core),
                "dm_unstable_only": score(drop),
                "agreed_by_both": score(shared),
                "univariate_exclusive": score(u_only),
                "dm_core_exclusive": score(d_only)},
            "genes": {"dm_stable_core": core, "agreed_by_both": shared,
                      "univariate_exclusive": u_only[:60],
                      "dm_core_exclusive": d_only[:60]}}
        r = res["per_k"][k]
        log(f"k={k}: DM core {len(core)}/{k} genes | overlap with univariate "
            f"{r['jaccard_univ_vs_dm_full_run']} full -> "
            f"{r['jaccard_univ_vs_dm_stable_core']} core")
        log(f"   AUC: univ {r['auc']['univariate_full']} | dm full "
            f"{r['auc']['dm_full_run_a']} | dm core {r['auc']['dm_stable_core']} | "
            f"dm unstable-only {r['auc']['dm_unstable_only']} | "
            f"agreed-by-both {r['auc']['agreed_by_both']}")

    json.dump(res, open(f"{OUTD}/results/tahoe_stable_core_compare.json", "w"), indent=2)
    log("STABLE CORE COMPARE COMPLETE")


if __name__ == "__main__":
    main()
