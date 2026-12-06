"""DeepMapper's top-180 against univariate's top-180, with a noise floor.

The existing comparison (tahoe_dm_compare.py, topK=60) reports that the two
selectors share 19 to 24% of their members and score the same on held-out
cells. That number is uninterpretable on its own, because DeepMapper is
NON-DETERMINISTIC: it averages attribution over random feature arrangements,
so two runs on identical data pick different genes. If DeepMapper agrees with
ITSELF at 0.2, then "the selectors disagree" is not a finding about the
selectors, it is the method's own variance.

So this measures the floor first and the comparison second:

  within-DeepMapper   two runs, same split, different arrangement seed
                      -> DeepMapper's own non-determinism
  between-method      univariate vs DeepMapper, same split
                      -> the quantity of interest
  within-univariate   same selector, different split
                      -> how much the split alone moves membership

The comparison only means something if between-method sits BELOW
within-DeepMapper. If they are equal, the two selectors are drawing from one
redundant pool and neither list is privileged, which is what Section 2.3
found from a different direction.

One fix to the old design. It passed the split seed straight into
DeepMapperConfig(seed=s), so split and arrangement moved together and their
effects could not be separated. Here the split seed and the arrangement seed
are independent.

Reported at k=60 (comparable to the published result) and k=180. Expect
agreement to rise with k for arithmetic reasons alone, which is why the
random-set expectation is reported alongside.

Run: ~/miniconda3/envs/dmcmp/bin/python tahoe_dm_vs_univariate_180.py
Out: results/tahoe_dm_vs_univariate_180_n30.json
"""
from __future__ import annotations
import json, time, itertools
import numpy as np
from scipy import sparse
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from pydeepmapper.config import DeepMapperConfig, BackboneSpec
from pydeepmapper.runner import run as dm_run   # NOT the top-level package:
# `from pydeepmapper import run` fails. Copied from tahoe_dm_compare.py, which works.

OUTD = "/media/tansel/PHEAVEN2/GeneChords"
V2 = f"{OUTD}/cache/CVCL_0546_bortezomib_v2"
KS = [60, 180]
SPLIT_SEEDS = [0, 1, 2]
ARR_SEEDS = [100, 200]          # two independent arrangements per split
N_PASSES = 30                   # the package DEFAULT. The earlier comparison
# script used 3, inherited without thought. Accumulation over arrangements is
# exactly what damps DeepMapper's randomness, so a floor measured at 3 passes
# overstates the instability of the method as it is meant to be run. At 3 the
# floor came out at Jaccard 0.315 (k=60) and 0.386 (k=180); this run says what
# it is at the intended setting.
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


def fit_score(Xtr, ytr, Xte, yte, cols):
    a = np.asarray(Xtr[:, cols].todense()); b = np.asarray(Xte[:, cols].todense())
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(a, ytr)
    return float(roc_auc_score(yte, m.decision_function(b)))


def jac(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a | b) else 0.0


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
    log(f"{X.shape[0]} balanced cells, {X.shape[1]} features")

    res = {"contrast": "SW480 bortezomib vs plate-matched DMSO",
           "ks": KS, "split_seeds": SPLIT_SEEDS, "arrangement_seeds": ARR_SEEDS, "n_passes": N_PASSES,
           "floor_at_3_passes": {"k60": 0.315, "k180": 0.386},
           "design": "split seed and DeepMapper arrangement seed are INDEPENDENT, "
                     "so the method's non-determinism can be separated from split "
                     "sensitivity. The old script tied them together.",
           "per_split": []}

    picks = {}   # (split, arm) -> {k: [genes]}
    for s in SPLIT_SEEDS:
        # Subsample to N_CELLS total FIRST, stratified, THEN split 60/40. This
        # mirrors tahoe_dm_compare.py exactly, so the k=60 numbers here are
        # comparable to the published ones. Splitting first and truncating
        # after (an earlier version of this script) hands DeepMapper 6,000
        # training cells instead of 3,600 and a 6,396-cell test set instead of
        # 2,400, which crashed captum with a CUDA illegal memory access, and
        # the truncation was not stratified either.
        idx = np.arange(len(y))
        if len(idx) > N_CELLS:
            idx, _ = train_test_split(idx, train_size=N_CELLS, stratify=y, random_state=s)
        itr, ite = train_test_split(idx, test_size=0.4, stratify=y[idx], random_state=s)
        Xtr, Xte, ytr, yte = X[itr], X[ite], y[itr], y[ite]
        if s == SPLIT_SEEDS[0]:
            log(f"per split: {len(itr)} train, {len(ite)} test cells")
        entry = {"split_seed": s, "auc": {}}

        au = mass_auc(Xtr, ytr)
        order = np.argsort(au)[::-1]
        picks[(s, "univ")] = {k: [str(g) for g in genes[order[:k]]] for k in KS}
        for k in KS:
            entry["auc"][f"univariate_k{k}"] = round(fit_score(Xtr, ytr, Xte, yte, order[:k]), 4)
        log(f"split {s} univariate: " + ", ".join(f"k{k} {entry['auc'][f'univariate_k{k}']:.4f}" for k in KS))

        dense = np.asarray(Xtr.todense(), dtype=np.float32)
        gi = {g: i for i, g in enumerate(genes)}
        for a in ARR_SEEDS:
            cfg = DeepMapperConfig(n_passes=N_PASSES, epochs=25, top_k=Xtr.shape[1],
                                   seed=a, backbone=BackboneSpec(kind="cnn"))
            f = dm_run(dense, ytr, cfg, feature_names=list(genes))
            top = [str(n) for n, _s, _m in f.ranking(max(KS))]
            picks[(s, f"dm{a}")] = {k: top[:k] for k in KS}
            for k in KS:
                cols = np.array([gi[g] for g in top[:k] if g in gi])
                entry["auc"][f"deepmapper{a}_k{k}"] = round(fit_score(Xtr, ytr, Xte, yte, cols), 4)
            log(f"split {s} DeepMapper arr {a}: " +
                ", ".join(f"k{k} {entry['auc'][f'deepmapper{a}_k{k}']:.4f}" for k in KS))
        res["per_split"].append(entry)

    # ---- the three Jaccard families ----
    fam = {k: {"within_deepmapper": [], "between_method": [], "within_univariate": []}
           for k in KS}
    for k in KS:
        for s in SPLIT_SEEDS:
            a, b = ARR_SEEDS
            fam[k]["within_deepmapper"].append(jac(picks[(s, f"dm{a}")][k],
                                                   picks[(s, f"dm{b}")][k]))
            for arr in ARR_SEEDS:
                fam[k]["between_method"].append(jac(picks[(s, "univ")][k],
                                                    picks[(s, f"dm{arr}")][k]))
        for s1, s2 in itertools.combinations(SPLIT_SEEDS, 2):
            fam[k]["within_univariate"].append(jac(picks[(s1, "univ")][k],
                                                   picks[(s2, "univ")][k]))

    det = int((np.asarray((X > 0).sum(axis=0)).ravel() >= 0.01 * X.shape[0]).sum())
    res["jaccard"] = {}
    for k in KS:
        res["jaccard"][k] = {n: round(float(np.mean(v)), 3) for n, v in fam[k].items()}
        res["jaccard"][k]["random_expectation"] = round(k / (2 * det - k), 4)
        res["jaccard"][k]["n_detected_genes"] = det
        d = res["jaccard"][k]
        res["jaccard"][k]["verdict"] = (
            "selectors disagree MORE than DeepMapper disagrees with itself"
            if d["between_method"] < d["within_deepmapper"] - 0.02 else
            "selectors agree as much as DeepMapper agrees with itself: no method "
            "difference beyond the method's own variance")
        log(f"k={k}: within-DM {d['within_deepmapper']:.3f} | between-method "
            f"{d['between_method']:.3f} | within-univ {d['within_univariate']:.3f} "
            f"| random {d['random_expectation']:.4f}")
        log(f"   -> {res['jaccard'][k]['verdict']}")

    json.dump(res, open(f"{OUTD}/results/tahoe_dm_vs_univariate_180_n30.json", "w"), indent=2)
    log("DM VS UNIVARIATE 180 COMPLETE")


if __name__ == "__main__":
    main()
