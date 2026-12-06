"""Maximise separation with an INTERPRETABLE gene set.

The minimisation runs answered "how few genes", and the answer was often a
mitochondrial rRNA. This asks the question the other way round: what is the
best separation obtainable from a set a biologist would accept, and what
does that constraint cost?

Candidate pool excludes, before any ranking:
  - mitochondrial transcripts (MT-)     QC covariate, tracks handling
  - unnamed ENSG/LINC-less loci         uninterpretable in a report
  - 7SK and other named ncRNA scaffolds kept ONLY if named (NEAT1, MALAT1
    are real biology in our T-cell work, so they stay, flagged)

Budget is generous (30 genes) because the goal is separation, not brevity.
Reports: unconstrained full-60 (reference), the constrained greedy curve,
and the constrained set's members.

Run: ~/miniconda3/envs/tahoe/bin/python tahoe_meaningful_set.py
Out: results/tahoe_meaningful_set.json
"""
from __future__ import annotations
import json, os, re, time
import numpy as np
from scipy import sparse
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

OUTD = "/media/tansel/PHEAVEN2/GeneChords"
V2 = f"{OUTD}/cache/CVCL_0546_bortezomib_v2"
IMM = f"{OUTD}/cache/CVCL_0546_immune"
ADIR = f"{OUTD}/cache/adagrasib"
BUDGET = 30
SEEDS = [0, 1, 2]
UNNAMED = re.compile(r"^(ENSG\d|AC\d{6}|AL\d{6}|AP\d{6}|LINC\d|Z\d{5}|CT[AD]-)", re.I)
t0 = time.time()


def log(m):
    print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)


def interpretable(genes):
    ok = ~np.char.startswith(genes, "MT-")
    ok &= np.array([not bool(UNNAMED.match(g)) for g in genes])
    ok &= np.array([g not in {"7SK", "RN7SK", "RMRP", "RPPH1"} for g in genes])
    return ok


def normalize(X):
    c = np.asarray(X.sum(axis=1)).ravel(); c[c == 0] = 1
    Xn = sparse.diags(1e4 / c) @ X
    Xn.data = np.log1p(Xn.data)
    return Xn.tocsr()


def mass_auc(Xtr, ytr):
    n1 = int(ytr.sum()); n0 = len(ytr) - n1
    a = np.zeros(Xtr.shape[1])
    for lo in range(0, Xtr.shape[1], 3000):
        b = np.asarray(Xtr[:, lo:lo + 3000].todense())
        r = np.apply_along_axis(rankdata, 0, b)
        u = r[ytr == 1].sum(axis=0) - n1 * (n1 + 1) / 2
        a[lo:lo + 3000] = np.maximum(u / (n1 * n0), 1 - u / (n1 * n0))
    return a


def fit_auc(Xtr, ytr, Xte, yte, cols):
    if len(cols) == 0:
        return None
    a = np.asarray(Xtr[:, cols].todense()); b = np.asarray(Xte[:, cols].todense())
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0)).fit(a, ytr)
    return float(roc_auc_score(yte, clf.decision_function(b)))


def run(name, Xb, yb, genes, keep, res):
    entry = {"contrast": name, "curve": {}, "members": None}
    fulls, cons = [], []
    for s in SEEDS:
        itr, ite = train_test_split(np.arange(len(yb)), test_size=0.4, stratify=yb, random_state=s)
        Xtr, Xte, ytr, yte = Xb[itr], Xb[ite], yb[itr], yb[ite]
        au = mass_auc(Xtr, ytr)
        unconstrained = np.argsort(au)[::-1][:60]
        fulls.append(fit_auc(Xtr, ytr, Xte, yte, unconstrained))
        ok = np.where(keep)[0]
        cand = ok[np.argsort(au[ok])[::-1][:150]]
        i2, i3 = train_test_split(np.arange(len(ytr)), test_size=0.35, stratify=ytr, random_state=s)
        Xa, ya, Xv, yv = Xtr[i2], ytr[i2], Xtr[i3], ytr[i3]
        chosen = []
        for _ in range(BUDGET):
            best, bv = None, -np.inf
            for c in cand:
                if c in chosen:
                    continue
                v = fit_auc(Xa, ya, Xv, yv, np.array(chosen + [c]))
                if v > bv:
                    best, bv = c, v
            chosen.append(best)
        for k in (5, 10, 20, 30):
            entry["curve"].setdefault(k, []).append(fit_auc(Xtr, ytr, Xte, yte, np.array(chosen[:k])))
        cons.append(entry["curve"][BUDGET][-1])
        if s == 0:
            entry["members"] = [str(genes[c]) for c in chosen]
    entry["unconstrained_full_60"] = round(float(np.mean(fulls)), 4)
    entry["curve"] = {k: round(float(np.mean(v)), 4) for k, v in entry["curve"].items()}
    entry["cost_of_interpretability"] = round(entry["unconstrained_full_60"] - entry["curve"][BUDGET], 4)
    res["contrasts"].append(entry)
    log(f"{name}: unconstrained-60 {entry['unconstrained_full_60']:.3f} | "
        f"interpretable-30 {entry['curve'][BUDGET]:.3f} "
        f"(cost {entry['cost_of_interpretability']:+.3f}) | curve {entry['curve']}")
    log(f"   members: {entry['members'][:12]}")


def main():
    genes = np.load(f"{ADIR}/genes.npy", allow_pickle=True).astype(str)
    keep = interpretable(genes)
    log(f"interpretable pool: {int(keep.sum())} of {len(genes)} genes")
    res = {"budget": BUDGET, "seeds": SEEDS,
           "question": "best separation from a set a biologist would accept",
           "pool_rule": "no MT-, no unnamed ENSG/AC/AL/LINC loci, no ncRNA scaffolds",
           "contrasts": []}
    z2 = np.load(f"{V2}_meta.npz", allow_pickle=True)
    Xall = sparse.load_npz(f"{V2}_X.npz")
    rng = np.random.default_rng(0)
    pos = np.where(z2["y"] == 1)[0]
    kp = [pos]
    for p in np.unique(z2["plates"][pos]):
        c = np.where((z2["y"] == 0) & (z2["plates"] == p))[0]
        if len(c):
            kp.append(rng.choice(c, min(int((z2["plates"][pos] == p).sum()), len(c)), replace=False))
    sel = rng.permutation(np.concatenate(kp))
    run("bortezomib (SW480)", normalize(Xall[sel]), z2["y"][sel], genes, keep, res)

    zm = np.load(f"{IMM}_meta.npz", allow_pickle=True)
    Xd = sparse.load_npz(f"{IMM}_X.npz")
    ctrl = z2["y"] == 0
    Xc, cpl = Xall[ctrl], z2["plates"][ctrl]
    for full, short in [("Dexamethasone", "dexamethasone"), ("Tofacitinib", "tofacitinib")]:
        m = zm["drug"] == full
        Xp, pp = Xd[np.where(m)[0]], zm["plates"][m]
        kp = []
        for p in np.unique(pp):
            c = np.where(cpl == p)[0]
            if len(c):
                kp.append(rng.choice(c, min(int((pp == p).sum()), len(c)), replace=False))
        Xk = normalize(sparse.vstack([Xp, Xc[np.concatenate(kp)]]).tocsr())
        yk = np.concatenate([np.ones(Xp.shape[0], np.int8),
                             np.zeros(Xk.shape[0] - Xp.shape[0], np.int8)])
        s2 = rng.permutation(len(yk))
        run(f"{short} (SW480)", Xk[s2], yk[s2], genes, keep, res)
    json.dump(res, open(f"{OUTD}/results/tahoe_meaningful_set.json", "w"), indent=2)
    log("MEANINGFUL SET COMPLETE")


if __name__ == "__main__":
    main()
