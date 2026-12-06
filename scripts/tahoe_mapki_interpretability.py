"""What does the MAPKi chord cost to make interpretable, and does that predict its failure?

The melanoma chord failed to move in patient tissue (GSE61992, GSE50509). Its
top members are 7SK, EGR1, NEAT1, HSPA5, TMEM158, ZFPM2-AS1, SERPINE2, one
unnamed ENSG locus: one MAPK output among a majority of capture and stress
features. That is the signature the interpretability cost is meant to detect.

Measured already, on other contrasts:
  bortezomib     0.978 -> 0.943   cost 0.036   (mechanism-specific, transfers)
  tofacitinib    0.976 -> 0.839   cost 0.137
  dexamethasone  0.853 -> 0.722   cost 0.132   (failed in patient tissue)

The claim under test: a chord whose separation collapses when uninterpretable
features are removed is carrying assay artefact, and will not travel to tissue.
If the MAPKi cost lands near dexamethasone rather than near bortezomib, the
diagnostic would have predicted this failure BEFORE the cohorts were run.

Run: ~/miniconda3/envs/tahoe/bin/python tahoe_mapki_interpretability.py
Out: results/tahoe_mapki_interpretability.json
"""
from __future__ import annotations
import json, re, time
import numpy as np
from scipy import sparse
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

OUTD = "/media/tansel/PHEAVEN2/GeneChords"
CDIR = f"{OUTD}/cache/melanoma_mapki"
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


def main():
    genes = np.load(f"{CDIR}/genes.npy", allow_pickle=True).astype(str)
    z = np.load(f"{CDIR}/meta.npz", allow_pickle=True)
    y = z["y"].astype(np.int8)
    X = normalize(sparse.load_npz(f"{CDIR}/X.npz"))
    keep = interpretable(genes)
    log(f"{X.shape[0]} cells, {int(y.sum())} MAPKi-treated | "
        f"interpretable pool {int(keep.sum())} of {len(genes)}")

    entry = {"contrast": "dabrafenib/trametinib (C32 + RPMI-7951)",
             "budget": BUDGET, "seeds": SEEDS, "curve": {}, "members": None}
    fulls = []
    for s in SEEDS:
        itr, ite = train_test_split(np.arange(len(y)), test_size=0.4, stratify=y, random_state=s)
        Xtr, Xte, ytr, yte = X[itr], X[ite], y[itr], y[ite]
        au = mass_auc(Xtr, ytr)
        fulls.append(fit_auc(Xtr, ytr, Xte, yte, np.argsort(au)[::-1][:60]))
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
        if s == 0:
            entry["members"] = [str(genes[c]) for c in chosen]
        log(f"seed {s} done")

    entry["unconstrained_full_60"] = round(float(np.mean(fulls)), 4)
    entry["curve"] = {k: round(float(np.mean(v)), 4) for k, v in entry["curve"].items()}
    entry["cost_of_interpretability"] = round(
        entry["unconstrained_full_60"] - entry["curve"][BUDGET], 4)
    entry["reference_costs"] = {"bortezomib": 0.036, "tofacitinib": 0.137, "dexamethasone": 0.132}
    entry["patient_tissue_outcome"] = ("null in GSE61992 (n=9 paired Pre->Prog) and "
                                       "GSE50509 (n=21), measured before this cost was computed")
    log(f"unconstrained-60 {entry['unconstrained_full_60']:.3f} | "
        f"interpretable-30 {entry['curve'][BUDGET]:.3f} "
        f"(cost {entry['cost_of_interpretability']:+.3f}) | curve {entry['curve']}")
    log(f"   members: {entry['members'][:12]}")
    json.dump(entry, open(f"{OUTD}/results/tahoe_mapki_interpretability.json", "w"), indent=2)
    log("MAPKI INTERPRETABILITY COMPLETE")


if __name__ == "__main__":
    main()
