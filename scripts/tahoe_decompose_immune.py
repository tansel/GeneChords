"""Decomposition of the three immune-drug chords on SW480.

Same protocol as the bortezomib and adagrasib decompositions, with the
comparator that matters here: a CURATED PATHWAY PANEL per drug. Adagrasib
showed a curated MAPK panel matching the fitted chord on the allele task;
this asks whether that holds where the canonical markers are barely
detectable at single-cell depth (FKBP5 10%, GILZ 2% of treated cells).

Per drug: full-60, disjoint rank bands, size-matched random draw, the
curated panel, and the curated panel's per-gene detection rate, which is
the mechanism behind whatever the panel scores.

Run: ~/miniconda3/envs/tahoe/bin/python tahoe_decompose_immune.py
Out: results/tahoe_immune_decomposition.json
"""
from __future__ import annotations
import json, os, time
import numpy as np
from scipy import sparse
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

OUTD = "/media/tansel/PHEAVEN2/GeneChords"
CACHE = f"{OUTD}/cache/CVCL_0546_immune"
CACHE2 = f"{OUTD}/cache/CVCL_0546_bortezomib_v2"
DRUGS = {"Dexamethasone": "dexamethasone",
         "Fedratinib (hydrochloride hydrate)": "fedratinib",
         "Tofacitinib": "tofacitinib"}
# canonical, textbook target sets - chosen before seeing any result
GR_PANEL = ["FKBP5", "TSC22D3", "PER1", "DDIT4", "ZBTB16", "KLF13", "SGK1",
            "TXNIP", "CEBPD", "IRS2", "GLUL", "ANGPTL4"]
JAKSTAT_PANEL = ["SOCS1", "SOCS3", "CISH", "PIM1", "MYC", "BCL2L1", "STAT1",
                 "STAT3", "IRF1", "OSMR", "IL6ST", "JAK2"]
PANELS = {"dexamethasone": ("GR targets", GR_PANEL),
          "fedratinib": ("JAK/STAT targets", JAKSTAT_PANEL),
          "tofacitinib": ("JAK/STAT targets", JAKSTAT_PANEL)}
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
    aucs = np.zeros(Xtr.shape[1])
    for lo in range(0, Xtr.shape[1], 3000):
        block = np.asarray(Xtr[:, lo:lo + 3000].todense())
        r = np.apply_along_axis(rankdata, 0, block)
        u = r[ytr == 1].sum(axis=0) - n1 * (n1 + 1) / 2
        aucs[lo:lo + 3000] = np.maximum(u / (n1 * n0), 1 - u / (n1 * n0))
    return aucs


def fit_auc(Xtr, ytr, Xte, yte, cols):
    if len(cols) == 0:
        return None
    a = np.asarray(Xtr[:, cols].todense())
    b = np.asarray(Xte[:, cols].todense())
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0)).fit(a, ytr)
    return float(roc_auc_score(yte, clf.decision_function(b)))


def main():
    zm = np.load(f"{CACHE}_meta.npz", allow_pickle=True)
    Xd = sparse.load_npz(f"{CACHE}_X.npz")
    drug_of, dplates, genes = zm["drug"], zm["plates"], zm["genes"].astype(str)
    gi = {g: i for i, g in enumerate(genes)}
    z2 = np.load(f"{CACHE2}_meta.npz", allow_pickle=True)
    X2 = sparse.load_npz(f"{CACHE2}_X.npz")
    ctrl = z2["y"] == 0
    Xc, cplates = X2[ctrl], z2["plates"][ctrl]
    mito = np.array([g.startswith("MT-") for g in genes])
    rng = np.random.default_rng(0)

    res = {"line": "SW480", "seeds": SEEDS,
           "question": "is the immune-drug response redundant, and does a curated "
                       "pathway panel reproduce it as it did for adagrasib?",
           "drugs": {}}
    for full, short in DRUGS.items():
        m = drug_of == full
        Xp, pp = Xd[np.where(m)[0]], dplates[m]
        keep = []
        for p in np.unique(pp):
            cand = np.where(cplates == p)[0]
            if len(cand):
                keep.append(rng.choice(cand, min(int((pp == p).sum()), len(cand)), replace=False))
        Xb = normalize(sparse.vstack([Xp, Xc[np.concatenate(keep)]]).tocsr())
        y = np.concatenate([np.ones(Xp.shape[0], np.int8),
                            np.zeros(Xb.shape[0] - Xp.shape[0], np.int8)])
        sel = rng.permutation(len(y)); Xb, y = Xb[sel], y[sel]
        det_all = np.asarray((Xb > 0).mean(axis=0)).ravel()
        detected = np.where(det_all >= 0.01)[0]
        pname, panel = PANELS[short]
        pcols = np.array([gi[g] for g in panel if g in gi])
        det_treated = {g: round(float(np.asarray((Xb[y == 1][:, gi[g]] > 0).mean())), 4)
                       for g in panel if g in gi}
        log(f"{short}: {Xb.shape[0]} cells | curated {pname}: {len(pcols)}/{len(panel)} genes present")

        acc = {}
        for s in SEEDS:
            itr, ite = train_test_split(np.arange(len(y)), test_size=0.4, stratify=y, random_state=s)
            Xtr, Xte, ytr, yte = Xb[itr], Xb[ite], y[itr], y[ite]
            order = np.argsort(mass_auc(Xtr, ytr))[::-1]
            nomito = np.array([c for c in order[:200] if not mito[c]])[:60]
            sets = {"full_60": order[:60], "rank_1_20": order[:20], "rank_21_40": order[20:40],
                    "rank_41_60": order[40:60], "rank_61_120": order[60:120],
                    "rank_121_300": order[120:300], "rank_301_600": order[300:600],
                    "no_mito_60": nomito,
                    "random_60": rng.choice(detected, 60, replace=False),
                    "curated_panel": pcols}
            for k, cols in sets.items():
                v = fit_auc(Xtr, ytr, Xte, yte, cols)
                if v is not None:
                    acc.setdefault(k, {"vals": [], "n": len(cols)})["vals"].append(v)
        entry = {"n_cells": int(len(y)), "curated_panel_name": pname,
                 "curated_panel_detection_in_treated_cells": det_treated,
                 "sets": {k: {"n_genes": d["n"], "auc": round(float(np.mean(d["vals"])), 4)}
                          for k, d in acc.items()}}
        res["drugs"][short] = entry
        line = " | ".join(f"{k} {d['auc']:.3f}" for k, d in entry["sets"].items())
        log(f"  {line}")
    json.dump(res, open(f"{OUTD}/results/tahoe_immune_decomposition.json", "w"), indent=2)
    log("IMMUNE DECOMPOSITION COMPLETE")


if __name__ == "__main__":
    main()
