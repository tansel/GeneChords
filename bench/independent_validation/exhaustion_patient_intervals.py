"""T-B13: patient-level intervals and a paired per-patient comparison for the exhaustion panel.

Same cohorts, cells, labels and panel as exhaustion_til_vs_blood.py (tumour-infiltrating against blood
CD8+ T cells, NSCLC GSE99254 and HCC GSE98638, eight canonical exhaustion genes fixed in advance). Three
readings of the panel: the fitted logistic regression scored with patients grouped in the folds, the
unweighted mean of the eight log-CPM values (every member rising, nothing fitted), and PDCD1 alone.
Intervals: 1,000 bootstrap draws of patients with replacement, the reading recomputed on the drawn
cells each time (the fitted reading refitted with its grouped folds). Paired comparison: for every
patient with cells in both compartments, the within-patient AUC of the unweighted panel mean and of
PDCD1, and a two-sided sign test on the paired differences.

Run: /opt/anaconda3/envs/deepmapper/bin/python bench/independent_validation/exhaustion_patient_intervals.py
Out: results/attribution_de/exhaustion_patient_intervals.json
"""
from __future__ import annotations
import json, os, re, time
import numpy as np, pandas as pd
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_predict, GroupKFold
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "..", "..", "results", "attribution_de", "exhaustion_patient_intervals.json")
NAME = re.compile(r"^([NPT])T([CHRY])(\d+)")
EXH = ["PDCD1", "HAVCR2", "LAG3", "TIGIT", "CTLA4", "TOX", "ENTPD1", "LAYN"]
COHORTS = [("NSCLC", "GSE99254_NSCLC.TCell.TPM.txt.gz"), ("HCC", "GSE98638_HCC.TCell.S5063.TPM.txt.gz")]
N_BOOT = 1000
t0 = time.time()


def fitted_auc(X, y, groups):
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    n_splits = min(5, len(np.unique(groups)))
    if n_splits < 2 or y.min() == y.max():
        return float("nan")
    s = cross_val_predict(pipe, X, y, groups=groups, cv=GroupKFold(n_splits), method="decision_function")
    return float(roc_auc_score(y, s))


def main():
    res = {"panel": EXH, "n_boot": N_BOOT, "cohorts": {}}
    for name, fn in COHORTS:
        df = pd.read_csv(os.path.join(D, fn), sep="\t")
        sym = df["symbol"].astype(str).to_numpy(); cells = list(df.columns[2:])
        keep, y, grp = [], [], []
        for i, c in enumerate(cells):
            m = NAME.match(c)
            if m and m.group(2) == "C" and m.group(1) in ("T", "P") and "-" in c:
                keep.append(i); y.append(1 if m.group(1) == "T" else 0); grp.append(c.rsplit("-", 1)[1])
        keep = np.array(keep); y = np.array(y); grp = np.array(grp)
        M = df.iloc[:, 2:].to_numpy(np.float32).T[keep]
        lib = M.sum(1, keepdims=True); lib[lib == 0] = 1
        X = np.log1p(M / lib * 1e6)
        idx = {g.upper(): i for i, g in enumerate(sym)}
        ex = [idx[g] for g in EXH if g in idx]
        Xp = X[:, ex]; pd1 = X[:, idx["PDCD1"]]
        unw = Xp.mean(1)
        point = {"fitted_panel_patient_cv": fitted_auc(Xp, y, grp), "unweighted_panel_mean": float(roc_auc_score(y, unw)),
                 "pdcd1_alone": float(roc_auc_score(y, pd1))}
        log = lambda m: print(f"[{time.time()-t0:5.0f}s] {name}: {m}", flush=True)
        log(f"{len(y)} cells, {len(np.unique(grp))} patients; point {point}")
        pats = np.unique(grp); cells_of = {p: np.where(grp == p)[0] for p in pats}
        rng = np.random.default_rng(0)
        boot = {k: [] for k in point}
        for b in range(N_BOOT):
            draw = rng.choice(pats, len(pats), replace=True)
            ix = np.concatenate([cells_of[p] for p in draw])
            g2 = np.concatenate([np.full(len(cells_of[p]), f"{p}#{j}") for j, p in enumerate(draw)])
            yb = y[ix]
            if yb.min() == yb.max():
                continue
            boot["unweighted_panel_mean"].append(roc_auc_score(yb, unw[ix]))
            boot["pdcd1_alone"].append(roc_auc_score(yb, pd1[ix]))
            if b < 200:
                boot["fitted_panel_patient_cv"].append(fitted_auc(Xp[ix], yb, g2))
        ci = {k: [round(float(np.nanpercentile(v, 2.5)), 3), round(float(np.nanpercentile(v, 97.5)), 3), len(v)] for k, v in boot.items()}
        log(f"bootstrap 95% {ci}")
        per = []
        for p in pats:
            ix = cells_of[p]; yb = y[ix]
            if yb.min() == yb.max():
                continue
            per.append({"patient": str(p), "n_til": int(yb.sum()), "n_blood": int((1 - yb).sum()),
                        "unweighted_panel_auc": round(float(roc_auc_score(yb, unw[ix])), 3), "pdcd1_auc": round(float(roc_auc_score(yb, pd1[ix])), 3)})
        diffs = [r["unweighted_panel_auc"] - r["pdcd1_auc"] for r in per]
        n_pos = sum(d > 0 for d in diffs); n_nonzero = sum(d != 0 for d in diffs)
        sign_p = float(binomtest(n_pos, n_nonzero, 0.5).pvalue) if n_nonzero else float("nan")
        log(f"{len(per)} patients with both compartments; panel above PDCD1 in {n_pos} of {n_nonzero}; sign test p {sign_p:.3f}; "
            f"median per-patient panel {np.median([r['unweighted_panel_auc'] for r in per]):.3f}, PDCD1 {np.median([r['pdcd1_auc'] for r in per]):.3f}")
        res["cohorts"][name] = {"n_cells": int(len(y)), "n_til": int(y.sum()), "n_blood": int((1 - y).sum()), "n_patients": int(len(pats)),
                                "patients_with_both_compartments": [r["patient"] for r in per], "point": {k: round(v, 3) for k, v in point.items()},
                                "bootstrap_95_over_patients": ci, "per_patient": per,
                                "paired": {"n_patients": len(per), "panel_above_pdcd1": n_pos, "n_nonzero": n_nonzero, "sign_test_p_two_sided": round(sign_p, 4),
                                           "median_panel": round(float(np.median([r["unweighted_panel_auc"] for r in per])), 3),
                                           "median_pdcd1": round(float(np.median([r["pdcd1_auc"] for r in per])), 3),
                                           "median_difference": round(float(np.median(diffs)), 3)}}
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(OUT, "w"), indent=2); print("wrote", OUT)


if __name__ == "__main__":
    main()
