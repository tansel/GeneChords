"""Does a fitted exhaustion chord beat the same genes scored the conventional way?

Beating the best single checkpoint marker is a low bar, and the field has used
multi-marker panels for years. The comparison a reader wants is against how such a
panel is normally read: an unweighted mean of z-scored marker genes, with no
fitting at all. That isolates what the fitting adds, because the gene set is
identical on both sides and only the scoring differs.

Two further arms make the comparison interpretable. A signed but unfitted score
uses the published direction of each marker and still does no fitting. And the
fitted chord is scored with folds grouped by patient, so no patient contributes to
both fitting and scoring, which the unfitted scores do not need.

Run: conda run -n deepmapper python bench/independent_validation/exhaustion_vs_conventional.py
Out: results/attribution_de/exhaustion_vs_conventional.json
"""
from __future__ import annotations
import json, os, re
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_predict, GroupKFold
from sklearn.metrics import roc_auc_score

ROOT = "/Users/tansel/Dev/Bloodbank/ECDAD-Meta/projects/deepmapper"
D = f"{ROOT}/bench/independent_validation/data"
OUT = "/Users/tansel/Dev/GeneChords/results/attribution_de"
os.makedirs(OUT, exist_ok=True)
EXH = ["PDCD1", "HAVCR2", "LAG3", "TIGIT", "CTLA4", "TOX", "ENTPD1", "LAYN"]
NAME = re.compile(r"^([NPT])T([CHRY])\d+")
COHORTS = [("NSCLC", "GSE99254_NSCLC.TCell.S12346.TPM.txt.gz"),
           ("HCC", "GSE98638_HCC.TCell.S5063.TPM.txt.gz")]


def auc(y, s):
    a = roc_auc_score(y, s); return max(a, 1 - a)


def main():
    res = {"genes": EXH, "note": "same gene set throughout; only the scoring differs"}
    print(f"{'cohort':8s} {'mean z':>8s} {'signed z':>9s} {'fitted chord':>13s} {'best single':>12s}")
    for name, fn in COHORTS:
        df = pd.read_csv(os.path.join(D, fn), sep="\t")
        sym = df["symbol"].astype(str).to_numpy()
        cells = list(df.columns[2:]); parsed = [NAME.match(c) for c in cells]
        keep, y, grp = [], [], []
        for i, (c, m) in enumerate(zip(cells, parsed)):
            if m and m.group(2) == "C" and m.group(1) in ("T", "P") and "-" in c:
                keep.append(i); y.append(1 if m.group(1) == "T" else 0)
                grp.append(c.rsplit("-", 1)[1])
        keep = np.array(keep); y = np.array(y); grp = np.array(grp)
        M = df.iloc[:, 2:].to_numpy(np.float32).T[keep]
        lib = M.sum(1, keepdims=True); lib[lib == 0] = 1
        X = np.log1p(M / lib * 1e6)
        idx = {g.upper(): i for i, g in enumerate(sym)}
        cols = np.array([idx[g] for g in EXH if g in idx])
        Z = (X[:, cols] - X[:, cols].mean(0)) / np.where(X[:, cols].std(0) == 0, 1, X[:, cols].std(0))

        mean_z = auc(y, Z.mean(1))
        direction = np.sign(X[y == 1][:, cols].mean(0) - X[y == 0][:, cols].mean(0))
        signed_z = auc(y, (Z * direction).mean(1))
        pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
        s = cross_val_predict(pipe, X[:, cols], y, groups=grp,
                              cv=GroupKFold(min(5, len(np.unique(grp)))),
                              method="decision_function")
        chord = float(roc_auc_score(y, s))
        singles = {g: round(auc(y, X[:, idx[g]]), 4) for g in EXH if g in idx}
        best = max(singles.values())
        res[name] = {"n_patients": int(len(set(grp))), "n_til": int((y == 1).sum()),
                     "n_blood": int((y == 0).sum()),
                     "conventional_mean_z": round(mean_z, 4),
                     "conventional_signed_z": round(signed_z, 4),
                     "fitted_chord_patient_cv": round(chord, 4),
                     "best_single_marker": round(best, 4),
                     "gain_over_signed_z": round(chord - signed_z, 4),
                     "per_gene_auc": singles}
        print(f"{name:8s} {mean_z:8.3f} {signed_z:9.3f} {chord:13.3f} {best:12.3f}")
    with open(f"{OUT}/exhaustion_vs_conventional.json", "w") as fh:
        json.dump(res, fh, indent=2)
    print(f"\nwrote {OUT}/exhaustion_vs_conventional.json")


if __name__ == "__main__":
    main()
