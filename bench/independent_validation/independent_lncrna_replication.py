"""Independent replication on GSE99254 (Guo 2018 NSCLC, SMART-seq2 full-length T cells).
Cell-type label = 3rd char of the Guo cell name (C=CD8, H=CD4 helper, R=Treg, Y=CD8-other).
Tests, with repeated-CV CI + permutation null: full genes vs RIBOSOMAL-only vs lncRNA-only.
If ribosomal-only separates these states on a different platform/cohort, the easy-catch replicates;
if lncRNA-only is above chance, lncRNAs carry state signal that 10x would miss."""
from __future__ import annotations
import gzip, json, os, re
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TPM = os.path.join(HERE, "data", "GSE99254_NSCLC.TCell.TPM.txt.gz")
RIBO = re.compile(r"^(RPL|RPS|MRPL|MRPS|RPLP|FAU)", re.I)
# heuristic lncRNA symbols (first pass; a GENCODE biotype map would refine it)
LNC = re.compile(r"^(LINC\d|LOC\d|SNHG\d|MIR\d+HG|.*-AS\d+|A[CLP]\d{6})$|^("
                 r"MALAT1|NEAT1|XIST|TSIX|KCNQ1OT1|MEG3|HOTAIR|GAS5|NORAD|FTX|TUG1|HOTTIP|H19)$", re.I)
TYPE = {"C": "CD8", "H": "CD4_helper", "R": "Treg", "Y": "CD8_other"}
PER = 400


def cv_and_null(X, y, n_perm=100, seed=0):
    from sklearn.linear_model import RidgeClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import cross_val_score, StratifiedKFold
    clf = lambda: make_pipeline(StandardScaler(), RidgeClassifier(alpha=10.0))
    real = cross_val_score(clf(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed)).mean()
    rng = np.random.default_rng(seed)
    null = np.array([cross_val_score(clf(), X, rng.permutation(y),
                                     cv=StratifiedKFold(5, shuffle=True, random_state=1000 + p)).mean()
                     for p in range(n_perm)])
    reps = [cross_val_score(clf(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=r)).mean()
            for r in range(10)]
    return {"acc": float(np.mean(reps)), "ci95": [float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))],
            "null_mean": float(null.mean()), "p_value": float((1 + (null >= real).sum()) / (1 + n_perm))}


def main():
    df = pd.read_csv(TPM, sep="\t")
    sym = df["symbol"].astype(str).to_numpy()
    cells = df.columns[2:]
    labels = np.array([TYPE.get(str(c)[2:3], None) for c in cells])
    keep = np.array([l is not None for l in labels])
    M = df.iloc[:, 2:].to_numpy(np.float32).T[keep]               # cells x genes
    y_str = labels[keep]
    # balance + subsample for speed
    rng = np.random.default_rng(0); idx = []
    for t in TYPE.values():
        ti = np.where(y_str == t)[0]
        idx += list(rng.choice(ti, min(PER, len(ti)), replace=False))
    idx = np.array(idx); X = np.log1p(M[idx]); y = pd.Categorical(y_str[idx]).codes
    ribo = np.array([bool(RIBO.match(g)) for g in sym])
    lnc = np.array([bool(LNC.match(g)) for g in sym])
    print(f"cells={len(y)} types={list(TYPE.values())} genes={X.shape[1]} | ribo={ribo.sum()} lncRNA~={lnc.sum()}", flush=True)
    res = {"n": int(len(y)), "n_ribo": int(ribo.sum()), "n_lnc": int(lnc.sum())}
    for tag, mask in [("full", np.ones(X.shape[1], bool)), ("ribosomal_only", ribo), ("lncRNA_only", lnc)]:
        r = cv_and_null(X[:, mask], y)
        res[tag] = r
        print(f"  {tag:14s} ({int(mask.sum()):5d} genes): acc={r['acc']:.3f} "
              f"CI{r['ci95'][0]:.2f}-{r['ci95'][1]:.2f} null={r['null_mean']:.3f} p={r['p_value']:.4f}", flush=True)
    json.dump(res, open(os.path.join(HERE, "gse99254_replication.json"), "w"), indent=2)
    print("DONE -> gse99254_replication.json", flush=True)


if __name__ == "__main__":
    main()
