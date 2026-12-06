"""lncRNA hunt on GSE99254 (full-length SMART-seq2 T cells): which specific lncRNAs mark which T-cell
state, ranked by one-vs-rest AUC. Looking for a defensible, ideally under-characterised, state-specific
lncRNA (a 'novel catch') that full-length data captures and 10x would miss."""
from __future__ import annotations
import os, re
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
TPM = os.path.join(HERE, "data", "GSE99254_NSCLC.TCell.TPM.txt.gz")
LNC = re.compile(r"^(LINC\d|LOC\d|SNHG\d|MIR\d+HG|.*-AS\d+|A[CLP]\d{6})$|^("
                 r"MALAT1|NEAT1|XIST|TSIX|KCNQ1OT1|MEG3|HOTAIR|GAS5|NORAD|FTX|TUG1|HOTTIP|H19|"
                 r"FLICR|MIR155HG|MIR4435-2HG|ZFAS1|DLEU2|PVT1|GAS5|CRNDE)$", re.I)
TYPE = {"C": "CD8", "H": "CD4_helper", "R": "Treg", "Y": "CD8_other"}
# canonical / well-known lncRNAs, to flag novelty
KNOWN = {"MALAT1","NEAT1","XIST","MEG3","GAS5","NORAD","PVT1","SNHG1","SNHG5","TUG1","ZFAS1","HOTAIR",
         "KCNQ1OT1","MIR155HG","DLEU2","CRNDE","FTX"}


def main():
    df = pd.read_csv(TPM, sep="\t")
    sym = df["symbol"].astype(str).to_numpy()
    cells = df.columns[2:]
    labels = np.array([TYPE.get(str(c)[2:3], None) for c in cells])
    keep = np.array([l is not None for l in labels])
    M = df.iloc[:, 2:].to_numpy(np.float32).T[keep]
    y = labels[keep]
    lib = M.sum(1, keepdims=True); lib[lib == 0] = 1
    X = np.log1p(M / lib * 1e6)
    is_lnc = np.array([bool(LNC.match(g)) for g in sym])
    # restrict to lncRNAs detected in >=5% of cells (real expression)
    det = (M > 0).mean(0)
    use = is_lnc & (det >= 0.05)
    Xl = X[:, use]; gl = sym[use]
    print(f"cells={len(y)} | lncRNAs tested (detected>=5%)={use.sum()}", flush=True)
    print("type counts:", {t: int((y == t).sum()) for t in TYPE.values()}, flush=True)

    rows = []
    for j, g in enumerate(gl):
        for t in TYPE.values():
            yb = (y == t).astype(int)
            try:
                auc = roc_auc_score(yb, Xl[:, j])
            except ValueError:
                auc = 0.5
            rows.append((g, t, float(auc), float(abs(auc - 0.5))))
    R = pd.DataFrame(rows, columns=["lncRNA", "marks", "auc", "effect"])
    R["known"] = R["lncRNA"].str.upper().isin(KNOWN)
    R = R.sort_values("effect", ascending=False)
    R.to_csv(os.path.join(HERE, "lncrna_hunt_all.csv"), index=False)

    print("\n=== top state-marking lncRNAs (AUC, one-vs-rest) ===")
    print(R.head(25).to_string(index=False))
    print("\n=== top per type ===")
    for t in TYPE.values():
        top = R[R.marks == t].head(5)
        print(f"\n[{t}]")
        print(top[["lncRNA", "auc", "known"]].to_string(index=False))
    nov = R[(R.effect > 0.15) & (~R.known)].drop_duplicates("lncRNA")
    print(f"\n=== strong (|AUC-0.5|>0.15) and NOT canonical: {len(nov)} candidates ===")
    print(nov.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
