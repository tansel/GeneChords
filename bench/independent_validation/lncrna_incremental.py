"""Do lncRNAs add information that coding genes do not already carry?

The abundance-matched control showed that 209 lncRNAs separate T cell states
slightly worse than 209 abundance-matched coding genes, which kills the claim that
lncRNAs are a privileged layer. It does not answer the question the biology
actually motivates: given the coding transcriptome, do non-coding features add
anything on top?

That is an incremental test, and it needs its own control. Adding any 209 features
to a model can help simply because the model gets wider, so the comparison is
coding + lncRNA against coding + the same number of further coding genes matched
to the lncRNAs on expression. If the first beats the second, lncRNAs carry
information the coding layer does not.

Run: conda run -n deepmapper python bench/independent_validation/lncrna_incremental.py
Out: results/attribution_de/lncrna_incremental.json
"""
from __future__ import annotations
import json, os, re
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score

ROOT = "/Users/tansel/Dev/Bloodbank/ECDAD-Meta/projects/deepmapper"
D = f"{ROOT}/bench/independent_validation/data"
OUT = "/Users/tansel/Dev/GeneChords/results/attribution_de"
os.makedirs(OUT, exist_ok=True)
N_NULL = int(os.environ.get("N_NULL", 20))
N_CODING = int(os.environ.get("N_CODING", 1000))   # the coding baseline, by variance
LNC = re.compile(r"^(LINC\d|LOC\d|SNHG\d|MIR\d+HG|.*-AS\d+|A[CLP]\d{6})$|^("
                 r"MALAT1|NEAT1|XIST|TSIX|KCNQ1OT1|MEG3|HOTAIR|GAS5|NORAD|FTX|TUG1|HOTTIP|H19|"
                 r"FLICR|MIR155HG|MIR4435-2HG|ZFAS1|DLEU2|PVT1|SNHG1|SNHG5|CRNDE)$", re.I)
TYPE = {"C": "CD8", "H": "CD4_helper", "R": "Treg", "Y": "CD8_other"}
NSCLC = "GSE99254_NSCLC.TCell.S12346.TPM.txt.gz"


def cv_auc(X, y, seed=0):
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0))
    s = cross_val_predict(pipe, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                          method="decision_function")
    return float(roc_auc_score(y, s))


def matched_draw(target_mask, me, eligible, rng, n_bins=20):
    q = np.quantile(me[eligible], np.linspace(0, 1, n_bins + 1)); q[-1] += 1e-9
    bins = np.digitize(me, q[1:-1])
    per = np.bincount(bins[target_mask], minlength=n_bins)
    out = []
    for b, k in enumerate(per):
        if not k: continue
        cand = np.where(eligible & ~target_mask & (bins == b))[0]
        if len(cand): out.append(rng.choice(cand, min(k, len(cand)), replace=False))
    return np.concatenate(out) if out else np.array([], int)


def main():
    df = pd.read_csv(os.path.join(D, NSCLC), sep="\t")
    sym = df["symbol"].astype(str).to_numpy()
    cells = df.columns[2:]
    labels = np.array([TYPE.get(str(c)[2:3], None) for c in cells])
    keep = labels != None
    M = df.iloc[:, 2:].to_numpy(np.float32).T[keep]; y_all = labels[keep]
    lib = M.sum(1, keepdims=True); lib[lib == 0] = 1
    X = np.log1p(M / lib * 1e6)
    det = (M > 0).mean(0); me = X.mean(0); var = X.var(0)
    is_lnc = np.array([bool(LNC.match(g)) for g in sym]) & (det >= 0.05)
    eligible = det >= 0.05
    is_coding = eligible & ~is_lnc
    # coding baseline: the most variable coding genes, which is what a standard
    # pipeline would keep, so the test asks what lncRNAs add to normal practice
    coding_base = np.argsort(np.where(is_coding, -var, np.inf))[:N_CODING]
    base_mask = np.zeros(len(sym), bool); base_mask[coding_base] = True
    remaining_coding = is_coding & ~base_mask
    print(f"cells={len(y_all)}  lncRNA={int(is_lnc.sum())}  "
          f"coding baseline={len(coding_base)} (most variable)", flush=True)

    res = {"n_lncRNA": int(is_lnc.sum()), "n_coding_baseline": int(len(coding_base)),
           "n_nulls": N_NULL, "states": {}}
    print(f"\n{'state':12s} {'coding':>8s} {'+lncRNA':>9s} {'+matched coding':>16s} {'advantage':>10s} {'p':>6s}")
    for st in ["Treg", "CD8", "CD4_helper"]:
        yb = (y_all == st).astype(int)
        if yb.sum() < 20: continue
        base = cv_auc(X[:, coding_base], yb)
        withl = cv_auc(X[:, np.r_[coding_base, np.where(is_lnc)[0]]], yb)
        nulls = []
        for k in range(N_NULL):
            extra = matched_draw(is_lnc, me, remaining_coding, np.random.default_rng(300 + k))
            if len(extra) == 0: continue
            nulls.append(cv_auc(X[:, np.r_[coding_base, extra]], yb))
        nulls = np.array(nulls)
        adv = withl - nulls.mean()
        p = (1 + (nulls >= withl).sum()) / (1 + len(nulls))
        res["states"][st] = {
            "coding_only": round(base, 4), "coding_plus_lncRNA": round(withl, 4),
            "coding_plus_matched_coding_mean": round(float(nulls.mean()), 4),
            "matched_sd": round(float(nulls.std()), 4),
            "matched_max": round(float(nulls.max()), 4),
            "advantage_over_matched": round(float(adv), 4), "p_value": round(float(p), 4),
            "gain_over_coding_only": round(withl - base, 4)}
        print(f"{st:12s} {base:8.3f} {withl:9.3f} {nulls.mean():16.3f} {adv:+10.3f} {p:6.3f}")
    with open(f"{OUT}/lncrna_incremental.json", "w") as fh:
        json.dump(res, fh, indent=2)
    print(f"\nwrote {OUT}/lncrna_incremental.json")


if __name__ == "__main__":
    main()
