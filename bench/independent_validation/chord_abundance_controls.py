"""Abundance-matched nulls for the lncRNA chord and the exhaustion chord.

A referee's objection to any chord result: with thousands of features and a fitted
combination, separating two classes is nearly guaranteed, so a chord may show only
that a linear model can fit, not that the genes chosen mean anything. The ribosomal
claim already carries this control. These two did not.

For each chord we draw null gene sets of the same size, matched on mean expression
by sampling within twenty expression deciles from outside the target set, fit the
same model the same way, and compare. Matching on abundance matters because both
target sets are unusual: exhaustion markers are mid-to-low expressed, and lncRNAs
are low expressed as a class, so a uniform random draw would be an easier or harder
comparison for reasons unrelated to identity.

Splits are unchanged from the original analyses: five-fold for the lncRNA states,
grouped by patient for exhaustion so no patient appears on both sides.

Run: conda run -n deepmapper python bench/independent_validation/chord_abundance_controls.py
Out: results/attribution_de/chord_abundance_controls.json
"""
from __future__ import annotations
import json, os, re
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_predict, StratifiedKFold, GroupKFold
from sklearn.metrics import roc_auc_score

ROOT = "/Users/tansel/Dev/Bloodbank/ECDAD-Meta/projects/deepmapper"
D = f"{ROOT}/bench/independent_validation/data"
OUT = "/Users/tansel/Dev/GeneChords/results/attribution_de"
os.makedirs(OUT, exist_ok=True)
N_NULL = int(os.environ.get("N_NULL", 20))
N_BINS = 20

LNC = re.compile(r"^(LINC\d|LOC\d|SNHG\d|MIR\d+HG|.*-AS\d+|A[CLP]\d{6})$|^("
                 r"MALAT1|NEAT1|XIST|TSIX|KCNQ1OT1|MEG3|HOTAIR|GAS5|NORAD|FTX|TUG1|HOTTIP|H19|"
                 r"FLICR|MIR155HG|MIR4435-2HG|ZFAS1|DLEU2|PVT1|SNHG1|SNHG5|CRNDE)$", re.I)
TYPE = {"C": "CD8", "H": "CD4_helper", "R": "Treg", "Y": "CD8_other"}
EXH = ["PDCD1", "HAVCR2", "LAG3", "TIGIT", "CTLA4", "TOX", "ENTPD1", "LAYN"]
NAME = re.compile(r"^([NPT])T([CHRY])\d+")
NSCLC = "GSE99254_NSCLC.TCell.S12346.TPM.txt.gz"
HCC = "GSE98638_HCC.TCell.S5063.TPM.txt.gz"


def matched_draw(target_mask, mean_expr, eligible, rng, n_bins=N_BINS):
    """A null set the same size as the target, matched on expression decile."""
    q = np.quantile(mean_expr[eligible], np.linspace(0, 1, n_bins + 1)); q[-1] += 1e-9
    bins = np.digitize(mean_expr, q[1:-1])
    per = np.bincount(bins[target_mask], minlength=n_bins)
    out = []
    for b, k in enumerate(per):
        if not k:
            continue
        cand = np.where(eligible & ~target_mask & (bins == b))[0]
        if len(cand):
            out.append(rng.choice(cand, min(k, len(cand)), replace=False))
    return np.concatenate(out) if out else np.array([], int)


def cv_auc(X, y, groups=None, seed=0):
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    if groups is None:
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        s = cross_val_predict(pipe, X, y, cv=cv, method="decision_function")
    else:
        cv = GroupKFold(min(5, len(np.unique(groups))))
        s = cross_val_predict(pipe, X, y, groups=groups, cv=cv, method="decision_function")
    return float(roc_auc_score(y, s))


def load(fn):
    df = pd.read_csv(os.path.join(D, fn), sep="\t")
    return df["symbol"].astype(str).to_numpy(), df


def report(tag, target_auc, nulls, res, extra=None):
    nulls = np.array(nulls)
    p = (1 + (nulls >= target_auc).sum()) / (1 + len(nulls))
    r = {"chord_auc": round(target_auc, 4),
         "matched_null_mean": round(float(nulls.mean()), 4),
         "matched_null_sd": round(float(nulls.std()), 4),
         "matched_null_max": round(float(nulls.max()), 4),
         "n_nulls": int(len(nulls)),
         "advantage": round(target_auc - float(nulls.mean()), 4),
         "p_value": round(float(p), 4)}
    if extra: r.update(extra)
    res[tag] = r
    print(f"  {tag:26s} chord {target_auc:.3f} | matched null {nulls.mean():.3f} "
          f"(sd {nulls.std():.3f}, max {nulls.max():.3f}) | advantage "
          f"{target_auc-nulls.mean():+.3f} | p={p:.3f}", flush=True)


def main():
    res = {"n_nulls_per_test": N_NULL, "matching": "20 expression deciles, size matched"}

    # ---- lncRNA chord, GSE99254 ------------------------------------------
    print("lncRNA chord (GSE99254, SMART-seq2)", flush=True)
    sym, df = load(NSCLC)
    cells = df.columns[2:]
    labels = np.array([TYPE.get(str(c)[2:3], None) for c in cells])
    keep = labels != None
    M = df.iloc[:, 2:].to_numpy(np.float32).T[keep]; y_all = labels[keep]
    lib = M.sum(1, keepdims=True); lib[lib == 0] = 1
    X = np.log1p(M / lib * 1e6)
    det = (M > 0).mean(0); me = X.mean(0)
    is_lnc = np.array([bool(LNC.match(g)) for g in sym]) & (det >= 0.05)
    eligible = det >= 0.05
    print(f"  {int(is_lnc.sum())} lncRNAs, {int(eligible.sum())} genes detected >=5%", flush=True)
    res["lncRNA"] = {}
    for st in ["Treg", "CD8", "CD4_helper"]:
        yb = (y_all == st).astype(int)
        if yb.sum() < 20: continue
        t = cv_auc(X[:, is_lnc], yb)
        nulls = []
        for k in range(N_NULL):
            gi = matched_draw(is_lnc, me, eligible, np.random.default_rng(100 + k))
            nulls.append(cv_auc(X[:, gi], yb))
        report(st, t, nulls, res["lncRNA"],
               {"n_lncRNA": int(is_lnc.sum()), "n_pos": int(yb.sum())})

    # ---- exhaustion chord, two cohorts -----------------------------------
    print("\nexhaustion chord (patient-grouped CV)", flush=True)
    res["exhaustion"] = {}
    for name, fn in [("NSCLC", NSCLC), ("HCC", HCC)]:
        sym, df = load(fn)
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
        me = X.mean(0); det = (M > 0).mean(0); eligible = det >= 0.05
        idx = {g.upper(): i for i, g in enumerate(sym)}
        exh = np.array([idx[g] for g in EXH if g in idx])
        mask = np.zeros(len(sym), bool); mask[exh] = True
        t = cv_auc(X[:, exh], y, groups=grp)
        nulls = []
        for k in range(N_NULL):
            gi = matched_draw(mask, me, eligible, np.random.default_rng(200 + k))
            if len(gi) == 0: continue
            nulls.append(cv_auc(X[:, gi], y, groups=grp))
        report(name, t, nulls, res["exhaustion"],
               {"n_exhaustion_genes": int(len(exh)), "n_patients": int(len(set(grp))),
                "n_til": int((y == 1).sum()), "n_blood": int((y == 0).sum())})

    with open(f"{OUT}/chord_abundance_controls.json", "w") as fh:
        json.dump(res, fh, indent=2)
    print(f"\nwrote {OUT}/chord_abundance_controls.json")


if __name__ == "__main__":
    main()
