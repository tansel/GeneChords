"""Can the mouse ribosomal result be rescued, and is it the same gene set as the human one?

Three things the first matched-null run did not separate:

1. The mouse set was defined as ^(Rpl|Rps|Mrpl|Mrps|Rplp|Fau), which includes the
   mitoribosomal genes. The human analysis uses the RPL/RPS families only, so the
   cross-species claim was comparing two different sets. Here they are split.
2. Five null draws is a thin estimate of the null mean. This uses twenty.
3. The split was over cells, so cells from one animal sat on both sides. This adds
   a leave-animals-out split, which is the stricter test.

Run: conda run -n deepmapper python bench/mouse_ribo_rescue.py
Out: results/attribution_de/mouse_ribo_rescue.json
"""
from __future__ import annotations
import json, os, random, re
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_predict, StratifiedKFold, GroupKFold
from sklearn.metrics import roc_auc_score

D = "data/SCP490/"; OUT = "results/attribution_de"; os.makedirs(OUT, exist_ok=True)
SETS = {
    "cytoplasmic (Rpl/Rps/Rplp/Fau)": re.compile(r"^(Rpl|Rps|Rplp|Fau)", re.I),
    "mitoribosomal (Mrpl/Mrps)":      re.compile(r"^(Mrpl|Mrps)", re.I),
    "as published (both)":            re.compile(r"^(Rpl|Rps|Mrpl|Mrps|Rplp|Fau)", re.I),
}
PER_CLASS = int(os.environ.get("PER_CLASS", 500))
N_NULL = int(os.environ.get("N_NULL", 20))


def auc_cells(X, y, seed=0):
    p = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0))
    s = cross_val_predict(p, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                          method="decision_function")
    return float(roc_auc_score(y, s))


def auc_animals(X, y, g):
    k = len(set(g))
    if k < 3: return None
    p = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0))
    s = cross_val_predict(p, X, y, cv=GroupKFold(n_splits=min(5, k)), groups=g,
                          method="decision_function")
    return float(roc_auc_score(y, s))


def matched(target, me, elig, rng, n_bins=20):
    q = np.quantile(me[elig], np.linspace(0, 1, n_bins+1)); q[-1] += 1e-9
    b = np.digitize(me, q[1:-1]); per = np.bincount(b[target], minlength=n_bins)
    out = []
    for i, k in enumerate(per):
        if not k: continue
        c = np.where(elig & ~target & (b == i))[0]
        if len(c): out.append(rng.choice(c, min(k, len(c)), replace=False))
    return np.concatenate(out) if out else np.array([], int)


def main():
    random.seed(0)
    meta = {}
    with open(D + "Metadata.txt", encoding="latin-1") as fh:
        hdr = fh.readline().rstrip("\n").split("\t"); fh.readline()
        iB, iS, iM = hdr.index("Batch"), hdr.index("Subset"), hdr.index("Mouse")
        for ln in fh:
            f = ln.rstrip("\n").split("\t")
            if len(f) <= max(iB, iS, iM): continue
            s = f[iS]
            lab = 1 if s == "TEM" else (0 if s.startswith("Na") and "Isg" not in s else None)
            if lab is not None: meta[f[0]] = {"y": lab, "batch": f[iB], "mouse": f[iM]}
    cells = list(meta)
    n0 = [c for c in cells if meta[c]["y"] == 0]; n1 = [c for c in cells if meta[c]["y"] == 1]
    k = min(PER_CLASS, len(n0), len(n1))
    c0, c1 = random.sample(n0, k), random.sample(n1, k)
    allc = sorted(c0 + c1)
    print(f"reading {len(allc):,} cells, {k} per class", flush=True)
    df = pd.read_csv(D + "RawData1.csv", usecols=["GENE"] + allc, index_col="GENE")[allc]
    genes = df.index.to_numpy().astype(str)
    Xr = df.to_numpy(np.float32).T
    lib = Xr.sum(1, keepdims=True); lib[lib == 0] = 1
    Xn = np.log1p(Xr / lib * 1e4)
    pos = {c: i for i, c in enumerate(allc)}
    rows = [pos[c] for c in c0 + c1]
    y = np.r_[np.zeros(len(c0)), np.ones(len(c1))].astype(int)
    grp = np.array([meta[c]["mouse"] for c in c0 + c1])
    X = Xn[rows]
    det = (Xr[rows] > 0).mean(0) >= 0.05
    me = X.mean(0)
    print(f"{int(det.sum())} genes detected in >=5% of cells; {len(set(grp))} animals\n", flush=True)

    res = {"per_class": k, "n_nulls": N_NULL, "n_animals": len(set(grp)), "sets": {}}
    print(f"{'gene set':34s} {'n':>4s} {'ribo':>7s} {'null':>7s} {'adv':>8s} {'z':>6s} {'animal adv':>11s}")
    for name, rx in SETS.items():
        sel = np.array([bool(rx.match(g)) for g in genes]) & det
        if sel.sum() < 10: continue
        t = auc_cells(X[:, sel], y)
        nulls = np.array([auc_cells(X[:, matched(sel, me, det, np.random.default_rng(900+i))], y)
                          for i in range(N_NULL)])
        adv = t - nulls.mean()
        z = adv / nulls.std() if nulls.std() > 0 else float("nan")
        ta = auc_animals(X[:, sel], y, grp)
        na = [auc_animals(X[:, matched(sel, me, det, np.random.default_rng(900+i))], y, grp)
              for i in range(5)]
        na = [v for v in na if v is not None]
        adva = (ta - float(np.mean(na))) if (ta is not None and na) else None
        res["sets"][name] = {
            "n_genes": int(sel.sum()), "auc_cells_split": round(t, 4),
            "null_mean": round(float(nulls.mean()), 4), "null_sd": round(float(nulls.std()), 4),
            "advantage_cells_split": round(float(adv), 4), "z_over_null_sd": round(float(z), 2),
            "auc_animal_split": None if ta is None else round(ta, 4),
            "null_mean_animal_split": None if not na else round(float(np.mean(na)), 4),
            "advantage_animal_split": None if adva is None else round(float(adva), 4)}
        print(f"{name:34s} {int(sel.sum()):4d} {t:7.4f} {nulls.mean():7.4f} {adv:+8.4f} {z:6.2f} "
              f"{'n/a' if adva is None else f'{adva:+11.4f}'}", flush=True)
    with open(f"{OUT}/mouse_ribo_rescue.json", "w") as fh:
        json.dump(res, fh, indent=2)
    print(f"\nwrote {OUT}/mouse_ribo_rescue.json")


if __name__ == "__main__":
    main()
