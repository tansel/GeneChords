"""Ribosomal sufficiency against an abundance-matched null, in the mouse.

The 0.008 margin over a matched null was measured on the sorted human data, where
each population is its own sequencing library, so label and library coincide. The
mouse data of Elyahu (2019) has naive and effector-memory cells in the same batches
and the same animals, so the comparison can be made where batch cannot explain it.

Fits the ribosomal set and a size- and abundance-matched null drawn from
non-ribosomal genes, inside a single batch and pooled, five nulls each.

Run: conda run -n deepmapper python bench/mouse_ribo_matched.py
Out: results/attribution_de/mouse_ribo_matched.json
"""
from __future__ import annotations
import json, os, random, re
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score

D = "data/SCP490/"; OUT = "results/attribution_de"; os.makedirs(OUT, exist_ok=True)
RIBO = re.compile(r"^(Rpl|Rps|Mrpl|Mrps|Rplp|Fau)", re.I)
PER_CLASS = int(os.environ.get("PER_CLASS", 500))
N_NULL = int(os.environ.get("N_NULL", 5))


def cv_auc(X, y, seed=0):
    p = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0))
    s = cross_val_predict(p, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed),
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
        iB, iS = hdr.index("Batch"), hdr.index("Subset")
        for ln in fh:
            f = ln.rstrip("\n").split("\t")
            if len(f) <= iS: continue
            s = f[iS]
            lab = 1 if s == "TEM" else (0 if s.startswith("Na") and "Isg" not in s else None)
            if lab is not None: meta[f[0]] = {"y": lab, "batch": f[iB]}
    strata = [("pooled", lambda m: True)]
    for b in sorted({v["batch"] for v in meta.values()}):
        strata.append((f"batch {b}", lambda m, b=b: m["batch"] == b))
    want = {}
    for name, keep in strata:
        cells = [c for c, m in meta.items() if keep(m)]
        n0 = [c for c in cells if meta[c]["y"] == 0]; n1 = [c for c in cells if meta[c]["y"] == 1]
        k = min(PER_CLASS, len(n0), len(n1))
        if k < 100: continue
        want[name] = (random.sample(n0, k), random.sample(n1, k))
    allc = sorted({c for v in want.values() for side in v for c in side})
    print(f"reading {len(allc):,} cells for {len(want)} strata ...", flush=True)
    df = pd.read_csv(D + "RawData1.csv", usecols=["GENE"] + allc, index_col="GENE")[allc]
    genes = df.index.to_numpy().astype(str)
    Xr = df.to_numpy(np.float32).T
    lib = Xr.sum(1, keepdims=True); lib[lib == 0] = 1
    Xn = np.log1p(Xr / lib * 1e4)
    pos = {c: i for i, c in enumerate(allc)}
    ribo = np.array([bool(RIBO.match(g)) for g in genes])
    print(f"{int(ribo.sum())} ribosomal genes of {len(genes)}\n", flush=True)

    res = {"per_class": PER_CLASS, "n_nulls": N_NULL, "strata": {}}
    print(f"{'stratum':12s} {'ribosomal':>10s} {'matched null':>13s} {'advantage':>10s}")
    for name, (c0, c1) in want.items():
        rows = [pos[c] for c in c0 + c1]
        y = np.r_[np.zeros(len(c0)), np.ones(len(c1))].astype(int)
        X = Xn[rows]
        det = (Xr[rows] > 0).mean(0) >= 0.05
        me = X.mean(0); elig = det
        t = cv_auc(X[:, ribo & det], y)
        nulls = [cv_auc(X[:, matched(ribo & det, me, elig, np.random.default_rng(400+k))], y)
                 for k in range(N_NULL)]
        nulls = np.array(nulls)
        res["strata"][name] = {"n_per_class": len(c0), "ribosomal_auc": round(t, 4),
                               "n_ribosomal": int((ribo & det).sum()),
                               "matched_null_mean": round(float(nulls.mean()), 4),
                               "matched_null_sd": round(float(nulls.std()), 4),
                               "matched_null_max": round(float(nulls.max()), 4),
                               "advantage": round(t - float(nulls.mean()), 4)}
        print(f"{name:12s} {t:10.4f} {nulls.mean():13.4f} {t-nulls.mean():+10.4f}", flush=True)
    with open(f"{OUT}/mouse_ribo_matched.json", "w") as fh:
        json.dump(res, fh, indent=2)
    print(f"\nwrote {OUT}/mouse_ribo_matched.json")


if __name__ == "__main__":
    main()
