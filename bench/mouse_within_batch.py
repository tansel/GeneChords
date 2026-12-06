"""Does the mouse ribosomal signature survive inside a single batch and age group?

The human sorted subsets in this paper are separate 10x libraries, one per
population, so subset and library cannot be separated there. A library
difference expresses itself as ribosomal and mitochondrial content, which is
exactly what the memory signature is made of, and depth residualisation
addresses the main axis of that difference but not all of it.

The mouse data is the control the human data cannot provide, because there the
state is CROSSED with batch rather than nested inside it: naive and TEM cells
occupy the same batches (batch 1 has 8,518 and 1,372; batch 2 has 6,720 and
809) and the same mice. So the separation can be refitted inside one batch,
where no batch difference exists to be mistaken for it.

Age is the other axis and it is badly unbalanced (old contributes 4,264 naive
and 1,597 TEM; young 10,974 and 584), so the same refit is run inside each age
group. A signature that survives both is not reporting either.

Read-only, CPU only, same ribosomal definition and classifier as
mouse_phase2_dpt.py so the numbers are comparable to the published ones.
"""
import argparse
import json
import os
import random
import re

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

D = "data/SCP490/"


def is_ribo(g):
    if g.startswith("Rps6k"):
        return False
    return bool(re.match(r"^Rp[ls]\d", g)) or g in {"Rplp0", "Rplp1", "Rplp2",
                                                    "Rpsa", "Fau"}


def cv_auc(X, y, seed=0):
    m = LogisticRegression(max_iter=2000, C=1.0)
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    return float(np.mean(cross_val_score(m, X, y, cv=cv, scoring="roc_auc")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=500)
    ap.add_argument("--out", default="results/mouse_cd4_naive_vs_tem/within_batch.json")
    a = ap.parse_args()
    random.seed(0)
    rng = np.random.default_rng(0)

    meta = {}
    with open(D + "Metadata.txt", encoding="latin-1") as fh:
        hdr = fh.readline().rstrip("\n").split("\t")
        fh.readline()
        iB, iA, iS, iM = (hdr.index(k) for k in ("Batch", "Age_group", "Subset", "Mouse"))
        for ln in fh:
            f = ln.rstrip("\n").split("\t")
            if len(f) <= iS:
                continue
            s = f[iS]
            lab = 1 if s == "TEM" else (0 if s.startswith("Na") and "Isg" not in s
                                        else None)
            if lab is not None:
                meta[f[0]] = {"y": lab, "batch": f[iB], "age": f[iA], "mouse": f[iM]}

    # Strata to refit inside. "all" reproduces the published setting.
    strata = [("all", lambda m: True)]
    for b in sorted({v["batch"] for v in meta.values()}):
        strata.append((f"batch {b}", lambda m, b=b: m["batch"] == b))
    for g in sorted({v["age"] for v in meta.values()}):
        strata.append((f"age {g}", lambda m, g=g: m["age"] == g))

    # One read of the matrix, over the union of every cell any stratum needs.
    want = {}
    for name, keep in strata:
        cells = [c for c, m in meta.items() if keep(m)]
        n0 = [c for c in cells if meta[c]["y"] == 0]
        n1 = [c for c in cells if meta[c]["y"] == 1]
        k = min(a.per_class, len(n0), len(n1))
        if k < 100:
            print(f"skip {name}: only {min(len(n0), len(n1))} cells in the smaller arm")
            continue
        want[name] = (random.sample(n0, k), random.sample(n1, k))
    allc = sorted({c for v in want.values() for side in v for c in side})
    print(f"reading {len(allc):,} cells for {len(want)} strata ...", flush=True)
    df = pd.read_csv(D + "RawData1.csv", usecols=["GENE"] + allc,
                     index_col="GENE")[allc]
    genes = df.index.to_numpy().astype(str)
    X = df.to_numpy(np.float32).T
    lib = X.sum(1, keepdims=True)
    lib[lib == 0] = 1
    Xn = np.log1p(X / lib * 1e4)
    pos = {c: i for i, c in enumerate(allc)}
    ribo = np.array([is_ribo(g) for g in genes])
    print(f"{X.shape[0]:,} cells, {X.shape[1]:,} genes, {int(ribo.sum())} ribosomal")

    res = {"design": "naive vs TEM refitted inside one batch or one age group, "
                     "where no batch or age difference exists to be mistaken "
                     "for the signature",
           "n_ribosomal_genes": int(ribo.sum()), "strata": []}
    print(f"\n{'stratum':12s} {'n/class':>8s} {'ribosomal-only':>15s} {'full set':>10s}")
    for name, (c0, c1) in want.items():
        idx = np.array([pos[c] for c in c0 + c1])
        y = np.r_[np.zeros(len(c0), int), np.ones(len(c1), int)]
        r = cv_auc(Xn[idx][:, ribo], y)
        f = cv_auc(Xn[idx], y)
        res["strata"].append({"stratum": name, "n_per_class": len(c0),
                              "ribosomal_only_auc": round(r, 4),
                              "full_transcriptome_auc": round(f, 4)})
        print(f"{name:12s} {len(c0):8,} {r:15.3f} {f:10.3f}")

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=2)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
