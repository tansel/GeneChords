"""Ribociclib chord vs RB1 status: the second genotype-conditional axis.

CDK4/6 inhibition arrests cells through RB1; lines that lost RB1 should show
little on-target response. Panel: the top-3 RB1-mutant lines vs the top-3
RB1-wild-type lines by Ribociclib cell count. Per line: plate-balanced drug vs
DMSO chord (train-split-only selection, three seeds) plus fixed-chord transfer
from the largest wild-type line. Same machinery as the Adagrasib panels.

Run: ~/miniconda3/envs/tahoe/bin/python tahoe_ribociclib_rb1.py
Out: results/tahoe_ribociclib_rb1_panel.json
"""
from __future__ import annotations
import json, os, time
import numpy as np
import pandas as pd
import pyarrow.dataset as pds
import pyarrow.compute as pc
from scipy import sparse
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

ROOT = "/media/tansel/PHEAVEN2/Tahoe-100M"
OUTD = "/media/tansel/PHEAVEN2/GeneChords"
import sys
DRUG = sys.argv[1] if len(sys.argv) > 1 else "Ribociclib"
CDIR = f"{OUTD}/cache/cdk_{DRUG.lower()}"
CTRL = "DMSO_TF"
CAP = 10000
SEEDS = [0, 1, 2]
TOPK = 60
os.makedirs(CDIR, exist_ok=True)
t0 = time.time()


def log(msg):
    print(f"[{time.time()-t0:7.0f}s] {msg}", flush=True)


def build_panel():
    cl = pd.read_parquet(f"{ROOT}/metadata/cell_line_metadata.parquet")
    rb1 = set(cl[cl.Driver_Gene_Symbol == "RB1"].Cell_ID_Cellosaur)
    names = cl.drop_duplicates("Cell_ID_Cellosaur").set_index("Cell_ID_Cellosaur").cell_name.to_dict()
    cand = pd.read_csv(f"{OUTD}/candidate_contrasts.csv")
    r = cand[cand.drug == DRUG].sort_values("cells", ascending=False)
    mut = [c for c in r.cell_line if c in rb1][:3]
    wt = [c for c in r.cell_line if c not in rb1][:3]
    panel = {c: (names[c], "RB1-mut" if c in rb1 else "RB1-wt") for c in mut + wt}
    log(f"panel: {[(v[0], v[1]) for v in panel.values()]}")
    return panel, wt[0]


def extract(panel):
    missing = [c for c in panel if not os.path.exists(f"{CDIR}/{c}_meta.npz")]
    if not missing:
        return
    gm = pd.read_parquet(f"{ROOT}/metadata/gene_metadata.parquet")
    tok2col = {int(t): i for i, t in enumerate(gm.token_id)}
    if not os.path.exists(f"{CDIR}/genes.npy"):
        np.save(f"{CDIR}/genes.npy", gm.gene_symbol.to_numpy())
    d = pds.dataset(f"{ROOT}/data", format="parquet")
    filt = pc.field("cell_line_id").isin(missing) & pc.field("drug").isin([DRUG, CTRL])
    rng = np.random.default_rng(0)
    rows = {(c, lab): [] for c in missing for lab in (0, 1)}
    seen = {k: 0 for k in rows}
    for bi, batch in enumerate(d.to_batches(columns=["genes", "expressions", "drug", "plate",
                                                     "cell_line_id"], filter=filt)):
        if batch.num_rows == 0:
            continue
        for g, e, dr, p, c in zip(batch.column("genes").to_pylist(),
                                  batch.column("expressions").to_pylist(),
                                  batch.column("drug").to_pylist(),
                                  batch.column("plate").to_pylist(),
                                  batch.column("cell_line_id").to_pylist()):
            key = (c, 1 if dr == DRUG else 0)
            seen[key] += 1
            cc = np.array([tok2col[t] for t in g if t in tok2col], dtype=np.int32)
            vv = np.array([v for t, v in zip(g, e) if t in tok2col], dtype=np.float32)
            row = (cc, vv, p)
            if len(rows[key]) < CAP:
                rows[key].append(row)
            else:
                j = rng.integers(0, seen[key])
                if j < CAP:
                    rows[key][j] = row
        if bi % 4000 == 0:
            log(f"batch {bi}: seen totals {sum(seen.values())}")
    n_genes = len(np.load(f"{CDIR}/genes.npy", allow_pickle=True))
    for c in missing:
        ri, rj, rv, y, plates = [], [], [], [], []
        n = 0
        for lab in (0, 1):
            for cc, vv, p in rows[(c, lab)]:
                ri.extend([n] * len(cc)); rj.extend(cc.tolist()); rv.extend(vv.tolist())
                y.append(lab); plates.append(p); n += 1
        X = sparse.csr_matrix((rv, (ri, rj)), shape=(n, n_genes), dtype=np.float32)
        sparse.save_npz(f"{CDIR}/{c}_X.npz", X)
        np.savez(f"{CDIR}/{c}_meta.npz", y=np.array(y, dtype=np.int8), plates=np.array(plates))
        log(f"cached {panel[c][0]}: {n} cells")


def normalize(X):
    counts = np.asarray(X.sum(axis=1)).ravel()
    counts[counts == 0] = 1
    Xn = sparse.diags(1e4 / counts) @ X
    Xn.data = np.log1p(Xn.data)
    return Xn.tocsc()


def balance_platewise(X, y, plates, seed=0):
    rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]
    keep = [pos]
    for p in np.unique(plates[pos]):
        cand = np.where((y == 0) & (plates == p))[0]
        if len(cand):
            keep.append(rng.choice(cand, min(int((plates[pos] == p).sum()), len(cand)), replace=False))
    sel = rng.permutation(np.concatenate(keep))
    return X[sel], y[sel]


def mass_auc(Xtr, ytr):
    n1 = int(ytr.sum()); n0 = len(ytr) - n1
    aucs = np.zeros(Xtr.shape[1])
    for lo in range(0, Xtr.shape[1], 2000):
        block = np.asarray(Xtr[:, lo:lo + 2000].todense())
        r = np.apply_along_axis(rankdata, 0, block)
        u = r[ytr == 1].sum(axis=0) - n1 * (n1 + 1) / 2
        aucs[lo:lo + 2000] = np.maximum(u / (n1 * n0), 1 - u / (n1 * n0))
    return aucs


def single_auc(x, y):
    a = roc_auc_score(y, x)
    return max(a, 1 - a)


def main():
    panel, ref = build_panel()
    extract(panel)
    genes = np.load(f"{CDIR}/genes.npy", allow_pickle=True)
    res = {"dataset": "Tahoe-100M (local copy)", "drug": DRUG, "control": CTRL,
           "panel": {c: {"name": n, "rb1": s} for c, (n, s) in panel.items()},
           "reference_line": panel[ref][0], "topK": TOPK, "seeds": SEEDS,
           "protocol": "per line, plate-balanced drug vs DMSO; selection on TRAIN only; "
                       "fixed-chord transfer from the largest RB1-wt line", "lines": {}}
    data, ref_fit = {}, None
    for c in panel:
        z = np.load(f"{CDIR}/{c}_meta.npz", allow_pickle=True)
        if len(z["y"]) == 0 or z["y"].sum() == 0:
            log(f"skip {panel[c][0]}: no cells in expression data")
            continue
        data[c] = balance_platewise(normalize(sparse.load_npz(f"{CDIR}/{c}_X.npz")), z["y"], z["plates"])
        log(f"{panel[c][0]}: balanced {len(data[c][1])} cells")
    for c in data:
        Xb, yb = data[c]
        ct, st = [], []
        for s in SEEDS:
            itr, ite = train_test_split(np.arange(len(yb)), test_size=0.4, stratify=yb, random_state=s)
            Xtr, Xte, ytr, yte = Xb[itr], Xb[ite], yb[itr], yb[ite]
            order = np.argsort(mass_auc(Xtr, ytr))[::-1][:TOPK]
            Xtr_d, Xte_d = np.asarray(Xtr[:, order].todense()), np.asarray(Xte[:, order].todense())
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)).fit(Xtr_d, ytr)
            ct.append(roc_auc_score(yte, clf.decision_function(Xte_d)))
            bi = int(np.argmax([single_auc(Xtr_d[:, j], ytr) for j in range(TOPK)]))
            st.append(single_auc(Xte_d[:, bi], yte))
            if c == ref and s == 0:
                ref_fit = (order, clf)
        name, status = panel[c]
        res["lines"][name] = {"rb1": status, "n_cells": int(len(yb)),
                              "chord_auc": {"mean": round(float(np.mean(ct)), 4),
                                            "sd": round(float(np.std(ct)), 4)},
                              "best_single_auc": {"mean": round(float(np.mean(st)), 4)}}
        log(f"{name} ({status}): chord {np.mean(ct):.4f} single {np.mean(st):.4f}")
    if ref_fit:
        order, clf = ref_fit
        for c in data:
            if c == ref:
                continue
            Xb, yb = data[c]
            a = roc_auc_score(yb, clf.decision_function(np.asarray(Xb[:, order].todense())))
            res["lines"][panel[c][0]]["transfer_auc_from_ref"] = round(float(max(a, 1 - a)), 4)
            log(f"transfer -> {panel[c][0]} ({panel[c][1]}): {max(a,1-a):.4f}")
        res["ref_chord_top15"] = [str(genes[j]) for j in order[:15]]
    json.dump(res, open(f"{OUTD}/results/tahoe_{DRUG.lower()}_rb1_panel.json", "w"), indent=2)
    log("RB1 PANEL COMPLETE")


if __name__ == "__main__":
    main()
