"""Chord vs DE-panel baseline on two anchor contrasts.

For SW480/Bortezomib and MIA PaCa-2/Adagrasib: build a 60-gene panel from
Tahoe's shipped pseudobulk DESeq2 results (rank by mean |Wald stat| across
plates and concentrations for that drug and line), fit a logistic on the panel
genes on the TRAIN split, and compare held-out AUC against the chord selected
on the same train split. The DE panel is computed by Tahoe on the full data,
so it is an external, curated-list baseline, like a published signature; the
chord remains selection-bias-free. Reuses the caches from earlier runs.

Run: ~/miniconda3/envs/tahoe/bin/python tahoe_de_baseline.py
Out: results/tahoe_de_baseline.json
"""
from __future__ import annotations
import glob, json, os, time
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
DEDIR = f"{ROOT}/metadata/pseudobulk_differential_expression"
SEEDS = [0, 1, 2]
TOPK = 60
CONTRASTS = [
    {"name": "SW480_bortezomib", "cell_line": "CVCL_0546", "drug": "Bortezomib",
     "load": "v2"},
    {"name": "MIAPaCa2_adagrasib", "cell_line": "CVCL_0428", "drug": "Adagrasib",
     "load": "adagrasib"},
]
t0 = time.time()


def log(msg):
    print(f"[{time.time()-t0:7.0f}s] {msg}", flush=True)


def de_panel(cell_line, drug, k):
    d = pds.dataset(DEDIR, format="parquet")
    t = d.to_table(columns=["gene_name", "stat", "padj"],
                   filter=(pc.field("Cell_ID_Cellosaur") == cell_line) & (pc.field("drug") == drug))
    df = t.to_pandas().dropna(subset=["stat"])
    agg = df.groupby("gene_name").stat.apply(lambda s: float(np.abs(s).mean()))
    return agg.sort_values(ascending=False).head(k).index.tolist()


def load_contrast(c):
    if c["load"] == "v2":
        z = np.load(f"{OUTD}/cache/CVCL_0546_bortezomib_v2_meta.npz", allow_pickle=True)
        X = sparse.load_npz(f"{OUTD}/cache/CVCL_0546_bortezomib_v2_X.npz")
        y, plates = z["y"], z["plates"]
        genes = np.load(f"{OUTD}/cache/adagrasib/genes.npy", allow_pickle=True)
    else:
        cl = c["cell_line"]
        z = np.load(f"{OUTD}/cache/adagrasib/{cl}_meta.npz", allow_pickle=True)
        X = sparse.load_npz(f"{OUTD}/cache/adagrasib/{cl}_X.npz")
        y, plates = z["y"], z["plates"]
        genes = np.load(f"{OUTD}/cache/adagrasib/genes.npy", allow_pickle=True)
    return X, y, plates, genes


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


def fit_eval(Xtr, Xte, ytr, yte, cols):
    Xtr_d, Xte_d = np.asarray(Xtr[:, cols].todense()), np.asarray(Xte[:, cols].todense())
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)).fit(Xtr_d, ytr)
    return roc_auc_score(yte, clf.decision_function(Xte_d))


def main():
    out = {"topK": TOPK, "seeds": SEEDS, "contrasts": {},
           "note": "DE panel = top-60 genes by mean |Wald stat| in Tahoe pseudobulk DESeq2 "
                   "for the same drug and line, an external curated-list baseline; the chord "
                   "is selected on the train split only"}
    for c in CONTRASTS:
        X, y, plates, genes = load_contrast(c)
        gi = {g: i for i, g in enumerate(genes)}
        panel = [g for g in de_panel(c["cell_line"], c["drug"], TOPK) if g in gi]
        pcols = np.array([gi[g] for g in panel])
        X, y = balance_platewise(normalize(X), y, plates)
        log(f"{c['name']}: {len(y)} cells, DE panel {len(pcols)} genes")
        chord, de = [], []
        for s in SEEDS:
            itr, ite = train_test_split(np.arange(len(y)), test_size=0.4, stratify=y, random_state=s)
            Xtr, Xte, ytr, yte = X[itr], X[ite], y[itr], y[ite]
            order = np.argsort(mass_auc(Xtr, ytr))[::-1][:TOPK]
            chord.append(fit_eval(Xtr, Xte, ytr, yte, order))
            de.append(fit_eval(Xtr, Xte, ytr, yte, pcols))
            log(f"  seed {s}: chord {chord[-1]:.4f} vs DE-panel {de[-1]:.4f}")
        overlap = len(set(panel) & {str(genes[j]) for j in order})
        out["contrasts"][c["name"]] = {
            "n_cells": int(len(y)), "de_panel_genes_found": len(pcols),
            "chord_auc": {"mean": round(float(np.mean(chord)), 4), "sd": round(float(np.std(chord)), 4)},
            "de_panel_auc": {"mean": round(float(np.mean(de)), 4), "sd": round(float(np.std(de)), 4)},
            "panel_chord_overlap_seed2": overlap, "de_panel_top15": panel[:15]}
    json.dump(out, open(f"{OUTD}/results/tahoe_de_baseline.json", "w"), indent=2)
    log("DE BASELINE COMPLETE")


if __name__ == "__main__":
    main()
