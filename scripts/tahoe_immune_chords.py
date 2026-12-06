"""Immune-signalling chords on SW480 for the T-cell paper's Tahoe panel.

Three approved drugs on one line: Dexamethasone (glucocorticoid receptor
agonist), Fedratinib (JAK2) and Tofacitinib (JAK1/2/3), each vs plate-matched
DMSO. Controls come from the v2 cache written by tahoe_chord_suite.py; only
the drug cells are extracted here. Protocol as in bench/gene_chord_honest.py:
per seed, gene selection on the TRAIN split only, AUC on held-out TEST.

Run: ~/miniconda3/envs/tahoe/bin/python tahoe_immune_chords.py
Out: results/tahoe_immune_chords_SW480.json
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
CACHE2 = f"{OUTD}/cache/CVCL_0546_bortezomib_v2"
CELL_LINE = "CVCL_0546"
DRUGS = ["Dexamethasone", "Fedratinib (hydrochloride hydrate)", "Tofacitinib"]
SHORT = {"Dexamethasone": "dexamethasone", "Fedratinib (hydrochloride hydrate)": "fedratinib",
         "Tofacitinib": "tofacitinib"}
CACHE = f"{OUTD}/cache/CVCL_0546_immune"
SEEDS = [0, 1, 2]
TOPK = 60
t0 = time.time()


def log(msg):
    print(f"[{time.time()-t0:7.0f}s] {msg}", flush=True)


def extract_drugs():
    gm = pd.read_parquet(f"{ROOT}/metadata/gene_metadata.parquet")
    tok2col = {int(t): i for i, t in enumerate(gm.token_id)}
    genes = gm.gene_symbol.to_numpy()
    d = pds.dataset(f"{ROOT}/data", format="parquet")
    filt = (pc.field("cell_line_id") == CELL_LINE) & pc.field("drug").isin(DRUGS)
    ri, rj, rv, names, plates = [], [], [], [], []
    n = 0
    for bi, batch in enumerate(d.to_batches(columns=["genes", "expressions", "drug", "plate"], filter=filt)):
        if batch.num_rows == 0:
            continue
        for g, e, dr, p in zip(batch.column("genes").to_pylist(), batch.column("expressions").to_pylist(),
                               batch.column("drug").to_pylist(), batch.column("plate").to_pylist()):
            cc = [tok2col[t] for t in g if t in tok2col]
            ri.extend([n] * len(cc)); rj.extend(cc)
            rv.extend([v for t, v in zip(g, e) if t in tok2col])
            names.append(dr); plates.append(p); n += 1
        if bi % 4000 == 0:
            log(f"batch {bi}: {n} drug cells")
    X = sparse.csr_matrix((rv, (ri, rj)), shape=(n, len(genes)), dtype=np.float32)
    sparse.save_npz(f"{CACHE}_X.npz", X)
    np.savez(f"{CACHE}_meta.npz", drug=np.array(names), plates=np.array(plates), genes=genes)
    log(f"extracted {n} drug cells across {len(DRUGS)} drugs")


def normalize(X):
    counts = np.asarray(X.sum(axis=1)).ravel()
    counts[counts == 0] = 1
    Xn = sparse.diags(1e4 / counts) @ X
    Xn.data = np.log1p(Xn.data)
    return Xn.tocsc()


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
    if not os.path.exists(f"{CACHE}_meta.npz"):
        extract_drugs()
    zm = np.load(f"{CACHE}_meta.npz", allow_pickle=True)
    Xd = sparse.load_npz(f"{CACHE}_X.npz")
    drug_of, dplates, genes = zm["drug"], zm["plates"], zm["genes"]
    z2 = np.load(f"{CACHE2}_meta.npz", allow_pickle=True)
    X2 = sparse.load_npz(f"{CACHE2}_X.npz")
    ctrl_mask = z2["y"] == 0
    Xc, cplates = X2[ctrl_mask], z2["plates"][ctrl_mask]
    log(f"controls from v2 cache: {Xc.shape[0]} DMSO cells")

    res = {"dataset": "Tahoe-100M (local copy)", "cell_line": CELL_LINE, "cell_name": "SW480",
           "control": "DMSO_TF (plate-matched)", "topK": TOPK, "seeds": SEEDS,
           "protocol": "gene selection on TRAIN split only; AUC on held-out TEST", "drugs": {}}
    rng = np.random.default_rng(0)
    for dr in DRUGS:
        m = drug_of == dr
        Xp, pp = Xd[np.where(m)[0]], dplates[m]
        keep_c = []
        for p in np.unique(pp):
            cand = np.where(cplates == p)[0]
            need = int((pp == p).sum())
            if len(cand):
                keep_c.append(rng.choice(cand, min(need, len(cand)), replace=False))
        Xctrl = Xc[np.concatenate(keep_c)]
        X = normalize(sparse.vstack([Xp, Xctrl]).tocsr())
        y = np.concatenate([np.ones(Xp.shape[0], np.int8), np.zeros(Xctrl.shape[0], np.int8)])
        sel = rng.permutation(len(y))
        X, y = X[sel], y[sel]
        log(f"{SHORT[dr]}: balanced {len(y)} cells ({int(y.sum())} drug)")
        ct, st, bg, tops = [], [], [], []
        for s in SEEDS:
            itr, ite = train_test_split(np.arange(len(y)), test_size=0.4, stratify=y, random_state=s)
            Xtr, Xte, ytr, yte = X[itr], X[ite], y[itr], y[ite]
            order = np.argsort(mass_auc(Xtr, ytr))[::-1][:TOPK]
            Xtr_d, Xte_d = np.asarray(Xtr[:, order].todense()), np.asarray(Xte[:, order].todense())
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)).fit(Xtr_d, ytr)
            ct.append(roc_auc_score(yte, clf.decision_function(Xte_d)))
            bi = int(np.argmax([single_auc(Xtr_d[:, j], ytr) for j in range(TOPK)]))
            st.append(single_auc(Xte_d[:, bi], yte)); bg.append(str(genes[order[bi]]))
            tops.append([str(genes[c]) for c in order[:15]])
        res["drugs"][SHORT[dr]] = {
            "n_cells": int(len(y)),
            "chord_auc": {"mean": round(float(np.mean(ct)), 4), "sd": round(float(np.std(ct)), 4)},
            "best_single_auc": {"mean": round(float(np.mean(st)), 4)},
            "best_single_gene_per_seed": bg, "chord_top15_seed0": tops[0]}
        log(f"{SHORT[dr]}: chord {np.mean(ct):.4f}+/-{np.std(ct):.4f} vs single {np.mean(st):.4f} ({bg[0]})")
    json.dump(res, open(f"{OUTD}/results/tahoe_immune_chords_SW480.json", "w"), indent=2)
    log("IMMUNE PANEL COMPLETE")


if __name__ == "__main__":
    main()
