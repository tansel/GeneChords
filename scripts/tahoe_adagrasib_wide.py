"""Widened Adagrasib allele panel: top-6 G12C vs top-6 non-G12C KRAS lines.

Panel membership is data-driven: KRAS alleles from cell_line_metadata, lines
ranked by Adagrasib cell count from candidate_contrasts.csv. Reuses per-line
caches from tahoe_adagrasib_g12c.py and extracts only the missing lines in one
scan. Same protocol as the first panel: within-line plate-balanced chord AUC
(train-split selection, three seeds) plus fixed-chord transfer from the
largest-count G12C line.

Run: ~/miniconda3/envs/tahoe/bin/python tahoe_adagrasib_wide.py
Out: results/tahoe_adagrasib_g12c_panel_wide.json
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
CDIR = f"{OUTD}/cache/adagrasib"
DRUG, CTRL = "Adagrasib", "DMSO_TF"
CAP = 10000
SEEDS = [0, 1, 2]
TOPK = 60
N_PER_GROUP = 6
t0 = time.time()


def log(msg):
    print(f"[{time.time()-t0:7.0f}s] {msg}", flush=True)


def build_panel():
    cl = pd.read_parquet(f"{ROOT}/metadata/cell_line_metadata.parquet")
    kras = cl[cl.Driver_Gene_Symbol == "KRAS"][["Cell_ID_Cellosaur", "cell_name",
                                                "Driver_ProtEffect_or_CdnaEffect"]]
    kras = kras[kras.Driver_ProtEffect_or_CdnaEffect.str.startswith("p.", na=False)]
    allele = kras.set_index("Cell_ID_Cellosaur").Driver_ProtEffect_or_CdnaEffect.str[2:].to_dict()
    names = kras.set_index("Cell_ID_Cellosaur").cell_name.to_dict()
    cand = pd.read_csv(f"{OUTD}/candidate_contrasts.csv")
    ada = cand[cand.drug == DRUG].set_index("cell_line").cells.to_dict()
    rows = [(clid, names[clid], allele[clid], ada.get(clid, 0)) for clid in allele if ada.get(clid, 0) >= 3000]
    rows.sort(key=lambda r: -r[3])
    g12c = [r for r in rows if r[2] == "G12C"][:N_PER_GROUP]
    non = [r for r in rows if r[2] != "G12C"][:N_PER_GROUP]
    panel = {r[0]: (r[1], r[2]) for r in g12c + non}
    ref = g12c[0][0]
    log(f"panel: G12C={[r[1] for r in g12c]} non={[(r[1], r[2]) for r in non]} ref={panel[ref][0]}")
    return panel, ref


def extract_missing(panel, genes_path):
    missing = [cl for cl in panel if not os.path.exists(f"{CDIR}/{cl}_meta.npz")]
    if not missing:
        return
    gm = pd.read_parquet(f"{ROOT}/metadata/gene_metadata.parquet")
    tok2col = {int(t): i for i, t in enumerate(gm.token_id)}
    if not os.path.exists(genes_path):
        np.save(genes_path, gm.gene_symbol.to_numpy())
    log(f"extracting {len(missing)} missing lines: {[panel[c][0] for c in missing]}")
    d = pds.dataset(f"{ROOT}/data", format="parquet")
    filt = pc.field("cell_line_id").isin(missing) & pc.field("drug").isin([DRUG, CTRL])
    rng = np.random.default_rng(0)
    rows = {(cl, lab): [] for cl in missing for lab in (0, 1)}
    seen = {k: 0 for k in rows}
    for bi, batch in enumerate(d.to_batches(columns=["genes", "expressions", "drug", "plate",
                                                     "cell_line_id"], filter=filt)):
        if batch.num_rows == 0:
            continue
        for g, e, dr, p, cl in zip(batch.column("genes").to_pylist(),
                                   batch.column("expressions").to_pylist(),
                                   batch.column("drug").to_pylist(),
                                   batch.column("plate").to_pylist(),
                                   batch.column("cell_line_id").to_pylist()):
            key = (cl, 1 if dr == DRUG else 0)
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
    n_genes = len(np.load(genes_path, allow_pickle=True))
    for cl in missing:
        ri, rj, rv, y, plates = [], [], [], [], []
        n = 0
        for lab in (0, 1):
            for cc, vv, p in rows[(cl, lab)]:
                ri.extend([n] * len(cc)); rj.extend(cc.tolist()); rv.extend(vv.tolist())
                y.append(lab); plates.append(p); n += 1
        X = sparse.csr_matrix((rv, (ri, rj)), shape=(n, n_genes), dtype=np.float32)
        sparse.save_npz(f"{CDIR}/{cl}_X.npz", X)
        np.savez(f"{CDIR}/{cl}_meta.npz", y=np.array(y, dtype=np.int8), plates=np.array(plates),
                 seen_drug=seen[(cl, 1)], seen_ctrl=seen[(cl, 0)])
        log(f"cached {cl}: {n} cells")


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
    genes_path = f"{CDIR}/genes.npy"
    extract_missing(panel, genes_path)
    genes = np.load(genes_path, allow_pickle=True)
    res = {"dataset": "Tahoe-100M (local copy)", "drug": DRUG, "control": CTRL,
           "panel": {cl: {"name": n, "kras": a} for cl, (n, a) in panel.items()},
           "reference_line": panel[ref][0], "cap_per_group": CAP, "topK": TOPK, "seeds": SEEDS,
           "protocol": "as tahoe_adagrasib_g12c.py, widened panel", "lines": {}}
    data = {}
    for cl in panel:
        z = np.load(f"{CDIR}/{cl}_meta.npz", allow_pickle=True)
        X = sparse.load_npz(f"{CDIR}/{cl}_X.npz")
        data[cl] = balance_platewise(normalize(X), z["y"], z["plates"])
        log(f"{panel[cl][0]}: balanced {len(data[cl][1])} cells")
    ref_fit = None
    for cl in panel:
        Xb, yb = data[cl]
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
            if cl == ref and s == 0:
                ref_fit = (order, clf)
        name, allele = panel[cl]
        res["lines"][name] = {"kras": allele, "n_cells": int(len(yb)),
                              "chord_auc": {"mean": round(float(np.mean(ct)), 4),
                                            "sd": round(float(np.std(ct)), 4)},
                              "best_single_auc": {"mean": round(float(np.mean(st)), 4)}}
        log(f"{name} ({allele}): chord {np.mean(ct):.4f} single {np.mean(st):.4f}")
    order, clf = ref_fit
    for cl in panel:
        if cl == ref:
            continue
        Xb, yb = data[cl]
        a = roc_auc_score(yb, clf.decision_function(np.asarray(Xb[:, order].todense())))
        res["lines"][panel[cl][0]]["transfer_auc_from_ref"] = round(float(max(a, 1 - a)), 4)
        log(f"transfer -> {panel[cl][0]} ({panel[cl][1]}): {max(a,1-a):.4f}")
    res["ref_chord_top15"] = [str(genes[c]) for c in order[:15]]
    json.dump(res, open(f"{OUTD}/results/tahoe_adagrasib_g12c_panel_wide.json", "w"), indent=2)
    log("WIDE PANEL COMPLETE")


if __name__ == "__main__":
    main()
