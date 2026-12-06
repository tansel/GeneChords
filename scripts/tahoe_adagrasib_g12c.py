"""Adagrasib chord: KRAS G12C lines vs non-G12C KRAS-mutant lines.

Adagrasib inhibits only the G12C allele, so its on-target transcriptional
response should exist in G12C lines and be weak or absent elsewhere. Two
readouts per line, each drug vs plate-matched DMSO:

  1. within-line chord AUC (selection-bias-free: gene selection and fit on
     the TRAIN split, AUC on held-out TEST, 3 seeds)
  2. transfer: the chord fitted on the reference G12C line (MIA PaCa-2),
     applied unchanged to every other line

Panel: G12C = MIA PaCa-2, HOP62, NCI-H358. Non-G12C = SW480 (G12V),
PANC-1 (G12D), NCI-H460 (Q61H). Reservoir-sampled to <=10k cells per
line and group to bound memory. Fully offline.

Run: ~/miniconda3/envs/tahoe/bin/python tahoe_adagrasib_g12c.py
Out: results/tahoe_adagrasib_g12c_panel.json  (+ cache per line)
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
DRUG, CTRL = "Adagrasib", "DMSO_TF"
PANEL = {"CVCL_0428": ("MIA PaCa-2", "G12C"), "CVCL_1285": ("HOP62", "G12C"),
         "CVCL_1559": ("NCI-H358", "G12C"), "CVCL_0546": ("SW480", "G12V"),
         "CVCL_0480": ("PANC-1", "G12D"), "CVCL_0459": ("NCI-H460", "Q61H")}
REF = "CVCL_0428"
CAP = 10000
SEEDS = [0, 1, 2]
TOPK = 60
CDIR = f"{OUTD}/cache/adagrasib"
os.makedirs(CDIR, exist_ok=True)
t0 = time.time()


def log(msg):
    print(f"[{time.time()-t0:7.0f}s] {msg}", flush=True)


def extract():
    gm = pd.read_parquet(f"{ROOT}/metadata/gene_metadata.parquet")
    tok2col = {int(t): i for i, t in enumerate(gm.token_id)}
    genes = gm.gene_symbol.to_numpy()
    np.save(f"{CDIR}/genes.npy", genes)
    d = pds.dataset(f"{ROOT}/data", format="parquet")
    filt = pc.field("cell_line_id").isin(list(PANEL)) & pc.field("drug").isin([DRUG, CTRL])
    rng = np.random.default_rng(0)
    rows = {(cl, lab): [] for cl in PANEL for lab in (0, 1)}   # reservoir per line+group
    seen = {k: 0 for k in rows}
    cols = ["genes", "expressions", "drug", "plate", "cell_line_id"]
    for bi, batch in enumerate(d.to_batches(columns=cols, filter=filt)):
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
            log(f"batch {bi}: seen={ {f'{PANEL[k[0]][0]}/{k[1]}': v for k, v in seen.items() if v} }")
    for cl in PANEL:
        ri, rj, rv, y, plates = [], [], [], [], []
        n = 0
        for lab in (0, 1):
            for cc, vv, p in rows[(cl, lab)]:
                ri.extend([n] * len(cc)); rj.extend(cc.tolist()); rv.extend(vv.tolist())
                y.append(lab); plates.append(p); n += 1
        X = sparse.csr_matrix((rv, (ri, rj)), shape=(n, len(genes)), dtype=np.float32)
        sparse.save_npz(f"{CDIR}/{cl}_X.npz", X)
        np.savez(f"{CDIR}/{cl}_meta.npz", y=np.array(y, dtype=np.int8), plates=np.array(plates),
                 seen_drug=seen[(cl, 1)], seen_ctrl=seen[(cl, 0)])
        log(f"cached {PANEL[cl][0]}: {n} cells (drug seen {seen[(cl,1)]}, ctrl seen {seen[(cl,0)]})")


def load(cl):
    z = np.load(f"{CDIR}/{cl}_meta.npz", allow_pickle=True)
    return sparse.load_npz(f"{CDIR}/{cl}_X.npz"), z["y"], z["plates"]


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
        a = u / (n1 * n0)
        aucs[lo:lo + 2000] = np.maximum(a, 1 - a)
    return aucs


def single_auc(x, y):
    a = roc_auc_score(y, x)
    return max(a, 1 - a)


def balance_platewise(X, y, plates, seed=0):
    rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]
    keep = [pos]
    for p in np.unique(plates[pos]):
        cand = np.where((y == 0) & (plates == p))[0]
        need = int((plates[pos] == p).sum())
        if len(cand):
            keep.append(rng.choice(cand, min(need, len(cand)), replace=False))
    sel = rng.permutation(np.concatenate(keep))
    return X[sel], y[sel]


def main():
    if not os.path.exists(f"{CDIR}/{REF}_meta.npz"):
        extract()
    genes = np.load(f"{CDIR}/genes.npy", allow_pickle=True)
    res = {"dataset": "Tahoe-100M (local copy)", "drug": DRUG, "control": CTRL,
           "panel": {cl: {"name": n, "kras": a} for cl, (n, a) in PANEL.items()},
           "reference_line": PANEL[REF][0], "cap_per_group": CAP, "topK": TOPK, "seeds": SEEDS,
           "protocol": "per line, plate-proportional balanced drug vs DMSO; gene selection on "
                       "TRAIN split only; AUC on held-out TEST; plus fixed-chord transfer from "
                       "the reference G12C line", "lines": {}}
    data = {}
    for cl in PANEL:
        X, y, plates = load(cl)
        data[cl] = balance_platewise(normalize(X), y, plates)
        log(f"{PANEL[cl][0]}: balanced {len(data[cl][1])} cells")

    ref_chords = []
    for cl in PANEL:
        Xb, yb = data[cl]
        ct, st, bg = [], [], []
        for s in SEEDS:
            itr, ite = train_test_split(np.arange(len(yb)), test_size=0.4, stratify=yb, random_state=s)
            Xtr, Xte, ytr, yte = Xb[itr], Xb[ite], yb[itr], yb[ite]
            aucs = mass_auc(Xtr, ytr)
            order = np.argsort(aucs)[::-1][:TOPK]
            Xtr_d, Xte_d = np.asarray(Xtr[:, order].todense()), np.asarray(Xte[:, order].todense())
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)).fit(Xtr_d, ytr)
            ct.append(roc_auc_score(yte, clf.decision_function(Xte_d)))
            bi = int(np.argmax([single_auc(Xtr_d[:, j], ytr) for j in range(TOPK)]))
            st.append(single_auc(Xte_d[:, bi], yte)); bg.append(str(genes[order[bi]]))
            if cl == REF and s == 0:
                ref_chords = [order, clf]
        name, allele = PANEL[cl]
        res["lines"][name] = {"kras": allele, "n_cells": int(len(yb)),
                              "chord_auc": {"mean": round(float(np.mean(ct)), 4), "sd": round(float(np.std(ct)), 4)},
                              "best_single_auc": {"mean": round(float(np.mean(st)), 4)},
                              "best_single_gene_per_seed": bg}
        log(f"{name} ({allele}): chord {np.mean(ct):.4f}+/-{np.std(ct):.4f} single {np.mean(st):.4f}")

    order, clf = ref_chords
    for cl in PANEL:
        if cl == REF:
            continue
        Xb, yb = data[cl]
        a = roc_auc_score(yb, clf.decision_function(np.asarray(Xb[:, order].todense())))
        res["lines"][PANEL[cl][0]]["transfer_auc_from_ref"] = round(float(max(a, 1 - a)), 4)
        log(f"transfer {PANEL[REF][0]} -> {PANEL[cl][0]} ({PANEL[cl][1]}): AUC {max(a,1-a):.4f}")
    res["ref_chord_top15"] = [str(genes[c]) for c in order[:15]]
    json.dump(res, open(f"{OUTD}/results/tahoe_adagrasib_g12c_panel.json", "w"), indent=2)
    log("PANEL COMPLETE")


if __name__ == "__main__":
    main()
