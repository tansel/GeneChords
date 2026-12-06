"""Chord-gap survey: every drug on one line (SW480).

One scan extracts up to 600 reservoir-sampled cells per drug plus a 30k DMSO
pool, all with plate labels. Then, per drug with >=200 cells: plate-matched
balanced contrast, single 60/40 split (seed 0), top-60 chord selected on the
train half, held-out chord AUC vs held-out best-single-gene AUC. Features are
pre-filtered to genes detected in >=1% of the DMSO pool to keep the per-drug
fit fast. Output is one CSV row per drug: the distribution of the chord gap
across ~1,100 compounds, the atlas figure.

Run: ~/miniconda3/envs/tahoe/bin/python tahoe_chord_survey.py
Out: results/tahoe_chord_survey_SW480.csv (+ .json summary)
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
CELL_LINE = sys.argv[1] if len(sys.argv) > 1 else "CVCL_0546"
CDIR = f"{OUTD}/cache/survey_{CELL_LINE}"
CTRL = "DMSO_TF"
CAP_DRUG, CAP_CTRL, MIN_CELLS = 600, 30000, 200
TOPK = 60
os.makedirs(CDIR, exist_ok=True)
t0 = time.time()


def log(msg):
    print(f"[{time.time()-t0:7.0f}s] {msg}", flush=True)


def extract():
    gm = pd.read_parquet(f"{ROOT}/metadata/gene_metadata.parquet")
    tok2col = {int(t): i for i, t in enumerate(gm.token_id)}
    np.save(f"{CDIR}/genes.npy", gm.gene_symbol.to_numpy())
    d = pds.dataset(f"{ROOT}/data", format="parquet")
    filt = pc.field("cell_line_id") == CELL_LINE
    rng = np.random.default_rng(0)
    rows, seen = {}, {}
    for bi, batch in enumerate(d.to_batches(columns=["genes", "expressions", "drug", "plate"],
                                            filter=filt)):
        if batch.num_rows == 0:
            continue
        for g, e, dr, p in zip(batch.column("genes").to_pylist(),
                               batch.column("expressions").to_pylist(),
                               batch.column("drug").to_pylist(),
                               batch.column("plate").to_pylist()):
            cap = CAP_CTRL if dr == CTRL else CAP_DRUG
            seen[dr] = seen.get(dr, 0) + 1
            cc = np.array([tok2col[t] for t in g if t in tok2col], dtype=np.int32)
            vv = np.array([v for t, v in zip(g, e) if t in tok2col], dtype=np.float32)
            row = (cc, vv, p)
            lst = rows.setdefault(dr, [])
            if len(lst) < cap:
                lst.append(row)
            else:
                j = rng.integers(0, seen[dr])
                if j < cap:
                    lst[j] = row
        if bi % 4000 == 0:
            log(f"batch {bi}: {len(seen)} drugs, {sum(len(v) for v in rows.values())} kept")
    n_genes = len(np.load(f"{CDIR}/genes.npy", allow_pickle=True))
    order = sorted(rows)
    ri, rj, rv, drugs, plates = [], [], [], [], []
    n = 0
    for dr in order:
        for cc, vv, p in rows[dr]:
            ri.extend([n] * len(cc)); rj.extend(cc.tolist()); rv.extend(vv.tolist())
            drugs.append(dr); plates.append(p); n += 1
    X = sparse.csr_matrix((rv, (ri, rj)), shape=(n, n_genes), dtype=np.float32)
    sparse.save_npz(f"{CDIR}/X.npz", X)
    np.savez(f"{CDIR}/meta.npz", drug=np.array(drugs), plates=np.array(plates))
    log(f"cached {n} cells across {len(order)} drugs")


def normalize(X):
    counts = np.asarray(X.sum(axis=1)).ravel()
    counts[counts == 0] = 1
    Xn = sparse.diags(1e4 / counts) @ X
    Xn.data = np.log1p(Xn.data)
    return Xn.tocsc()


def mass_auc_cols(Xtr, ytr, cols):
    n1 = int(ytr.sum()); n0 = len(ytr) - n1
    aucs = np.zeros(len(cols))
    for lo in range(0, len(cols), 4000):
        sel = cols[lo:lo + 4000]
        block = np.asarray(Xtr[:, sel].todense())
        r = np.apply_along_axis(rankdata, 0, block)
        u = r[ytr == 1].sum(axis=0) - n1 * (n1 + 1) / 2
        aucs[lo:lo + 4000] = np.maximum(u / (n1 * n0), 1 - u / (n1 * n0))
    return aucs


def single_auc(x, y):
    a = roc_auc_score(y, x)
    return max(a, 1 - a)


def main():
    if not os.path.exists(f"{CDIR}/meta.npz"):
        extract()
    genes = np.load(f"{CDIR}/genes.npy", allow_pickle=True)
    z = np.load(f"{CDIR}/meta.npz", allow_pickle=True)
    X = normalize(sparse.load_npz(f"{CDIR}/X.npz"))
    drug_of, plates = z["drug"], z["plates"]
    ctrl_idx = np.where(drug_of == CTRL)[0]
    det = np.asarray((X[ctrl_idx] > 0).mean(axis=0)).ravel()
    feat = np.where(det >= 0.01)[0]
    log(f"{len(ctrl_idx)} DMSO cells; {len(feat)} genes detected >=1%")
    rng = np.random.default_rng(0)
    recs = []
    dnames = [d for d in np.unique(drug_of) if d != CTRL]
    for i, dr in enumerate(dnames):
        pos = np.where(drug_of == dr)[0]
        if len(pos) < MIN_CELLS:
            continue
        keep = [pos]
        for p in np.unique(plates[pos]):
            cand = ctrl_idx[plates[ctrl_idx] == p]
            if len(cand):
                keep.append(rng.choice(cand, min(int((plates[pos] == p).sum()), len(cand)),
                                       replace=False))
        sel = rng.permutation(np.concatenate(keep))
        Xb, yb = X[sel], (drug_of[sel] == dr).astype(np.int8)
        itr, ite = train_test_split(np.arange(len(yb)), test_size=0.4, stratify=yb, random_state=0)
        Xtr, Xte, ytr, yte = Xb[itr], Xb[ite], yb[itr], yb[ite]
        aucs = mass_auc_cols(Xtr, ytr, feat)
        order = feat[np.argsort(aucs)[::-1][:TOPK]]
        Xtr_d, Xte_d = np.asarray(Xtr[:, order].todense()), np.asarray(Xte[:, order].todense())
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)).fit(Xtr_d, ytr)
        c_auc = roc_auc_score(yte, clf.decision_function(Xte_d))
        bi = int(np.argmax([single_auc(Xtr_d[:, j], ytr) for j in range(len(order))]))
        s_auc = single_auc(Xte_d[:, bi], yte)
        recs.append({"drug": dr, "n_drug_cells": int(len(pos)), "n_balanced": int(len(yb)),
                     "chord_auc": round(float(c_auc), 4), "best_single_auc": round(float(s_auc), 4),
                     "gap": round(float(c_auc - s_auc), 4), "best_single_gene": str(genes[order[bi]])})
        if i % 50 == 0:
            log(f"{i}/{len(dnames)} drugs done (latest {dr}: chord {c_auc:.3f} gap {c_auc-s_auc:+.3f})")
    df = pd.DataFrame(recs)
    df.to_csv(f"{OUTD}/results/tahoe_chord_survey_{CELL_LINE}.csv", index=False)
    summ = {"cell_line": CELL_LINE, "n_drugs": len(df), "topK": TOPK,
            "chord_auc": {"median": round(float(df.chord_auc.median()), 4),
                          "q25": round(float(df.chord_auc.quantile(.25)), 4),
                          "q75": round(float(df.chord_auc.quantile(.75)), 4)},
            "gap": {"median": round(float(df.gap.median()), 4),
                    "q25": round(float(df.gap.quantile(.25)), 4),
                    "q75": round(float(df.gap.quantile(.75)), 4),
                    "pct_positive": round(float((df.gap > 0).mean()), 4)}}
    json.dump(summ, open(f"{OUTD}/results/tahoe_chord_survey_{CELL_LINE}.json", "w"), indent=2)
    log(f"SURVEY COMPLETE: {len(df)} drugs, median chord {summ['chord_auc']['median']}, "
        f"median gap {summ['gap']['median']}")


if __name__ == "__main__":
    main()
