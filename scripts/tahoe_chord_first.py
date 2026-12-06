"""First gene-chord experiment on Tahoe-100M: one cell line, one drug contrast.

Contrast: cell line CVCL_0546, Bortezomib vs DMSO_TF vehicle control.
Protocol mirrors bench/gene_chord_honest.py (selection-bias-free): for each seed,
split train/test, select the top-K chord genes and the best single gene on the
TRAIN split only (univariate AUC ranking stands in for DeepMapper attribution,
which needs torch; noted in the output), fit the linear chord on train, report
AUC on held-out test. Runs fully offline once the extraction cache exists.

Run: ~/miniconda3/envs/tahoe/bin/python tahoe_chord_first.py
Out: /media/tansel/PHEAVEN2/GeneChords/results/tahoe_chord_CVCL_0546_bortezomib.json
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
CACHE = f"{OUTD}/cache/CVCL_0546_bortezomib.npz"
CELL_LINE = "CVCL_0546"
DRUG, CTRL = "Bortezomib", "DMSO_TF"
SEEDS = [0, 1, 2]
TOPK = 60
os.makedirs(f"{OUTD}/cache", exist_ok=True)
os.makedirs(f"{OUTD}/results", exist_ok=True)
t0 = time.time()


def log(msg):
    print(f"[{time.time()-t0:7.0f}s] {msg}", flush=True)


def extract():
    gm = pd.read_parquet(f"{ROOT}/metadata/gene_metadata.parquet")
    tok2col = {int(t): i for i, t in enumerate(gm.token_id)}
    genes = gm.gene_symbol.to_numpy()
    d = pds.dataset(f"{ROOT}/data", format="parquet")
    filt = (pc.field("cell_line_id") == CELL_LINE) & pc.field("drug").isin([DRUG, CTRL])
    rows_i, rows_j, rows_v, labels = [], [], [], []
    n = 0
    for bi, batch in enumerate(d.to_batches(columns=["genes", "expressions", "drug"], filter=filt)):
        if batch.num_rows == 0:
            continue
        gl, el = batch.column("genes").to_pylist(), batch.column("expressions").to_pylist()
        dl = batch.column("drug").to_pylist()
        for g, e, dr in zip(gl, el, dl):
            cols = [tok2col[t] for t in g if t in tok2col]
            vals = [v for t, v in zip(g, e) if t in tok2col]
            rows_i.extend([n] * len(cols)); rows_j.extend(cols); rows_v.extend(vals)
            labels.append(1 if dr == DRUG else 0); n += 1
        if bi % 2000 == 0:
            log(f"batch {bi}: {n} cells matched")
    X = sparse.csr_matrix((rows_v, (rows_i, rows_j)), shape=(n, len(genes)), dtype=np.float32)
    y = np.array(labels, dtype=np.int8)
    log(f"extracted {n} cells ({int(y.sum())} {DRUG}, {int((1-y).sum())} {CTRL}), nnz={X.nnz}")
    sparse.save_npz(CACHE.replace(".npz", "_X.npz"), X)
    np.savez(CACHE, y=y, genes=genes)
    return X, y, genes


def load():
    if os.path.exists(CACHE):
        z = np.load(CACHE, allow_pickle=True)
        X = sparse.load_npz(CACHE.replace(".npz", "_X.npz"))
        log("loaded cached extraction")
        return X, z["y"], z["genes"]
    return extract()


def normalize(X):
    counts = np.asarray(X.sum(axis=1)).ravel()
    counts[counts == 0] = 1
    Xn = sparse.diags(1e4 / counts) @ X
    Xn.data = np.log1p(Xn.data)
    return Xn.tocsc()


def mass_auc(Xtr, ytr):
    """Univariate |AUC-0.5| for every gene via rank sums, column-chunked."""
    n1 = int(ytr.sum()); n0 = len(ytr) - n1
    aucs = np.zeros(Xtr.shape[1])
    for lo in range(0, Xtr.shape[1], 2000):
        hi = min(lo + 2000, Xtr.shape[1])
        block = np.asarray(Xtr[:, lo:hi].todense())
        r = np.apply_along_axis(rankdata, 0, block)
        u = r[ytr == 1].sum(axis=0) - n1 * (n1 + 1) / 2
        a = u / (n1 * n0)
        aucs[lo:hi] = np.maximum(a, 1 - a)
    return aucs


def single_auc(x, y):
    a = roc_auc_score(y, x)
    return max(a, 1 - a)


def main():
    X, y, genes = load()
    X = normalize(X)
    rng = np.random.default_rng(0)
    pos = np.where(y == 1)[0]
    neg = rng.choice(np.where(y == 0)[0], len(pos), replace=False)
    sel = rng.permutation(np.concatenate([pos, neg]))
    X, y = X[:, :][sel], y[sel]
    log(f"balanced {len(y)} cells")

    clm = pd.read_parquet(f"{ROOT}/metadata/cell_line_metadata.parquet")
    row = clm[clm.Cell_ID_Cellosaur == CELL_LINE]
    cell_name = str(row.cell_name.iloc[0]) if len(row) else CELL_LINE

    chord_test, single_test, best_genes, chords = [], [], [], []
    for s in SEEDS:
        idx_tr, idx_te = train_test_split(np.arange(len(y)), test_size=0.4, stratify=y, random_state=s)
        Xtr, Xte, ytr, yte = X[idx_tr], X[idx_te], y[idx_tr], y[idx_te]
        aucs = mass_auc(Xtr, ytr)                      # selection on TRAIN only
        cols = np.argsort(aucs)[::-1][:TOPK]
        Xtr_d, Xte_d = np.asarray(Xtr[:, cols].todense()), np.asarray(Xte[:, cols].todense())
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)).fit(Xtr_d, ytr)
        c_auc = roc_auc_score(yte, clf.decision_function(Xte_d))
        bi = int(np.argmax([single_auc(Xtr_d[:, j], ytr) for j in range(TOPK)]))
        s_auc = single_auc(Xte_d[:, bi], yte)
        chord_test.append(c_auc); single_test.append(s_auc)
        best_genes.append(str(genes[cols[bi]])); chords.append([str(genes[c]) for c in cols[:15]])
        log(f"seed {s}: held-out chord AUC={c_auc:.4f}  best-single AUC={s_auc:.4f} (gene {genes[cols[bi]]})")

    ct, st = np.array(chord_test), np.array(single_test)
    res = {"task": f"tahoe_{CELL_LINE}_{DRUG.lower()}_vs_{CTRL.lower()}",
           "dataset": "Tahoe-100M (local copy)", "cell_line": CELL_LINE, "cell_name": cell_name,
           "drug": DRUG, "control": CTRL, "n_cells_balanced": int(len(y)),
           "topK": TOPK, "seeds": SEEDS,
           "protocol": "gene selection (train-split univariate AUC, stand-in for DeepMapper "
                       "attribution) + chord fit on TRAIN; AUC on held-out TEST (no selection leak)",
           "held_out_chord_auc": {"mean": round(float(ct.mean()), 4), "sd": round(float(ct.std()), 4),
                                  "values": [round(float(v), 4) for v in ct]},
           "held_out_best_single_auc": {"mean": round(float(st.mean()), 4), "sd": round(float(st.std()), 4),
                                        "values": [round(float(v), 4) for v in st]},
           "best_single_gene_per_seed": best_genes, "chord_top15_per_seed": chords}
    out = f"{OUTD}/results/tahoe_chord_{CELL_LINE}_{DRUG.lower()}.json"
    json.dump(res, open(out, "w"), indent=2)
    log(f"CHORD {res['held_out_chord_auc']['mean']}+/-{res['held_out_chord_auc']['sd']} "
        f"vs best single {res['held_out_best_single_auc']['mean']} -> {out}")


if __name__ == "__main__":
    main()
