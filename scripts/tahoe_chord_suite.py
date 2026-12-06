"""Chord variants on the Tahoe SW480 / Bortezomib contrast.

Runs two experiments from one extraction (cache v2, which also stores per-cell
plate and sample so future variants need no shard scan):

  A. plate-matched: DMSO controls drawn only from the plates that carry the
     Bortezomib cells, per-plate proportional, per the dataset README.
  B. non-coding: features restricted to GENCODE lncRNA symbols detected in
     >=5% of cells; chord vs best single lncRNA.

Both use the selection-bias-free protocol of bench/gene_chord_honest.py:
per seed, gene selection on the TRAIN split only, AUC on held-out TEST.

Run: ~/miniconda3/envs/tahoe/bin/python tahoe_chord_suite.py
Out: results/tahoe_chord_platematched_CVCL_0546.json
     results/tahoe_chord_noncoding_CVCL_0546.json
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
CELL_LINE, DRUG, CTRL = "CVCL_0546", "Bortezomib", "DMSO_TF"
SEEDS = [0, 1, 2]
TOPK = 60
os.makedirs(f"{OUTD}/results", exist_ok=True)
t0 = time.time()


def log(msg):
    print(f"[{time.time()-t0:7.0f}s] {msg}", flush=True)


def extract_v2():
    gm = pd.read_parquet(f"{ROOT}/metadata/gene_metadata.parquet")
    tok2col = {int(t): i for i, t in enumerate(gm.token_id)}
    genes = gm.gene_symbol.to_numpy()
    d = pds.dataset(f"{ROOT}/data", format="parquet")
    filt = (pc.field("cell_line_id") == CELL_LINE) & pc.field("drug").isin([DRUG, CTRL])
    ri, rj, rv, labels, plates, samples = [], [], [], [], [], []
    n = 0
    cols = ["genes", "expressions", "drug", "plate", "sample"]
    for bi, batch in enumerate(d.to_batches(columns=cols, filter=filt)):
        if batch.num_rows == 0:
            continue
        gl = batch.column("genes").to_pylist()
        el = batch.column("expressions").to_pylist()
        dl = batch.column("drug").to_pylist()
        pl = batch.column("plate").to_pylist()
        sl = batch.column("sample").to_pylist()
        for g, e, dr, p, sm in zip(gl, el, dl, pl, sl):
            cc = [tok2col[t] for t in g if t in tok2col]
            vv = [v for t, v in zip(g, e) if t in tok2col]
            ri.extend([n] * len(cc)); rj.extend(cc); rv.extend(vv)
            labels.append(1 if dr == DRUG else 0); plates.append(p); samples.append(sm)
            n += 1
        if bi % 4000 == 0:
            log(f"batch {bi}: {n} cells matched")
    X = sparse.csr_matrix((rv, (ri, rj)), shape=(n, len(genes)), dtype=np.float32)
    y = np.array(labels, dtype=np.int8)
    sparse.save_npz(f"{CACHE2}_X.npz", X)
    np.savez(f"{CACHE2}_meta.npz", y=y, genes=genes,
             plates=np.array(plates), samples=np.array(samples))
    log(f"extracted {n} cells ({int(y.sum())} {DRUG}), cached v2")
    return X, y, genes, np.array(plates)


def load_v2():
    if os.path.exists(f"{CACHE2}_meta.npz"):
        z = np.load(f"{CACHE2}_meta.npz", allow_pickle=True)
        X = sparse.load_npz(f"{CACHE2}_X.npz")
        log("loaded cache v2")
        return X, z["y"], z["genes"], z["plates"]
    return extract_v2()


def normalize(X):
    counts = np.asarray(X.sum(axis=1)).ravel()
    counts[counts == 0] = 1
    Xn = sparse.diags(1e4 / counts) @ X
    Xn.data = np.log1p(Xn.data)
    return Xn.tocsc()


def mass_auc(Xtr, ytr, col_idx=None):
    idx = np.arange(Xtr.shape[1]) if col_idx is None else np.asarray(col_idx)
    n1 = int(ytr.sum()); n0 = len(ytr) - n1
    aucs = np.zeros(len(idx))
    for lo in range(0, len(idx), 2000):
        sel = idx[lo:lo + 2000]
        block = np.asarray(Xtr[:, sel].todense())
        r = np.apply_along_axis(rankdata, 0, block)
        u = r[ytr == 1].sum(axis=0) - n1 * (n1 + 1) / 2
        a = u / (n1 * n0)
        aucs[lo:lo + 2000] = np.maximum(a, 1 - a)
    return aucs


def single_auc(x, y):
    a = roc_auc_score(y, x)
    return max(a, 1 - a)


def chord_protocol(X, y, genes, feat_idx, topk, tag):
    """Per seed: split, select top genes within feat_idx on train, fit chord, test AUC."""
    ct, st, bg, tops = [], [], [], []
    for s in SEEDS:
        itr, ite = train_test_split(np.arange(len(y)), test_size=0.4, stratify=y, random_state=s)
        Xtr, Xte, ytr, yte = X[itr], X[ite], y[itr], y[ite]
        aucs = mass_auc(Xtr, ytr, feat_idx)
        order = np.asarray(feat_idx)[np.argsort(aucs)[::-1][:topk]]
        Xtr_d = np.asarray(Xtr[:, order].todense())
        Xte_d = np.asarray(Xte[:, order].todense())
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)).fit(Xtr_d, ytr)
        c = roc_auc_score(yte, clf.decision_function(Xte_d))
        bi = int(np.argmax([single_auc(Xtr_d[:, j], ytr) for j in range(Xtr_d.shape[1])]))
        sa = single_auc(Xte_d[:, bi], yte)
        ct.append(c); st.append(sa)
        bg.append(str(genes[order[bi]])); tops.append([str(genes[c_]) for c_ in order[:15]])
        log(f"{tag} seed {s}: chord AUC={c:.4f} best-single AUC={sa:.4f} ({genes[order[bi]]})")
    ct, st = np.array(ct), np.array(st)
    return {"held_out_chord_auc": {"mean": round(float(ct.mean()), 4), "sd": round(float(ct.std()), 4),
                                   "values": [round(float(v), 4) for v in ct]},
            "held_out_best_single_auc": {"mean": round(float(st.mean()), 4), "sd": round(float(st.std()), 4),
                                         "values": [round(float(v), 4) for v in st]},
            "best_single_gene_per_seed": bg, "chord_top15_per_seed": tops}


def main():
    X, y, genes, plates = load_v2()
    X = normalize(X)
    base = {"dataset": "Tahoe-100M (local copy)", "cell_line": CELL_LINE, "cell_name": "SW480",
            "drug": DRUG, "control": CTRL, "seeds": SEEDS,
            "protocol": "gene selection on TRAIN split only; AUC on held-out TEST (no selection leak)"}

    # A. plate-matched controls, per-plate proportional balance
    rng = np.random.default_rng(0)
    pos = np.where(y == 1)[0]
    keep = [pos]
    for p in np.unique(plates[pos]):
        cand = np.where((y == 0) & (plates == p))[0]
        need = int((plates[pos] == p).sum())
        keep.append(rng.choice(cand, min(need, len(cand)), replace=False))
    sel = rng.permutation(np.concatenate(keep))
    Xa, ya = X[sel], y[sel]
    plate_counts = pd.Series(plates[pos]).value_counts().to_dict()
    log(f"A plate-matched: {len(ya)} cells across plates {plate_counts}")
    res = dict(base, task="tahoe_platematched", n_cells=int(len(ya)), topK=TOPK,
               drug_cells_per_plate=plate_counts,
               note="DMSO controls drawn per-plate, proportional to drug cells on that plate",
               **chord_protocol(Xa, ya, genes, np.arange(X.shape[1]), TOPK, "A"))
    json.dump(res, open(f"{OUTD}/results/tahoe_chord_platematched_{CELL_LINE}.json", "w"), indent=2)
    log(f"A done: chord {res['held_out_chord_auc']['mean']} vs single {res['held_out_best_single_auc']['mean']}")

    # B. non-coding chord on the same balanced plate-matched cells
    lnc = set(json.load(open(f"{OUTD}/annot/gencode_lncRNA_symbols.json")))
    det = np.asarray((Xa > 0).mean(axis=0)).ravel()
    feat = np.where(np.array([g in lnc for g in genes]) & (det >= 0.05))[0]
    k = min(TOPK, len(feat))
    log(f"B non-coding: {len(feat)} GENCODE lncRNAs detected >=5%; topK={k}")
    res = dict(base, task="tahoe_noncoding_chord", n_cells=int(len(ya)),
               n_lncRNA_features=int(len(feat)), topK=k,
               annotation="GENCODE lncRNA biotype symbols, detected >=5% of cells",
               **chord_protocol(Xa, ya, genes, feat, k, "B"))
    json.dump(res, open(f"{OUTD}/results/tahoe_chord_noncoding_{CELL_LINE}.json", "w"), indent=2)
    log(f"B done: lncRNA chord {res['held_out_chord_auc']['mean']} vs single {res['held_out_best_single_auc']['mean']}")
    log("SUITE COMPLETE")


if __name__ == "__main__":
    main()
