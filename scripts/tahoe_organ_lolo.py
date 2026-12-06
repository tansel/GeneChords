"""Full-atlas organ-of-origin chords, leave-one-line-out.

Extraction: one scan of all DMSO_TF cells, reservoir-capped at 2,000 cells
per line across all 50 lines; rows rejected by the reservoir are never
decoded, which is what makes the scan affordable. Organ labels come from
cell_line_metadata.

Folds: for each organ with at least two lines, for each line L of that
organ: hold out L and one rotating non-organ line N (both excluded from
training), train an organ-vs-rest chord (balanced subsample, selection on
train only), and report AUC classifying held-out L cells vs held-out N
cells. The pilot said five training lines suffice (Lung 0.983) and one or
two do not; this run measures that curve over the whole atlas.

Run: ~/miniconda3/envs/tahoe/bin/python tahoe_organ_lolo.py
Out: results/tahoe_organ_lolo.json (+ cache/dmso_atlas/)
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
from sklearn.metrics import roc_auc_score

ROOT = "/media/tansel/PHEAVEN2/Tahoe-100M"
OUTD = "/media/tansel/PHEAVEN2/GeneChords"
CDIR = f"{OUTD}/cache/dmso_atlas"
CAP = 2000
TOPK = 60
TRAIN_PER_SIDE = 8000
os.makedirs(CDIR, exist_ok=True)
t0 = time.time()


def log(m):
    print(f"[{time.time()-t0:7.0f}s] {m}", flush=True)


def extract():
    gm = pd.read_parquet(f"{ROOT}/metadata/gene_metadata.parquet")
    tok2col = {int(t): i for i, t in enumerate(gm.token_id)}
    np.save(f"{CDIR}/genes.npy", gm.gene_symbol.to_numpy())
    d = pds.dataset(f"{ROOT}/data", format="parquet")
    rng = np.random.default_rng(0)
    rows, seen = {}, {}
    for bi, batch in enumerate(d.to_batches(columns=["genes", "expressions", "cell_line_id"],
                                            filter=pc.field("drug") == "DMSO_TF")):
        if batch.num_rows == 0:
            continue
        cl_col = batch.column("cell_line_id").to_pylist()
        g_col, e_col = batch.column("genes"), batch.column("expressions")
        for i, cl in enumerate(cl_col):
            seen[cl] = seen.get(cl, 0) + 1
            lst = rows.setdefault(cl, [])
            if len(lst) < CAP:
                slot = None            # append
            else:
                j = rng.integers(0, seen[cl])
                if j >= CAP:
                    continue           # rejected: never decoded
                slot = int(j)
            g = g_col[i].as_py(); e = e_col[i].as_py()
            cc = np.array([tok2col[t] for t in g if t in tok2col], dtype=np.int32)
            vv = np.array([v for t, v in zip(g, e) if t in tok2col], dtype=np.float32)
            if slot is None:
                lst.append((cc, vv))
            else:
                lst[slot] = (cc, vv)
        if bi % 4000 == 0:
            log(f"batch {bi}: {len(seen)} lines, {sum(seen.values())} DMSO cells seen")
    n_genes = len(np.load(f"{CDIR}/genes.npy", allow_pickle=True))
    ri, rj, rv, line_of = [], [], [], []
    n = 0
    for cl, lst in rows.items():
        for cc, vv in lst:
            ri.extend([n] * len(cc)); rj.extend(cc.tolist()); rv.extend(vv.tolist())
            line_of.append(cl); n += 1
    X = sparse.csr_matrix((rv, (ri, rj)), shape=(n, n_genes), dtype=np.float32)
    sparse.save_npz(f"{CDIR}/X.npz", X)
    np.savez(f"{CDIR}/meta.npz", line=np.array(line_of))
    log(f"cached {n} cells across {len(rows)} lines")


def normalize(X):
    c = np.asarray(X.sum(axis=1)).ravel(); c[c == 0] = 1
    Xn = sparse.diags(1e4 / c) @ X
    Xn.data = np.log1p(Xn.data)
    return Xn.tocsr()


def mass_auc(Xtr, ytr):
    n1 = int(ytr.sum()); n0 = len(ytr) - n1
    aucs = np.zeros(Xtr.shape[1])
    for lo in range(0, Xtr.shape[1], 3000):
        block = np.asarray(Xtr[:, lo:lo + 3000].todense())
        r = np.apply_along_axis(rankdata, 0, block)
        u = r[ytr == 1].sum(axis=0) - n1 * (n1 + 1) / 2
        aucs[lo:lo + 3000] = np.maximum(u / (n1 * n0), 1 - u / (n1 * n0))
    return aucs


def main():
    if not os.path.exists(f"{CDIR}/meta.npz"):
        extract()
    genes = np.load(f"{CDIR}/genes.npy", allow_pickle=True).astype(str)
    line_of = np.load(f"{CDIR}/meta.npz", allow_pickle=True)["line"]
    X = normalize(sparse.load_npz(f"{CDIR}/X.npz"))
    cl = pd.read_parquet(f"{ROOT}/metadata/cell_line_metadata.parquet")
    cl = cl.drop_duplicates("Cell_ID_Cellosaur")
    organ_of = cl.set_index("Cell_ID_Cellosaur").Organ.to_dict()
    name_of = cl.set_index("Cell_ID_Cellosaur").cell_name.to_dict()
    lines = sorted(set(line_of.tolist()))
    organs = {}
    for l in lines:
        organs.setdefault(organ_of.get(l, "Unknown"), []).append(l)
    log(f"{len(lines)} lines; organs: { {o: len(v) for o, v in organs.items()} }")
    rng = np.random.default_rng(0)
    non = {o: [l for l in lines if organ_of.get(l) != o] for o in organs}
    res = {"cap_per_line": CAP, "topK": TOPK,
           "protocol": "leave-one-line-out per organ; held-out negative line also excluded "
                       "from training; balanced train subsample; selection on TRAIN only",
           "organs": {}}
    for organ, olines in sorted(organs.items()):
        if len(olines) < 2 or organ == "Unknown":
            res["organs"][organ] = {"n_lines": len(olines), "note": "untestable (<2 lines)"}
            continue
        folds = []
        for k, L in enumerate(olines):
            N = non[organ][k % len(non[organ])]
            tr_mask = (line_of != L) & (line_of != N)
            y_all = np.array([organ_of.get(l) == organ for l in line_of], dtype=np.int8)
            tri = np.where(tr_mask)[0]
            pos = tri[y_all[tri] == 1]; neg = tri[y_all[tri] == 0]
            take = min(TRAIN_PER_SIDE, len(pos), len(neg))
            sel = rng.permutation(np.concatenate([rng.choice(pos, take, replace=False),
                                                  rng.choice(neg, take, replace=False)]))
            Xtr, ytr = X[sel], y_all[sel]
            order = np.argsort(mass_auc(Xtr, ytr))[::-1][:TOPK]
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)) \
                .fit(np.asarray(Xtr[:, order].todense()), ytr)
            tei = np.where((line_of == L) | (line_of == N))[0]
            yte = y_all[tei]
            auc = roc_auc_score(yte, clf.decision_function(np.asarray(X[tei][:, order].todense())))
            folds.append({"held_out_line": name_of.get(L, L), "held_out_negative": name_of.get(N, N),
                          "auc": round(float(auc), 4)})
            log(f"{organ} [{k+1}/{len(olines)}] test {name_of.get(L,L)} vs {name_of.get(N,N)}: {auc:.4f}")
        aucs = [f["auc"] for f in folds]
        res["organs"][organ] = {"n_lines": len(olines),
                                "mean_auc": round(float(np.mean(aucs)), 4),
                                "min_auc": round(float(np.min(aucs)), 4),
                                "max_auc": round(float(np.max(aucs)), 4), "folds": folds}
        log(f"== {organ}: mean {np.mean(aucs):.4f} over {len(folds)} folds")
    json.dump(res, open(f"{OUTD}/results/tahoe_organ_lolo.json", "w"), indent=2)
    log("ORGAN LOLO COMPLETE")


if __name__ == "__main__":
    main()
