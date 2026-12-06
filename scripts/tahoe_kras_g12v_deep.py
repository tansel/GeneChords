"""Re-extract adagrasib and RMC-6236 on their shared plates, without a cap.

The within-line result rests on adagrasib and RMC-6236 differing in whether
they can engage KRAS G12V. Their vehicle comparisons are solid at 600 cells an
arm, but the head-to-head collapsed to 74 an arm, because the survey cache
holds 600 cells per drug and adagrasib's are spread over fourteen plates while
RMC-6236 sits on three. Plate matching then threw away most of both.

The fix is to extract only what the contrast needs: these two drugs and the
vehicle, on plates 1 to 3 alone, with a cap high enough not to bind. That
trades a general-purpose cache for a specific one and should take the paired
contrast from 74 cells an arm into the thousands.

Nothing else changes. Same protocol as the paper: plate-matched arms, three
60/40 stratified splits, genes and weights from the training 60% only, scored
on the 40% that took no part in either step.
"""
import json
import os
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as pds
from scipy import sparse
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = "/media/tansel/PHEAVEN2/Tahoe-100M"
OUTD = "/media/tansel/PHEAVEN2/GeneChords"
CDIR = f"{OUTD}/cache/kras_g12v_p123"
LINE = "CVCL_0546"
CTRL = "DMSO_TF"
DRUGS = ["Adagrasib", "RMC-6236", CTRL]
PLATES = ["plate1", "plate2", "plate3"]
CAP = 25000
TOPK, SEEDS = 60, [0, 1, 2]
os.makedirs(CDIR, exist_ok=True)
t0 = time.time()


def log(m):
    print(f"[{time.time()-t0:7.0f}s] {m}", flush=True)


def extract():
    gm = pd.read_parquet(f"{ROOT}/metadata/gene_metadata.parquet")
    tok2col = {int(t): i for i, t in enumerate(gm.token_id)}
    np.save(f"{CDIR}/genes.npy", gm.gene_symbol.to_numpy())
    d = pds.dataset(f"{ROOT}/data", format="parquet")
    filt = ((pc.field("cell_line_id") == LINE)
            & pc.is_in(pc.field("drug"), pa.array(DRUGS))
            & pc.is_in(pc.field("plate"), pa.array(PLATES)))
    rng = np.random.default_rng(0)
    rows, seen = {}, {}
    for bi, b in enumerate(d.to_batches(
            columns=["genes", "expressions", "drug", "plate"], filter=filt)):
        if b.num_rows == 0:
            continue
        for g, e, dr, p in zip(b.column("genes").to_pylist(),
                               b.column("expressions").to_pylist(),
                               b.column("drug").to_pylist(),
                               b.column("plate").to_pylist()):
            key = (dr, p)
            seen[key] = seen.get(key, 0) + 1
            cc = np.array([tok2col[t] for t in g if t in tok2col], dtype=np.int32)
            vv = np.array([v for t, v in zip(g, e) if t in tok2col], dtype=np.float32)
            lst = rows.setdefault(key, [])
            if len(lst) < CAP:
                lst.append((cc, vv))
            else:                                   # reservoir, so the cap is fair
                j = rng.integers(0, seen[key])
                if j < CAP:
                    lst[j] = (cc, vv)
        if bi % 2000 == 0:
            log(f"batch {bi}: {sum(len(v) for v in rows.values()):,} cells kept")
    n_genes = len(gm)
    ri, rj, rv, dr_out, pl_out = [], [], [], [], []
    n = 0
    for (dr, p) in sorted(rows):
        for cc, vv in rows[(dr, p)]:
            ri.extend([n] * len(cc)); rj.extend(cc.tolist()); rv.extend(vv.tolist())
            dr_out.append(dr); pl_out.append(p); n += 1
    X = sparse.csr_matrix((rv, (ri, rj)), shape=(n, n_genes), dtype=np.float32)
    sparse.save_npz(f"{CDIR}/X.npz", X)
    np.savez(f"{CDIR}/meta.npz", drug=np.array(dr_out), plates=np.array(pl_out))
    log(f"cached {n:,} cells")
    for k in sorted(rows):
        log(f"   {k[0]:12s} {k[1]:8s} {len(rows[k]):6,}  (saw {seen[k]:,})")


if not os.path.exists(f"{CDIR}/X.npz"):
    extract()
genes = np.load(f"{CDIR}/genes.npy", allow_pickle=True).astype(str)
z = np.load(f"{CDIR}/meta.npz", allow_pickle=True)
drug = z["drug"].astype(str); plate = z["plates"].astype(str)
X = sparse.load_npz(f"{CDIR}/X.npz").tocsr()
rng = np.random.default_rng(0)
log(f"{X.shape[0]:,} cells, {len(genes):,} genes")


def norm(M):
    c = np.asarray(M.sum(axis=1)).ravel(); c[c == 0] = 1
    Y = sparse.diags(1e4 / c) @ M
    Y.data = np.log1p(Y.data)
    return Y.tocsc()


def train_auc_blocked(Xn, tr, ytr, n1, n0, block=2000):
    """Per-gene AUC on the training split, in column blocks.

    The whole-array version densified 19,000 training cells by 62,710 genes,
    which is 9.5 GB before ranking and another 9.5 GB for the ranks. Two
    thousand columns at a time is 300 MB and gives the identical answer, since
    ranking is per column and independent between them.
    """
    Xtr = Xn[tr]
    out = np.empty(Xn.shape[1], dtype=np.float64)
    for lo in range(0, Xn.shape[1], block):
        blk = np.asarray(Xtr[:, lo:lo + block].todense())
        r = rankdata(blk, axis=0)
        u = r[ytr == 1].sum(0) - n1 * (n1 + 1) / 2.0
        out[lo:lo + block] = u / (n1 * n0)
    return out


def chord(a, b):
    ia_all, ib_all = np.where(drug == a)[0], np.where(drug == b)[0]
    shared = sorted(set(plate[ia_all]) & set(plate[ib_all]))
    ia, ib = [], []
    for p in shared:
        wa = ia_all[plate[ia_all] == p]; wb = ib_all[plate[ib_all] == p]
        k = min(len(wa), len(wb))
        ia.append(rng.choice(wa, k, replace=False))
        ib.append(rng.choice(wb, k, replace=False))
    ia, ib = np.concatenate(ia), np.concatenate(ib)
    idx = np.concatenate([ib, ia])
    y = np.r_[np.zeros(len(ib), int), np.ones(len(ia), int)]
    Xn = norm(X[idx])
    aucs, singles, mem = [], [], []
    for s in SEEDS:
        tr, te = train_test_split(np.arange(len(y)), test_size=0.4,
                                  stratify=y, random_state=s)
        n1, n0 = int(y[tr].sum()), int(len(tr) - y[tr].sum())
        ua = train_auc_blocked(Xn, tr, y[tr], n1, n0)
        top = np.argsort(-np.abs(ua - 0.5))[:TOPK]
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        m.fit(np.asarray(Xn[tr][:, top].todense()), y[tr])
        p = m.predict_proba(np.asarray(Xn[te][:, top].todense()))[:, 1]
        aucs.append(roc_auc_score(y[te], p))
        sv = np.asarray(Xn[te][:, [int(top[0])]].todense()).ravel()
        singles.append(max(roc_auc_score(y[te], sv), 1 - roc_auc_score(y[te], sv)))
        mem.append([genes[j] for j in top])
    return {"a": a, "b": b, "n_per_arm": int(len(ia)), "shared_plates": shared,
            "chord_auc": round(float(np.mean(aucs)), 4),
            "chord_sd": round(float(np.std(aucs)), 4),
            "best_single_auc": round(float(np.mean(singles)), 4),
            "members_seed0": mem[0][:25]}


res = {"line": f"{LINE} (SW480), KRAS G12V", "plates": PLATES, "topK": TOPK,
       "protocol": "plate-matched; 3 x 60/40; genes and weights from the "
                   "training 60% only; AUC on the other 40%",
       "results": []}
print(f"\n{'contrast':30s} {'n/arm':>7s} {'chord':>7s} {'sd':>6s} {'best single':>12s}")
for a, b in [("Adagrasib", CTRL), ("RMC-6236", CTRL), ("Adagrasib", "RMC-6236")]:
    r = chord(a, b)
    res["results"].append(r)
    lab = f"{a} vs {'DMSO' if b == CTRL else b}"
    print(f"{lab:30s} {r['n_per_arm']:7,} {r['chord_auc']:7.3f} {r['chord_sd']:6.3f} "
          f"{r['best_single_auc']:12.3f}")
json.dump(res, open(f"{OUTD}/results/tahoe_kras_g12v_deep.json", "w"), indent=2)
print("\nwrote results/tahoe_kras_g12v_deep.json")
