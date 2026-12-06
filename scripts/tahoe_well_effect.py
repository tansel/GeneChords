"""How much does one well differ from another, with no drug difference at all?

Binimetinib against trametinib reached 0.853 at depth, on a chord made almost
entirely of mitochondrial and ribosomal transcripts, sharing one member of
twenty-five with either drug's own response. The suspicion is that it measures
the well rather than the drug, because Tahoe puts one drug per well and
sample_metadata shows one sample per drug per plate, so drug and well are
perfectly aliased and plate matching does nothing about it.

That suspicion is testable directly. Some samples are replicate wells: the same
treatment, the same plate, the same dose, a different well. DMSO_TF has two on
EVERY plate, which is fourteen independent measurements of well-to-well
difference with no drug involved anywhere. Adagrasib has replicate wells on
plates 13 and 7, which repeats it with a drug present.

Contrasting one well against its replicate gives the well effect with nothing
else in it. If those AUCs land near 0.853, the MEK head-to-head is well
difference wearing a drug label. If they land near 0.5, it is not and the
suspicion is wrong.

Same protocol as every other contrast here: three 60/40 stratified splits,
genes and weights from the training 60%, scored on the other 40%, ranking in
column blocks so a deep contrast cannot exhaust memory.
"""
import json
import os
import time
from collections import defaultdict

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
CDIR = f"{OUTD}/cache/well_effect"
LINE = "CVCL_0546"
DRUGS = ["DMSO_TF", "Adagrasib"]
CAP = 4000                       # per sample; the smaller well bounds each pair
TOPK, SEEDS = 60, [0, 1, 2]
MIN_CELLS = 300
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
            & pc.is_in(pc.field("drug"), pa.array(DRUGS)))
    rng = np.random.default_rng(0)
    rows, seen = defaultdict(list), defaultdict(int)
    for bi, b in enumerate(d.to_batches(
            columns=["genes", "expressions", "drug", "plate", "sample"],
            filter=filt)):
        if b.num_rows == 0:
            continue
        for g, e, dr, p, sm in zip(b.column("genes").to_pylist(),
                                   b.column("expressions").to_pylist(),
                                   b.column("drug").to_pylist(),
                                   b.column("plate").to_pylist(),
                                   b.column("sample").to_pylist()):
            key = (dr, p, sm)
            seen[key] += 1
            cc = np.array([tok2col[t] for t in g if t in tok2col], dtype=np.int32)
            vv = np.array([v for t, v in zip(g, e) if t in tok2col], dtype=np.float32)
            if len(rows[key]) < CAP:
                rows[key].append((cc, vv))
            else:
                j = rng.integers(0, seen[key])
                if j < CAP:
                    rows[key][j] = (cc, vv)
        if bi % 2000 == 0:
            log(f"batch {bi}: {sum(len(v) for v in rows.values()):,} cells")
    ri, rj, rv, dv, pv, sv = [], [], [], [], [], []
    n = 0
    for k in sorted(rows):
        for cc, vv in rows[k]:
            ri.extend([n] * len(cc)); rj.extend(cc.tolist()); rv.extend(vv.tolist())
            dv.append(k[0]); pv.append(k[1]); sv.append(k[2]); n += 1
    X = sparse.csr_matrix((rv, (ri, rj)), shape=(n, len(gm)), dtype=np.float32)
    sparse.save_npz(f"{CDIR}/X.npz", X)
    np.savez(f"{CDIR}/meta.npz", drug=np.array(dv), plate=np.array(pv),
             sample=np.array(sv))
    log(f"cached {n:,} cells across {len(rows)} samples")


if not os.path.exists(f"{CDIR}/X.npz"):
    extract()
genes = np.load(f"{CDIR}/genes.npy", allow_pickle=True).astype(str)
z = np.load(f"{CDIR}/meta.npz", allow_pickle=True)
drug = z["drug"].astype(str); plate = z["plate"].astype(str)
samp = z["sample"].astype(str)
X = sparse.load_npz(f"{CDIR}/X.npz").tocsr()
rng = np.random.default_rng(0)
log(f"{X.shape[0]:,} cells, {len(genes):,} genes, {len(set(samp))} samples")


def norm(M):
    c = np.asarray(M.sum(axis=1)).ravel(); c[c == 0] = 1
    Y = sparse.diags(1e4 / c) @ M
    Y.data = np.log1p(Y.data)
    return Y.tocsc()


def train_auc_blocked(Xn, tr, ytr, n1, n0, block=2000):
    Xtr = Xn[tr]
    out = np.empty(Xn.shape[1], dtype=np.float64)
    for lo in range(0, Xn.shape[1], block):
        blk = np.asarray(Xtr[:, lo:lo + block].todense())
        r = rankdata(blk, axis=0)
        out[lo:lo + block] = (r[ytr == 1].sum(0) - n1 * (n1 + 1) / 2.0) / (n1 * n0)
    return out


def contrast(ia, ib, label):
    k = min(len(ia), len(ib))
    ia = rng.choice(ia, k, replace=False); ib = rng.choice(ib, k, replace=False)
    idx = np.concatenate([ib, ia])
    y = np.r_[np.zeros(k, int), np.ones(k, int)]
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
        s1 = np.asarray(Xn[te][:, [int(top[0])]].todense()).ravel()
        singles.append(max(roc_auc_score(y[te], s1), 1 - roc_auc_score(y[te], s1)))
        mem.append([genes[j] for j in top])
    return {"label": label, "n_per_well": int(k),
            "chord_auc": round(float(np.mean(aucs)), 4),
            "chord_sd": round(float(np.std(aucs)), 4),
            "best_single_auc": round(float(np.mean(singles)), 4),
            "members_seed0": mem[0][:20]}


_sm = pd.read_parquet(f"{ROOT}/metadata/sample_metadata.parquet")
SAMPLE_DOSE = {r["sample"]: eval(str(r["drugname_drugconc"]))[0][1]
               for _, r in _sm.iterrows()}

res = {"line": LINE, "design": "one well against its replicate: same treatment, "
       "same plate, same dose, different well. Any separation is well effect.",
       "reference": {"binimetinib_vs_trametinib_deep": 0.8534},
       "pairs": []}
print(f"\n{'replicate-well pair':34s} {'n/well':>7s} {'chord':>7s} {'best single':>12s}")
for dr in DRUGS:
    for p in sorted(set(plate[drug == dr])):
        ss = sorted(set(samp[(drug == dr) & (plate == p)]))
        if len(ss) < 2:
            continue
        # Same dose or it is not a replicate. Taking the first two samples
        # without this check pulled in adagrasib plate8 (0.5 vs 0.05) and
        # plate9 (5.0 vs 0.05), which measure dose AND well and read 0.975,
        # inflating a null that is supposed to contain well alone.
        dose = {s: SAMPLE_DOSE.get(s) for s in ss}
        same = [s for s in ss if dose[s] == dose[ss[0]]]
        if len(same) < 2:
            print(f"skip {dr} {p}: doses {sorted(set(dose.values()))}, not replicates")
            continue
        ss = same
        ia = np.where((drug == dr) & (plate == p) & (samp == ss[0]))[0]
        ib = np.where((drug == dr) & (plate == p) & (samp == ss[1]))[0]
        if min(len(ia), len(ib)) < MIN_CELLS:
            continue
        lab = f"{dr} {p} {ss[0]} vs {ss[1]}"
        r = contrast(ia, ib, lab)
        res["pairs"].append(r)
        print(f"{dr + ' ' + p:34s} {r['n_per_well']:7,} {r['chord_auc']:7.3f} "
              f"{r['best_single_auc']:12.3f}")

a = [r["chord_auc"] for r in res["pairs"]]
if a:
    res["summary"] = {"n_pairs": len(a), "median": round(float(np.median(a)), 4),
                      "min": round(float(min(a)), 4), "max": round(float(max(a)), 4)}
    print(f"\nwell effect over {len(a)} replicate pairs: "
          f"median {np.median(a):.3f}, range {min(a):.3f} to {max(a):.3f}")
    print(f"binimetinib vs trametinib, for comparison: 0.853")
json.dump(res, open(f"{OUTD}/results/tahoe_well_effect.json", "w"), indent=2)
print("\nwrote results/tahoe_well_effect.json")
