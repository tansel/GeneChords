"""The well floor at the SAME cell counts the paper's contrasts used.

Comparing a 4,000-cell floor to a 600-cell survey figure would be the mistake
this whole series keeps finding: adagrasib moved 0.674 to 0.909 on cell count
alone. So the floor is recomputed at matched n before any comparison is drawn.
"""
import json
import numpy as np
from scipy import sparse
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

C = "/media/tansel/PHEAVEN2/GeneChords/cache/well_effect"
OUT = "/media/tansel/PHEAVEN2/GeneChords/results/tahoe_well_floor_by_n.json"
genes = np.load(f"{C}/genes.npy", allow_pickle=True).astype(str)
z = np.load(f"{C}/meta.npz", allow_pickle=True)
drug, plate, samp = (z[k].astype(str) for k in ("drug", "plate", "sample"))
X = sparse.load_npz(f"{C}/X.npz").tocsr()
rng = np.random.default_rng(0)
TOPK, SEEDS = 60, [0, 1, 2]


def norm(M):
    c = np.asarray(M.sum(axis=1)).ravel(); c[c == 0] = 1
    Y = sparse.diags(1e4 / c) @ M; Y.data = np.log1p(Y.data); return Y.tocsc()


def blocked(Xn, tr, ytr, n1, n0, block=4000):
    Xtr = Xn[tr]; out = np.empty(Xn.shape[1])
    for lo in range(0, Xn.shape[1], block):
        b = np.asarray(Xtr[:, lo:lo+block].todense())
        r = rankdata(b, axis=0)
        out[lo:lo+block] = (r[ytr == 1].sum(0) - n1*(n1+1)/2.0)/(n1*n0)
    return out


def one(ia, ib, k):
    if min(len(ia), len(ib)) < k:
        return None
    ia = rng.choice(ia, k, replace=False); ib = rng.choice(ib, k, replace=False)
    idx = np.concatenate([ib, ia]); y = np.r_[np.zeros(k, int), np.ones(k, int)]
    Xn = norm(X[idx]); a = []
    for s in SEEDS:
        tr, te = train_test_split(np.arange(len(y)), test_size=0.4,
                                  stratify=y, random_state=s)
        n1, n0 = int(y[tr].sum()), int(len(tr)-y[tr].sum())
        ua = blocked(Xn, tr, y[tr], n1, n0)
        top = np.argsort(-np.abs(ua-0.5))[:TOPK]
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        m.fit(np.asarray(Xn[tr][:, top].todense()), y[tr])
        a.append(roc_auc_score(y[te], m.predict_proba(
            np.asarray(Xn[te][:, top].todense()))[:, 1]))
    return float(np.mean(a))


pairs = []
for p in sorted(set(plate[drug == "DMSO_TF"])):
    ss = sorted(set(samp[(drug == "DMSO_TF") & (plate == p)]))
    if len(ss) < 2:
        continue
    pairs.append((p,
                  np.where((drug == "DMSO_TF") & (plate == p) & (samp == ss[0]))[0],
                  np.where((drug == "DMSO_TF") & (plate == p) & (samp == ss[1]))[0]))

res = {"design": "vehicle well against its replicate vehicle well, same plate, "
                 "at matched cell counts", "by_n": {}}
print(f"{'cells/side':>10s} {'pairs':>6s} {'median':>7s} {'min':>6s} {'max':>6s}")
for k in (300, 600, 1200, 2400, 4000):
    vals = [v for v in (one(a, b, k) for _, a, b in pairs) if v is not None]
    if not vals:
        continue
    res["by_n"][k] = {"n_pairs": len(vals), "median": round(float(np.median(vals)), 4),
                      "min": round(float(min(vals)), 4), "max": round(float(max(vals)), 4)}
    print(f"{k:10,} {len(vals):6d} {np.median(vals):7.3f} {min(vals):6.3f} {max(vals):6.3f}")
json.dump(res, open(OUT, "w"), indent=2)
print("\nwrote", OUT)
