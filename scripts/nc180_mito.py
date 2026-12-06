"""Does the non-coding chord ride on the mitochondrial rRNAs?

MT-RNR1 and MT-RNR2 are Mt_rRNA, which is non-coding by biotype, and this paper
already reports that they and MALAT1 absorb almost 10% of all counts on this
line and supply the best single gene for every immune-drug contrast tested. So
'a chord with the protein-coding genes removed still separates' is not worth
reporting until the mitochondrial transcripts are removed as well: otherwise
the result may be two rRNAs wearing the non-coding label.

Same protocol and same arms as tahoe_noncoding_chord_180.py, with MT- removed,
plus the membership of each chord so the answer can be read rather than
inferred.
"""
import json, time
import numpy as np
from scipy import sparse
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

OUTD = "/media/tansel/PHEAVEN2/GeneChords"
CACHE2 = f"{OUTD}/cache/CVCL_0546_bortezomib_v2"
SEEDS = [0, 1, 2]
t0 = time.time()
def log(m): print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)

z = np.load(f"{CACHE2}_meta.npz", allow_pickle=True)
genes = z["genes"].astype(str); y = z["y"].astype(int); plates = z["plates"]
X = sparse.load_npz(f"{CACHE2}_X.npz")
rng = np.random.default_rng(0)
pos = np.where(y == 1)[0]; keep = [pos]
for p in np.unique(plates[pos]):
    c = np.where((y == 0) & (plates == p))[0]
    if len(c):
        keep.append(rng.choice(c, min(int((plates[pos] == p).sum()), len(c)), replace=False))
sel = np.sort(np.concatenate(keep)); X, y = X[sel], y[sel]
tot = np.asarray(X.sum(axis=1)).ravel(); tot[tot == 0] = 1
Xn = sparse.diags(1e4/tot) @ X; Xn.data = np.log1p(Xn.data)
bmap = np.load(f"{OUTD}/gene_biotypes.npz", allow_pickle=True)
bt = dict(zip(bmap["genes"].astype(str), bmap["biotype"].astype(str)))
biot = np.array([bt.get(g, "") for g in genes])
detect = np.asarray((Xn > 0).mean(axis=0)).ravel()
cand = detect >= 0.01
mito = np.array([g.startswith("MT-") for g in genes])
noncod = cand & (biot != "protein_coding") & (biot != "")
log(f"non-coding candidates {noncod.sum():,}; of those mitochondrial "
    f"{(noncod & mito).sum()}: {list(genes[noncod & mito])}")
Xd = np.asarray(Xn.todense())

def run(cols, k, seed, fixed=None):
    tr, te = train_test_split(np.arange(len(y)), test_size=0.4, stratify=y,
                              random_state=seed)
    if fixed is None:
        sub = Xd[np.ix_(tr, cols)]
        n1 = int(y[tr].sum()); n0 = len(tr)-n1
        a = np.empty(len(cols))
        for j in range(sub.shape[1]):
            r = rankdata(sub[:, j]); a[j] = (r[y[tr]==1].sum()-n1*(n1+1)/2)/(n1*n0)
        pick = np.asarray(cols)[np.argsort(-np.abs(a-0.5))[:k]]
    else:
        pick = np.asarray(fixed)
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    m.fit(Xd[np.ix_(tr, pick)], y[tr])
    return roc_auc_score(y[te], m.predict_proba(Xd[np.ix_(te, pick)])[:,1]), pick

res = {}
for label, mask, k in [("non-coding, k=180", noncod, 180),
                       ("non-coding no MT, k=180", noncod & ~mito, 180),
                       ("non-coding no MT, k=60", noncod & ~mito, 60)]:
    cols = np.where(mask)[0]
    v, picks = [], None
    for s in SEEDS:
        a, picks = run(cols, k, s); v.append(a)
    res[label] = {"mean": round(float(np.mean(v)),4), "sd": round(float(np.std(v)),4),
                  "n_candidates": int(len(cols)),
                  "top20_last_seed": [str(genes[c]) for c in picks[:20]]}
    log(f"{label:<26} {np.mean(v):.4f} (sd {np.std(v):.4f})")
    log(f"   top: {', '.join(str(genes[c]) for c in picks[:12])}")
json.dump(res, open(f"{OUTD}/results/tahoe_noncoding_chord_180_mito.json","w"), indent=2)
log("wrote results/tahoe_noncoding_chord_180_mito.json")
