"""E10a of the micropeptides plan: the protein-coding members of the bortezomib chord.

The UTR ORF test (E10) asks whether the protein-coding chord members carry more
upstream or downstream ORFs with translation evidence than matched coding genes.
The published chord (all features, k=60, Methods 4.5) was never saved beyond its
top 15, so this reruns the protocol of tahoe_noncoding_members.py unchanged
(plate-matched control draw with seed 0, three 60/40 stratified splits,
univariate AUC ranking on the training split only, L2 logistic on
standard-scaled values, AUC on the held-out 40%) over all features detected in
at least 1% of cells, and writes every protein-coding candidate with its
detection, mean log-normalised expression, and training-split AUC and rank in
each seed.

CHECK FIRST. The same two published arms must reproduce to within 0.002, as in
E1. If either misses, no member file is written.

Sets: protein-coding genes in the all-feature top 60 in at least two of three
seeds (primary) and in the top 180 in at least two of three seeds (secondary).
The universe is every protein-coding candidate.
"""
import json, os, time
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
MIN_DETECT = 0.01          # a feature must be seen in >=1% of cells to be a candidate
t0 = time.time()
def log(m): print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)

z = np.load(f"{CACHE2}_meta.npz", allow_pickle=True)
genes = z["genes"].astype(str)
y = z["y"].astype(int)
plates = z["plates"]
X = sparse.load_npz(f"{CACHE2}_X.npz")
log(f"{X.shape[0]:,} cells x {X.shape[1]:,} genes, {y.sum():,} treated")

# Plate-matched control draw, the same construction as the payload.
rng = np.random.default_rng(0)
pos = np.where(y == 1)[0]
keep = [pos]
for p in np.unique(plates[pos]):
    c = np.where((y == 0) & (plates == p))[0]
    if len(c):
        keep.append(rng.choice(c, min(int((plates[pos] == p).sum()), len(c)),
                               replace=False))
sel = np.sort(np.concatenate(keep))
X, y = X[sel], y[sel]
log(f"plate-matched: {X.shape[0]:,} cells, {y.sum():,} treated")

tot = np.asarray(X.sum(axis=1)).ravel(); tot[tot == 0] = 1
Xn = sparse.diags(1e4 / tot) @ X
Xn.data = np.log1p(Xn.data)

bmap = np.load(f"{OUTD}/gene_biotypes.npz", allow_pickle=True)
bt = dict(zip(bmap["genes"].astype(str), bmap["biotype"].astype(str)))
biot = np.array([bt.get(g, "") for g in genes])

detect = np.asarray((Xn > 0).mean(axis=0)).ravel()
cand = detect >= MIN_DETECT
coding = biot == "protein_coding"
noncod = cand & ~coding & (biot != "")     # unresolved biotype is not counted as non-coding
lncrna = cand & (biot == "lncRNA")
log(f"candidates at >={MIN_DETECT:.0%} detection: {cand.sum():,} total, "
    f"{(cand & coding).sum():,} coding, {noncod.sum():,} non-coding, "
    f"{lncrna.sum():,} lncRNA")

Xd = np.asarray(Xn.todense())


def auc_split(cols, k, seed, fixed=None):
    """Select on train, fit on train, score on the other 40%.

    `fixed` bypasses selection and uses the given columns, which is how the
    subset arm keeps a chord chosen on the full feature space.
    """
    tr, te = train_test_split(np.arange(len(y)), test_size=0.4,
                              stratify=y, random_state=seed)
    if fixed is None:
        sub = Xd[np.ix_(tr, cols)]
        n1 = int(y[tr].sum()); n0 = len(tr) - n1
        a = np.empty(len(cols))
        for j in range(sub.shape[1]):
            r = rankdata(sub[:, j])
            a[j] = (r[y[tr] == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
        pick = np.asarray(cols)[np.argsort(-np.abs(a - 0.5))[:k]]
    else:
        pick = np.asarray(fixed)
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    m.fit(Xd[np.ix_(tr, pick)], y[tr])
    return roc_auc_score(y[te], m.predict_proba(Xd[np.ix_(te, pick)])[:, 1]), pick


allc = np.where(cand)[0]
ncc = np.where(noncod)[0]
mean_expr = np.asarray(Xn.mean(axis=0)).ravel()

PUBLISHED = {"all features, k=60": 0.9787, "non-coding, k=180": 0.9674}
TOL = 0.002


def ranked(cols, seed):
    """Training-split AUC of every column, and the held-out AUC of the top 180."""
    tr, te = train_test_split(np.arange(len(y)), test_size=0.4,
                              stratify=y, random_state=seed)
    sub = Xd[np.ix_(tr, cols)]
    n1 = int(y[tr].sum()); n0 = len(tr) - n1
    a = np.empty(len(cols))
    for j in range(sub.shape[1]):
        r = rankdata(sub[:, j])
        a[j] = (r[y[tr] == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    order = np.argsort(-np.abs(a - 0.5))
    return a, order, tr, te


def heldout(pick, tr, te):
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    m.fit(Xd[np.ix_(tr, pick)], y[tr])
    return roc_auc_score(y[te], m.predict_proba(Xd[np.ix_(te, pick)])[:, 1])


check = {}
for label, cols, k in [("all features, k=60", allc, 60), ("non-coding, k=180", ncc, 180)]:
    v = []
    for s in SEEDS:
        a, order, tr, te = ranked(cols, s)
        v.append(heldout(np.asarray(cols)[order[:k]], tr, te))
    check[label] = {"mean": round(float(np.mean(v)), 4), "published": PUBLISHED[label]}
    log(f"check {label:<22} {np.mean(v):.4f} (published {PUBLISHED[label]})")
bad = [l for l, c in check.items() if abs(c["mean"] - c["published"]) > TOL]
if bad:
    json.dump({"check": check, "failed": bad},
              open(f"{OUTD}/results/tahoe_coding_members_FAILED_CHECK.json", "w"), indent=2)
    raise SystemExit(f"ABORT: did not reproduce {bad}; no member file written")

cod = np.where(cand & coding)[0]
per_seed, rows = {}, {int(c): {} for c in cod}
cnt = {60: {}, 180: {}}
for s in SEEDS:
    a, order, tr, te = ranked(allc, s)
    rank = np.empty(len(allc), int); rank[order] = np.arange(1, len(allc) + 1)
    pos_of = {int(c): i for i, c in enumerate(allc)}
    per_seed[str(s)] = {}
    for k in (60, 180):
        top = [int(allc[i]) for i in order[:k]]
        per_seed[str(s)][f"top{k}_all"] = [genes[c] for c in top]
        per_seed[str(s)][f"heldout_auc_k{k}"] = round(float(heldout(allc[order[:k]], tr, te)), 4)
        for c in top:
            if coding[c]:
                cnt[k][genes[c]] = cnt[k].get(genes[c], 0) + 1
    for c in cod:
        i = pos_of[int(c)]
        rows[int(c)][f"auc_seed{s}"] = round(float(a[i]), 4)
        rows[int(c)][f"rank_seed{s}"] = int(rank[i])
    log(f"seed {s}: k60 {per_seed[str(s)]['heldout_auc_k60']}, k180 {per_seed[str(s)]['heldout_auc_k180']}")

cands = [{"gene": genes[c], "detect": round(float(detect[c]), 5),
          "mean_lognorm": round(float(mean_expr[c]), 5),
          "n_seeds_top60": cnt[60].get(genes[c], 0), "n_seeds_top180": cnt[180].get(genes[c], 0),
          **rows[c]} for c in cod]
res = {"task": "E10a micropeptides: protein-coding members of the bortezomib chord",
       "cell_line": "CVCL_0546 (SW480)", "drug": "bortezomib", "control": "DMSO, plate-matched",
       "min_detect": MIN_DETECT, "n_coding_candidates": int(len(cod)), "seeds": SEEDS,
       "reproduction_check": check, "per_seed": per_seed,
       "primary_k60_2of3": sorted(g for g, n in cnt[60].items() if n >= 2),
       "secondary_k180_2of3": sorted(g for g, n in cnt[180].items() if n >= 2),
       "union_k60": sorted(cnt[60]), "candidates": cands}
json.dump(res, open(f"{OUTD}/results/tahoe_coding_members.json", "w"), indent=1)
log(f"wrote results/tahoe_coding_members.json: k60 2of3 {len(res['primary_k60_2of3'])}, "
    f"k180 2of3 {len(res['secondary_k180_2of3'])}, {len(cod)} coding candidates")
