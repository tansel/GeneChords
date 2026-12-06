"""E1 of the micropeptides plan: the members of the non-coding bortezomib chord.

tahoe_noncoding_chord_180.py reported the AUCs of the non-coding chord but never
saved which genes it chose, and the sORF lookup needs the genes. This reruns the
same protocol unchanged (Methods 4.5: plate-matched control draw with seed 0,
three 60/40 stratified splits, univariate AUC ranking on the training split
only, L2 logistic on standard-scaled values, AUC on the held-out 40%) and writes
out, for every one of the 1,253 non-coding candidates: its biotype, detection
rate, mean log-normalised expression on the plate-matched cells, and its
training-split AUC and rank in each seed.

CHECK FIRST. The run must reproduce the published arms, all features at k=60
(0.9787) and non-coding at k=180 (0.9674), to within 0.002. If either misses,
it writes no member file and exits non-zero.

Candidate sets for the lookup: members of the top 180 in at least two of three
seeds (primary) and in any seed (union). The null pool is the other candidates.
Detection and mean expression are computed on all plate-matched cells; they are
used only to match the null, never to select.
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
              open(f"{OUTD}/results/tahoe_noncoding_members_FAILED_CHECK.json", "w"), indent=2)
    raise SystemExit(f"ABORT: did not reproduce {bad}; no member file written")

per_seed, rows = {}, {int(c): {} for c in ncc}
for s in SEEDS:
    a, order, tr, te = ranked(ncc, s)
    rank = np.empty(len(ncc), int); rank[order] = np.arange(1, len(ncc) + 1)
    top = [genes[ncc[i]] for i in order[:180]]
    per_seed[str(s)] = {"top180": top,
                        "heldout_auc": round(float(heldout(ncc[order[:180]], tr, te)), 4)}
    for i, c in enumerate(ncc):
        rows[int(c)][f"auc_seed{s}"] = round(float(a[i]), 4)
        rows[int(c)][f"rank_seed{s}"] = int(rank[i])

count = {}
for s in per_seed.values():
    for g in s["top180"]:
        count[g] = count.get(g, 0) + 1
primary = sorted(g for g, n in count.items() if n >= 2)
union = sorted(count)
cands = [{"gene": genes[c], "biotype": biot[c],
          "detect": round(float(detect[c]), 5), "mean_lognorm": round(float(mean_expr[c]), 5),
          "n_seeds_top180": count.get(genes[c], 0), **rows[c]} for c in ncc]
res = {"task": "E1 micropeptides: non-coding bortezomib chord members",
       "cell_line": "CVCL_0546 (SW480)", "drug": "bortezomib", "control": "DMSO, plate-matched",
       "min_detect": MIN_DETECT, "n_noncoding_candidates": int(len(ncc)), "k": 180,
       "seeds": SEEDS, "reproduction_check": check, "per_seed": per_seed,
       "primary_set_2of3": primary, "union_set": union,
       "n_primary": len(primary), "n_union": len(union), "candidates": cands}
json.dump(res, open(f"{OUTD}/results/tahoe_noncoding_members.json", "w"), indent=1)
log(f"wrote results/tahoe_noncoding_members.json: {len(primary)} in 2 of 3 seeds, "
    f"{len(union)} in any, {len(ncc)} candidates")
