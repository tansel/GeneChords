"""Can a chord separate the drug with every protein-coding gene removed?

The paper already reports one version of this: refitting on the 274 GENCODE
lncRNAs detected in at least 5% of cells gives 0.923 against the full chord's
0.978. That is narrower than the question in three ways. It is lncRNA only, so
pseudogenes, snRNA, snoRNA and the rest of the non-coding transcriptome are
excluded along with the coding genes. It is sixty genes, where the full-feature
chord gains a little at 180. And it is a refit from scratch, which asks whether
non-coding features CAN separate, not how much of a fitted chord's power its
non-coding members carry. Those are different questions and this runs both.

SIX ARMS, all on the plate-matched bortezomib contrast, all by the protocol in
Methods 4.5: three 60/40 stratified splits, features ranked by univariate AUC
on the training split alone, L2 logistic on standard-scaled training values,
AUC on the other 40%.

  1,2  all features at k=60 and k=180        the baseline
  3    lncRNA only at k=60                   REPRODUCES the published 0.923
  4,5  non-coding at k=60 and k=180          the question, all non-coding
       biotypes rather than lncRNA alone
  6    the 180-gene chord with its coding members deleted and weights refit on
       the survivors, which is the literal form of the question

ARMS 1 AND 3 ARE THE CHECK. If this file cannot reproduce 0.978 and 0.923 from
the published runs, its other numbers mean nothing and the run should be
discarded rather than reported.

Biotypes come from a map built on the laptop by bioask.loci and shipped with
this script, so the definition of non-coding is the same one the class sweeps
used rather than a second copy that can drift.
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
lnc = np.where(lncrna)[0]
res = {"min_detect": MIN_DETECT, "n_candidates": int(cand.sum()),
       "n_coding": int((cand & coding).sum()), "n_noncoding": int(noncod.sum()),
       "n_lncrna": int(lncrna.sum()), "arms": {}}

ARMS = [("all features, k=60", allc, 60), ("all features, k=180", allc, 180),
        ("lncRNA only, k=60", lnc, 60),
        ("non-coding, k=60", ncc, 60), ("non-coding, k=180", ncc, 180)]
for label, cols, k in ARMS:
    if len(cols) < k:
        log(f"{label}: only {len(cols)} candidates, skipped"); continue
    v = [auc_split(cols, k, s)[0] for s in SEEDS]
    res["arms"][label] = {"mean": round(float(np.mean(v)), 4),
                          "sd": round(float(np.std(v)), 4),
                          "values": [round(float(x), 4) for x in v],
                          "n_candidates": int(len(cols)), "k": k}
    log(f"{label:<24} {np.mean(v):.4f} (sd {np.std(v):.4f})")

# Arm 6: the fitted 180-gene chord with its coding members deleted.
vals, frac = [], []
for s in SEEDS:
    _, pick = auc_split(allc, 180, s)
    surv = [c for c in pick if noncod[c]]
    frac.append(len(surv) / len(pick))
    if len(surv) < 2:
        continue
    vals.append(auc_split(None, None, s, fixed=surv)[0])
if vals:
    res["arms"]["the 180 chord, coding members deleted"] = {
        "mean": round(float(np.mean(vals)), 4), "sd": round(float(np.std(vals)), 4),
        "values": [round(float(x), 4) for x in vals],
        "noncoding_fraction_of_chord": round(float(np.mean(frac)), 3),
        "n_surviving_mean": round(float(np.mean(frac)) * 180, 1)}
    log(f"{'180 chord minus coding':<24} {np.mean(vals):.4f} "
        f"({np.mean(frac):.1%} of members survive)")

# A size-matched random non-coding set, so 'non-coding can do it' is not just
# 'any 180 detected features can do it'.
rv = []
for s in SEEDS:
    r = np.random.default_rng(1000 + s).choice(ncc, 180, replace=False)
    rv.append(auc_split(None, None, s, fixed=r)[0])
res["arms"]["random 180 non-coding"] = {"mean": round(float(np.mean(rv)), 4),
                                        "sd": round(float(np.std(rv)), 4),
                                        "values": [round(float(x), 4) for x in rv]}
log(f"{'random 180 non-coding':<24} {np.mean(rv):.4f}")

json.dump(res, open(f"{OUTD}/results/tahoe_noncoding_chord_180.json", "w"), indent=2)
log("wrote results/tahoe_noncoding_chord_180.json")
