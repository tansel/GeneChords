"""Is NEAT1 induction coupled to the heat-shock response, cell by cell?

Both rise under bortezomib. That is compatible with two different stories: one
proteotoxic stress driving paraspeckle assembly and the chaperone programme
together, or two independent responses to the same drug that happen to move in
the same direction. Class means cannot tell them apart, because both stories
predict the same mean. Only the per-cell coupling separates them: if one stress
axis drives both, the treated cells with the largest chaperone response should
be the treated cells with the most NEAT1.

Four design choices carry this, and the test lies without any of them.

**Within class, never pooled.** Bortezomib raises both, so pooling arms makes
them correlate however unrelated they are. Only agreement among cells given the
same condition is evidence. The treated arm is the one that matters, because
that is where the response exists to vary.

**The null is random gene SETS, not random genes.** The chaperone score is a
mean over 10 genes, and averaging suppresses noise, so it correlates with
things better than any single gene would. Comparing it against a single-gene
null would credit that arithmetic to biology. Each null draw is therefore a
set of the same size, matched on abundance and detection, scored identically.

**Raw counts as well as CP10K.** NEAT1 is detected in 94% of cells. Per-cell
scaling means a chaperone surge mechanically depresses every other share, so a
spurious NEGATIVE coupling is the expected artefact here. The raw-count arm is
immune to it, and the two must agree before anything is claimed.

**A held-out chaperone is the positive control.** HSPA1A is removed from the
score and correlated against it. If the coupling machinery cannot detect a
chaperone from other chaperones, it cannot detect anything, and every null
result in the run is uninterpretable. MALAT1 is the comparison that matters
most: another abundant nuclear lncRNA with no paraspeckle role. If MALAT1
couples as strongly as NEAT1, nothing here is about paraspeckles.
"""
import json

import numpy as np
from scipy import sparse, stats

OUTD = "/media/tansel/PHEAVEN2/GeneChords"
V2 = f"{OUTD}/cache/CVCL_0546_bortezomib_v2"

CHAP = ["HSPA8", "HSP90AA1", "HSP90AB1", "HSPH1", "HSPD1", "DNAJB1",
        "HSPA1B", "BAG3", "CHORDC1", "DNAJA1"]
HELD_OUT = "HSPA1A"                      # positive control, not in the score
TARGETS = ["NEAT1", "MALAT1", "NORAD", "KCNQ1OT1", "7SK", "MT-RNR1", "ACTB"]
N_NULL = 200
MIN_NULL = 30

rng = np.random.default_rng(0)

z = np.load(f"{V2}_meta.npz", allow_pickle=True)
genes = z["genes"].astype(str)
X = sparse.load_npz(f"{V2}_X.npz")

pos = np.where(z["y"] == 1)[0]
keep = [pos]
for p in np.unique(z["plates"][pos]):
    c = np.where((z["y"] == 0) & (z["plates"] == p))[0]
    if len(c):
        keep.append(rng.choice(c, min(int((z["plates"][pos] == p).sum()), len(c)),
                               replace=False))
sel = rng.permutation(np.concatenate(keep))
Xs = X[sel].tocsc()
y = z["y"][sel]
gi = {g: i for i, g in enumerate(genes)}

tot = np.asarray(Xs.sum(axis=1)).ravel()
tot[tot == 0] = 1
Xcp = (sparse.diags(1e4 / tot) @ Xs).tocsc()
Xcp.data = np.log1p(Xcp.data)
Xraw = Xs.copy().tocsc()
Xraw.data = np.log1p(Xraw.data)

detect = np.asarray((Xcp > 0).sum(axis=0)).ravel() / Xcp.shape[0]
mean_expr = np.asarray(Xcp.mean(axis=0)).ravel()

chap_ix = [gi[g] for g in CHAP if g in gi]
missing = [g for g in CHAP if g not in gi]


def score(M, ix, mask):
    """Mean over a gene set, per cell."""
    return np.asarray(M[mask][:, ix].todense()).mean(axis=1)


def col(M, i, mask):
    return np.asarray(M[mask, i].todense()).ravel()


def null_sets(M, mask, target_i, k, n=N_NULL):
    """Correlate the target against random gene SETS matched to the chaperones.

    Matching each member on abundance and detection, and keeping the set size
    identical, is what makes the comparison fair: a mean over k genes is
    smoother than one gene, and that smoothing must be present in the null.
    """
    pool = []
    for j in chap_ix:
        ok = (np.abs(detect - detect[j]) < 0.15) & \
             (np.abs(mean_expr - mean_expr[j]) < 0.5 * max(mean_expr[j], 0.01))
        cand = np.where(ok)[0]
        pool.append(cand[~np.isin(cand, chap_ix + [target_i])])
    if min(len(p) for p in pool) < 3:
        return np.array([]), 0
    a = col(M, target_i, mask)
    out = []
    for _ in range(n):
        ix = [int(rng.choice(p)) for p in pool]
        r = stats.spearmanr(a, np.asarray(M[mask][:, ix].todense()).mean(axis=1))
        if np.isfinite(r.statistic):
            out.append(float(r.statistic))
    return np.array(out), len(out)


def one(name, arm, M, mask):
    if name not in gi:
        return None
    i = gi[name]
    a = col(M, i, mask)
    s = score(M, chap_ix, mask)
    if a.std() == 0 or s.std() == 0:
        return {"gene": name, "arm": arm, "skipped": "no variance"}
    r = float(stats.spearmanr(a, s).statistic)
    null, n_null = null_sets(M, mask, i, len(chap_ix))
    rec = {"gene": name, "arm": arm, "r": round(r, 4),
           "detect": round(float(detect[i]), 3), "n_cells": int(mask.sum())}
    if n_null < MIN_NULL:
        rec["skipped"] = f"null too small ({n_null})"
        return rec
    rec.update(null_median=round(float(np.median(null)), 4),
               null_p95=round(float(np.percentile(null, 95)), 4),
               null_p5=round(float(np.percentile(null, 5)), 4),
               percentile=round(float((null < r).mean() * 100), 1),
               n_null=int(n_null))
    return rec


res = {"chaperone_set": [g for g in CHAP if g in gi], "missing": missing,
       "held_out_positive_control": HELD_OUT,
       "n_control": int((y == 0).sum()), "n_treated": int((y == 1).sum()),
       "results": []}

print(f"chaperone score over {len(chap_ix)} genes"
      + (f" (missing {missing})" if missing else ""))
print(f"{(y==0).sum()} control, {(y==1).sum()} treated\n")

for norm, M in (("CP10K", Xcp), ("raw", Xraw)):
    print(f"--- {norm} ---")
    print(f"{'gene':10s} {'arm':8s} {'r':>7s} {'null med':>9s} "
          f"{'p95':>7s} {'pct':>6s}")
    for name in [HELD_OUT] + TARGETS:
        for arm, mask in (("control", y == 0), ("treated", y == 1)):
            rec = one(name, arm, M, mask)
            if rec is None:
                continue
            rec["norm"] = norm
            res["results"].append(rec)
            if "percentile" in rec:
                print(f"{name:10s} {arm:8s} {rec['r']:7.3f} "
                      f"{rec['null_median']:9.3f} {rec['null_p95']:7.3f} "
                      f"{rec['percentile']:6.1f}")
            else:
                print(f"{name:10s} {arm:8s} {rec.get('r','-'):>7} "
                      f"{rec.get('skipped','')}")
    print()

json.dump(res, open(f"{OUTD}/results/tahoe_neat1_chaperone.json", "w"), indent=2)
print("DONE")
