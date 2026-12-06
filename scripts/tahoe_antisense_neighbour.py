"""Is an antisense lncRNA reporting its own biology, or its neighbour's promoter?

A divergent or antisense transcript shares regulatory sequence with the coding
gene it sits next to, so its level often just tracks that gene's promoter
activity. If that is what is happening here, the lncRNA is not an independent
finding and should not be interpreted as one. PROX1 is already in the coding
chord's down block, which is what raised the question.

Two design choices carry this test, and without either one it lies.

**Correlate WITHIN a class, never across.** If bortezomib lowers both PROX1 and
PROX1-AS1, then pooling treated and control cells makes them correlate no
matter how unrelated they are, because the treatment moved both. Only the
correlation among cells that received the SAME condition says anything about
whether the two transcripts travel together. Both classes are reported, and a
pair only counts if it holds in both.

**Score against an abundance-matched null, not against zero.** In sparse
single-cell data two well-detected transcripts correlate through library size
and detection depth alone. So each lncRNA is also correlated against random
genes matched on mean expression and detection rate, and the pair is judged by
where it falls in ITS OWN null, not by the raw r. This is the noise floor the
claim needs.

Positive controls are built in: MALAT1/TALAM1 and DLEU1/DLEU2 are the same
locus and MUST come out high. If they do not, the test has no power and every
null result in it is uninterpretable.
"""
import json

import numpy as np
from scipy import sparse, stats

OUTD = "/media/tansel/PHEAVEN2/GeneChords"
V2 = f"{OUTD}/cache/CVCL_0546_bortezomib_v2"

# The antisense/divergent transcripts under suspicion, with their neighbour.
PAIRS = [
    ("PROX1-AS1", "PROX1"),
    ("PAX8-AS1", "PAX8"),
    ("SPRY4-AS1", "SPRY4"),
    ("GABPB1-AS1", "GABPB1"),
    ("SLC38A4-AS1", "SLC38A4"),
    ("TMEM161B-DT", "TMEM161B"),
]
# Same locus. These must score high or the test has no power.
POSITIVE = [("TALAM1", "MALAT1"), ("DLEU1", "DLEU2")]
# Different chromosomes, no shared regulation. These must score low.
NEGATIVE = [("NEAT1", "PROX1"), ("MALAT1", "PAX8")]

N_NULL = 200
rng = np.random.default_rng(0)

z = np.load(f"{V2}_meta.npz", allow_pickle=True)
genes = z["genes"].astype(str)
X = sparse.load_npz(f"{V2}_X.npz")

# Same plate-matched selection the chord used, so this describes the same cells.
pos = np.where(z["y"] == 1)[0]
keep = [pos]
for p in np.unique(z["plates"][pos]):
    c = np.where((z["y"] == 0) & (z["plates"] == p))[0]
    if len(c):
        keep.append(rng.choice(c, min(int((z["plates"][pos] == p).sum()), len(c)),
                               replace=False))
sel = rng.permutation(np.concatenate(keep))
Xs = X[sel]
y = z["y"][sel]

tot = np.asarray(Xs.sum(axis=1)).ravel()
tot[tot == 0] = 1
Xn = sparse.diags(1e4 / tot) @ Xs
Xn.data = np.log1p(Xn.data)
Xn = Xn.tocsc()
gi = {g: i for i, g in enumerate(genes)}

mean_expr = np.asarray(Xn.mean(axis=0)).ravel()
detect = np.asarray((Xn > 0).sum(axis=0)).ravel() / Xn.shape[0]


def col(i, mask):
    return np.asarray(Xn[mask, i].todense()).ravel()


MIN_NULL = 30


def matched_null(i, j, mask, n=N_NULL):
    """Correlate the lncRNA against random stand-ins for its NEIGHBOUR.

    The null must match the gene being SUBSTITUTED, which is the neighbour,
    not the lncRNA. Matching on the lncRNA instead asks a different and
    useless question, and it fails loudly on abundant transcripts: MALAT1 is
    detected in every cell, so a null matched to MALAT1 found two genes with
    a median r of -0.136, against which MALAT1's r of 0.019 with PAX8 scored
    the 100th percentile. A negative control read as a positive.

    The negative median is the compositional effect in correlation space. A
    transcript taking a large share of every library forces every other share
    down, so an abundant gene anti-correlates with most of the transcriptome
    for arithmetic reasons. Matching the null to the neighbour puts that same
    pressure on the null genes, so it cancels.

    Tolerance widens in steps and the count is returned, because a percentile
    against one draw is not a percentile. Callers must refuse a small null
    rather than report it.
    """
    a = col(i, mask)
    for dtol, mtol in ((0.05, 0.2), (0.10, 0.5), (0.20, 1.0), (0.40, None)):
        ok = np.abs(detect - detect[j]) < dtol
        if mtol is not None:
            ok &= np.abs(mean_expr - mean_expr[j]) < mtol * max(mean_expr[j], 0.01)
        cand = np.where(ok)[0]
        cand = cand[(cand != i) & (cand != j)]
        if len(cand) >= MIN_NULL:
            break
    if len(cand) < MIN_NULL:
        return np.array([]), len(cand)
    pick = rng.choice(cand, min(n, len(cand)), replace=False)
    out = [stats.spearmanr(a, col(k, mask)).statistic for k in pick]
    out = np.array([v for v in out if np.isfinite(v)])
    return out, len(out)


def one(lnc, nbr, label):
    if lnc not in gi or nbr not in gi:
        return {"lncRNA": lnc, "neighbour": nbr, "kind": label,
                "skipped": "not in the matrix"}
    i, j = gi[lnc], gi[nbr]
    rec = {"lncRNA": lnc, "neighbour": nbr, "kind": label,
           "detect_lncRNA": round(float(detect[i]), 3),
           "detect_neighbour": round(float(detect[j]), 3)}
    verdicts = []
    for cname, mask in (("control", y == 0), ("treated", y == 1)):
        a, b = col(i, mask), col(j, mask)
        if a.std() == 0 or b.std() == 0:
            rec[cname] = {"skipped": "no variance in this class"}
            verdicts.append(None)
            continue
        r = float(stats.spearmanr(a, b).statistic)
        null, n_null = matched_null(i, j, mask)
        if null.size < MIN_NULL:
            # Refuse rather than report a percentile against a handful of
            # draws. This is how the first run made a null of one gene look
            # like a passing positive control.
            rec[cname] = {"r": round(r, 4),
                          "skipped": f"null too small ({n_null} genes)"}
            verdicts.append(None)
            continue
        pct = float((null < r).mean() * 100)
        rec[cname] = {"r": round(r, 4),
                      "null_median": round(float(np.median(null)), 4),
                      "null_p95": round(float(np.percentile(null, 95)), 4),
                      "percentile_in_null": round(pct, 1),
                      "n_null": int(n_null), "n_cells": int(mask.sum())}
        verdicts.append(pct >= 95)
    if all(v is True for v in verdicts):
        rec["verdict"] = "tracks the neighbour in BOTH classes: promoter readout"
    elif any(v is True for v in verdicts):
        rec["verdict"] = "tracks in one class only: not established"
    elif any(v is False for v in verdicts):
        rec["verdict"] = "no better than abundance-matched random: independent"
    else:
        rec["verdict"] = "could not be tested"
    return rec


res = {"n_cells": int(Xs.shape[0]),
       "n_control": int((y == 0).sum()), "n_treated": int((y == 1).sum()),
       "note": ("Spearman within class. A pair counts as a promoter readout "
                "only if it beats its abundance-matched null in BOTH classes."),
       "results": []}

print(f"{Xs.shape[0]} cells, {(y==0).sum()} control, {(y==1).sum()} treated\n")
print(f"{'lncRNA':14s} {'neighbour':12s} {'ctl r':>7s} {'ctl %':>6s} "
      f"{'trt r':>7s} {'trt %':>6s}  verdict")
for lst, label in ((POSITIVE, "positive control"), (PAIRS, "test"),
                   (NEGATIVE, "negative control")):
    for lnc, nbr in lst:
        r = one(lnc, nbr, label)
        res["results"].append(r)
        if r.get("skipped"):
            print(f"{lnc:14s} {nbr:12s}  {r['skipped']}")
            continue
        c, t = r.get("control", {}), r.get("treated", {})
        print(f"{lnc:14s} {nbr:12s} {c.get('r', float('nan')):7.3f} "
              f"{c.get('percentile_in_null', float('nan')):6.1f} "
              f"{t.get('r', float('nan')):7.3f} "
              f"{t.get('percentile_in_null', float('nan')):6.1f}  {r['verdict']}")

json.dump(res, open(f"{OUTD}/results/tahoe_antisense_neighbour.json", "w"), indent=2)
print("\nDONE")
