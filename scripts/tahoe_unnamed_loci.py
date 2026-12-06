"""What are the unnamed chord members actually measuring?

Resolving the ENSG-only members of the bortezomib chord against Ensembl turned
up two things worth testing rather than asserting.

ENSG00000243004 is MACC1-OT1, a transcript overlapping the MACC1 3' UTR, and
MACC1 is itself a chord member. Both fall. A transcript overlapping a chord
member's 3' UTR is the classic co-quantification trap, so the question is
whether the two travel together per cell or only share a mean direction.
ENSG00000213981 is annotated antisense to MYO3B and at the mean level the two
already separate (the lncRNA moves, MYO3B does not), which makes it the
negative case in the same design.

ENSG00000280441 has no protein-coding neighbour to test against. It sits in the
chr21 acrocentric rDNA region, spans 74 kb, and is the second-ranked member of
the chord refitted without the top 1% by expression. Every rRNA gene inside its
interval reads exactly zero, so it is not sharing reads with them. What remains
worth checking is whether it tracks sequencing depth, which is the signature of
a locus measuring library composition rather than biology.

Design is the same as tahoe_antisense_neighbour.py and for the same reasons:
Spearman WITHIN each class, because a treatment that moves both members makes
them correlate however unrelated they are; and scored against a null matched on
the abundance and detection of the gene being substituted, because two
well-detected sparse transcripts correlate through library size alone. A null
under 30 members is refused rather than reported.
"""
import json

import numpy as np
from scipy import sparse, stats

OUTD = "/media/tansel/PHEAVEN2/GeneChords"
V2 = f"{OUTD}/cache/CVCL_0546_bortezomib_v2"

PAIRS = [
    ("ENSG00000243004", "MACC1", "test: overlaps the MACC1 3' UTR"),
    ("ENSG00000213981", "MYO3B", "test: annotated antisense to MYO3B"),
    ("TALAM1", "MALAT1", "positive control: same locus"),
    ("NEAT1", "MACC1", "negative control: different chromosomes"),
]
DEPTH = ["ENSG00000280441", "ENSG00000287923", "ENSG00000258077",
         "ENSG00000289605", "MALAT1", "HSPA8", "ACTB"]
N_NULL, MIN_NULL = 200, 30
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
Xs = X[sel]
y = z["y"][sel]
tot = np.asarray(Xs.sum(axis=1)).ravel()
tot[tot == 0] = 1
Xn = (sparse.diags(1e4 / tot) @ Xs).tocsc()
Xn.data = np.log1p(Xn.data)
gi = {g: i for i, g in enumerate(genes)}
detect = np.asarray((Xn > 0).sum(axis=0)).ravel() / Xn.shape[0]
mean_expr = np.asarray(Xn.mean(axis=0)).ravel()


def col(i, m):
    return np.asarray(Xn[m, i].todense()).ravel()


def matched_null(i, j, m, n=N_NULL):
    """Correlate i against random stand-ins for j, matched to j."""
    a = col(i, m)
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
    out = [stats.spearmanr(a, col(k, m)).statistic for k in pick]
    out = np.array([v for v in out if np.isfinite(v)])
    return out, len(out)


res = {"n_control": int((y == 0).sum()), "n_treated": int((y == 1).sum()),
       "pairs": [], "depth": []}

print(f"{(y==0).sum()} control, {(y==1).sum()} treated\n")
print("=== neighbour co-quantification test ===")
print(f"{'locus':18s} {'neighbour':10s} {'ctl r':>7s} {'ctl%':>6s} "
      f"{'trt r':>7s} {'trt%':>6s}  verdict")
for a, b, note in PAIRS:
    if a not in gi or b not in gi:
        print(f"{a:18s} {b:10s}  not in the matrix")
        continue
    i, j = gi[a], gi[b]
    rec = {"locus": a, "neighbour": b, "note": note,
           "detect_locus": round(float(detect[i]), 3),
           "detect_neighbour": round(float(detect[j]), 3)}
    v = []
    for cname, m in (("control", y == 0), ("treated", y == 1)):
        x, w = col(i, m), col(j, m)
        if x.std() == 0 or w.std() == 0:
            rec[cname] = {"skipped": "no variance"}
            v.append(None)
            continue
        r = float(stats.spearmanr(x, w).statistic)
        null, nn = matched_null(i, j, m)
        if null.size < MIN_NULL:
            rec[cname] = {"r": round(r, 4), "skipped": f"null too small ({nn})"}
            v.append(None)
            continue
        pct = float((null < r).mean() * 100)
        rec[cname] = {"r": round(r, 4), "percentile_in_null": round(pct, 1),
                      "null_median": round(float(np.median(null)), 4),
                      "null_p95": round(float(np.percentile(null, 95)), 4),
                      "n_null": int(nn)}
        v.append(pct >= 95)
    rec["verdict"] = ("tracks the neighbour in BOTH classes: co-quantification "
                      "or shared regulation" if all(t is True for t in v)
                      else "one class only: not established"
                      if any(t is True for t in v)
                      else "no better than matched random: independent"
                      if any(t is False for t in v) else "could not be tested")
    res["pairs"].append(rec)
    c, t = rec.get("control", {}), rec.get("treated", {})
    print(f"{a:18s} {b:10s} {c.get('r', float('nan')):7.3f} "
          f"{c.get('percentile_in_null', float('nan')):6.1f} "
          f"{t.get('r', float('nan')):7.3f} "
          f"{t.get('percentile_in_null', float('nan')):6.1f}  {rec['verdict']}")

print("\n=== does the locus track sequencing depth? ===")
print(f"{'gene':18s} {'ctl r':>7s} {'trt r':>7s}  reading")
for g in DEPTH:
    if g not in gi:
        print(f"{g:18s}  not in the matrix")
        continue
    i = gi[g]
    rr = {}
    for cname, m in (("control", y == 0), ("treated", y == 1)):
        a = col(i, m)
        rr[cname] = (float(stats.spearmanr(a, np.log1p(tot[m])).statistic)
                     if a.std() > 0 else float("nan"))
    rec = {"gene": g, "detect": round(float(detect[i]), 3),
           "r_depth_control": round(rr["control"], 4),
           "r_depth_treated": round(rr["treated"], 4)}
    hi = max(abs(rr["control"]), abs(rr["treated"]))
    rec["reading"] = ("tracks depth strongly" if hi > 0.5 else
                      "moderate depth coupling" if hi > 0.3 else
                      "little depth coupling")
    res["depth"].append(rec)
    print(f"{g:18s} {rr['control']:7.3f} {rr['treated']:7.3f}  {rec['reading']}")

json.dump(res, open(f"{OUTD}/results/tahoe_unnamed_loci.json", "w"), indent=2)
print("\nDONE")
