"""Are there gene pairs that cancel each other, and does the pair still read?

The question behind this is the paper's own thesis at its smallest scale. A
chord works because a combination separates where its members do not. The
minimal case is two genes: if A and B share most of their cell-to-cell
variation but their class means differ slightly in opposite directions, then
each on its own is buried in the shared noise and marginally null, while the
DIFFERENCE cancels the noise and exposes the shift. A univariate test cannot
see such a pair. A linear model can, which is why this is a chord in miniature
rather than evidence of non-additivity.

Two shapes are searched:

  opposite   the two genes move in opposite directions between classes, so a
             sum cancels them and a difference adds
  cancelling both are marginally null (AUC near 0.5) but the difference
             separates, which is the compensating pair the chord idea predicts

THE TRAP, and it is severe enough to invalidate a naive scan. In CP10K data
every gene is compositionally anti-correlated with every abundant gene: a
transcript taking a larger share of a library forces all other shares down.
Measured earlier in this series, the abundance-matched null for MALAT1 had a
median correlation of -0.136, so anti-correlation is the DEFAULT here, not the
exception. A scan for "most anti-correlated pairs" run on normalised values
returns compositional arithmetic, sorted.

So three controls, and the result is not readable without them:

  raw counts     every candidate is recomputed on log1p raw counts, which are
                 immune to composition. A pair that survives both is real.
  shuffled null  each gene's values are permuted independently across cells,
                 destroying pairing while preserving every marginal. The
                 observed tail must beat this tail, which is the only way to
                 know whether extremes are just what 2 million pairs produce.
  within class   correlation is computed inside a class, never pooled, because
                 a treatment that moves both genes manufactures correlation
                 between them however unrelated they are.

Candidates are screened with a fast standardised-mean-difference statistic and
only the survivors get an exact AUC, because 2 million exact AUCs is not worth
the wall-clock.
"""
import json

import numpy as np
from scipy import sparse, stats

OUTD = "/media/tansel/PHEAVEN2/GeneChords"
V2 = f"{OUTD}/cache/CVCL_0546_bortezomib_v2"

N_GENES = 2000          # best-detected genes; 2000 gives ~2.0M pairs
MARGINAL = 0.55         # "individually null" means AUC within this of 0.5
TOP = 60                # candidates taken forward to an exact AUC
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
Xr = Xs.copy().tocsc()
Xr.data = np.log1p(Xr.data)

detect = np.asarray((Xn > 0).sum(axis=0)).ravel() / Xn.shape[0]
idx = np.argsort(-detect)[:N_GENES]
idx = idx[detect[idx] > 0.05]
names = genes[idx]
A = np.asarray(Xn[:, idx].todense())
R = np.asarray(Xr[:, idx].todense())
print(f"{Xs.shape[0]} cells, {len(idx)} genes with detection > 5%, "
      f"{len(idx)*(len(idx)-1)//2:,} pairs")


def auc(v, lab):
    n1, n0 = int((lab == 1).sum()), int((lab == 0).sum())
    if n1 == 0 or n0 == 0:
        return 0.5
    r = stats.rankdata(v)
    return (r[lab == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


single = np.array([auc(A[:, j], y) for j in range(A.shape[1])])


def screen(M):
    """Standardised mean difference of every pairwise difference, fast.

    For D = a - b, the class-mean gap and the pooled spread both follow from
    per-gene means, variances and the covariance, so 2 million pairs is three
    matrix products rather than a loop.
    """
    m1 = M[y == 1].mean(0)
    m0 = M[y == 0].mean(0)
    gap = (m1 - m0)[:, None] - (m1 - m0)[None, :]        # mean(D) difference
    C1 = np.cov(M[y == 1], rowvar=False)
    C0 = np.cov(M[y == 0], rowvar=False)
    v1 = np.diag(C1)[:, None] + np.diag(C1)[None, :] - 2 * C1
    v0 = np.diag(C0)[:, None] + np.diag(C0)[None, :] - 2 * C0
    sd = np.sqrt(np.maximum((v1 + v0) / 2.0, 1e-12))
    return gap / sd, C1, C0


d_obs, C1, C0 = screen(A)
np.fill_diagonal(d_obs, 0.0)

# Control: the same statistic after breaking the pairing but keeping marginals.
Ash = A.copy()
for j in range(Ash.shape[1]):
    Ash[y == 0, j] = rng.permutation(Ash[y == 0, j])
    Ash[y == 1, j] = rng.permutation(Ash[y == 1, j])
d_null, _, _ = screen(Ash)
np.fill_diagonal(d_null, 0.0)
q = [50, 90, 99, 99.9, 100]
print("\n|standardised mean difference| of the pair difference:")
print("  percentile   observed    shuffled")
for k in q:
    print(f"   {k:>6}     {np.percentile(np.abs(d_obs), k):8.3f}    "
          f"{np.percentile(np.abs(d_null), k):8.3f}")

# Candidates: BOTH genes marginally null, but the difference is extreme.
weak = np.abs(single - 0.5) < (MARGINAL - 0.5)
mask = weak[:, None] & weak[None, :]
cand = np.where(mask, np.abs(d_obs), 0.0)
iu = np.triu_indices_from(cand, k=1)
order = np.argsort(-cand[iu])[:TOP]
rows = []
print(f"\n{'gene A':14s} {'gene B':14s} {'AUC A':>6s} {'AUC B':>6s} "
      f"{'AUC A-B':>8s} {'r ctl':>6s} {'r trt':>6s} {'raw AUC':>8s}")
for k in order:
    i, j = iu[0][k], iu[1][k]
    if cand[iu][k] == 0:
        break
    a_cp = auc(A[:, i] - A[:, j], y)
    a_rw = auc(R[:, i] - R[:, j], y)
    r0 = C0[i, j] / np.sqrt(max(C0[i, i] * C0[j, j], 1e-12))
    r1 = C1[i, j] / np.sqrt(max(C1[i, i] * C1[j, j], 1e-12))
    rec = {"a": names[i], "b": names[j],
           "auc_a": round(float(single[i]), 4), "auc_b": round(float(single[j]), 4),
           "auc_diff_cp10k": round(float(a_cp), 4),
           "auc_diff_raw": round(float(a_rw), 4),
           "r_within_control": round(float(r0), 4),
           "r_within_treated": round(float(r1), 4),
           # bool() because numpy's bool_ is not JSON serialisable, which
           # threw away a completed run once.
           "survives_raw": bool(abs(a_rw - 0.5) > 0.6 * abs(a_cp - 0.5))}
    rows.append(rec)
    print(f"{names[i]:14s} {names[j]:14s} {single[i]:6.3f} {single[j]:6.3f} "
          f"{a_cp:8.3f} {r0:6.3f} {r1:6.3f} {a_rw:8.3f}")

kept = [r for r in rows if r["survives_raw"] and abs(r["auc_diff_cp10k"] - 0.5) > 0.15]
print(f"\n{len(rows)} candidates, {len(kept)} survive the raw-count check with "
      f"|AUC-0.5| > 0.15")
json.dump({"n_cells": int(Xs.shape[0]), "n_genes": int(len(idx)),
           "n_pairs": int(len(idx) * (len(idx) - 1) // 2),
           "marginal_cut": MARGINAL,
           "tail_observed": {str(k): float(np.percentile(np.abs(d_obs), k)) for k in q},
           "tail_shuffled": {str(k): float(np.percentile(np.abs(d_null), k)) for k in q},
           "candidates": rows, "n_surviving": len(kept)},
          open(f"{OUTD}/results/tahoe_opposite_pairs.json", "w"), indent=2)
print("DONE")
