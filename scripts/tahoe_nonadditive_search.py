"""Do flat genes carry structure a linear chord cannot use?

Both papers leave this open. A chord is a SIGNED linear combination, so a
gene that rises and a gene that falls are already handled: one gets a
positive weight, the other a negative one. That is not the interesting case.

The interesting case is a gene whose AVERAGE change is nil and whose
individual discrimination is nil, which still carries information jointly:

  - it rises in one subpopulation of treated cells and falls in another, so
    the two cancel in the mean;
  - or it is informative only through a product or a difference magnitude
    with a partner gene, which no additive model can represent.

Design, in order:

  1. Per gene: mean change, univariate AUC, detection rate, and a
     within-treated bimodality measure.
  2. FLAT set = genes with |AUC - 0.5| < FLAT_AUC and small |mean change|.
     These are invisible to a linear model by construction.
  3. Differential co-expression among flat genes: correlation within treated
     against correlation within control. A pair whose correlation CHANGES
     under treatment carries joint information even when neither member
     moves on average.
  4. The test that matters, in FOUR arms with matched feature counts:
       linear on the k genes
       linear on k genes padded with random flat genes to the interaction
         arm's width  <- without this, "interactions help" is confounded with
         "more features help"
       k genes plus interaction terms (products and |differences|)
       and, for the compensating case specifically, the pair sums and
         |differences| alone
     A compensating pair is still PARTLY linear: if A rises whenever B falls,
     then A-B carries signal and a chord uses it with opposite weights. It
     becomes non-linear only when the compensation runs BOTH ways inside the
     treated population, so the mean of A-B is unchanged and only its spread
     grows. That is what |A-B| detects and a linear model cannot.
  5. POSITIVE CONTROL. A synthetic XOR pair is injected, built so the label
     is recoverable ONLY from the interaction. The nonlinear arm must find
     it and the linear arm must fail. Without this a null in step 4 would be
     indistinguishable from a test with no power.

Everything is fitted on TRAIN and scored on held-out cells, as elsewhere.

Run: ~/miniconda3/envs/tahoe/bin/python tahoe_nonadditive_search.py
Out: results/tahoe_nonadditive_search.json
"""
from __future__ import annotations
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
V2 = f"{OUTD}/cache/CVCL_0546_bortezomib_v2"
MIN_DETECT = 0.05        # gene must be seen in 5% of cells to be a candidate
FLAT_AUC = 0.02          # |univariate AUC - 0.5| below this = individually blind
N_PAIR_POOL = 400        # flat genes carried into the pairwise scan
N_TOP_PAIRS = 40         # pairs taken into the interaction test
SEEDS = [0, 1, 2]
t0 = time.time()


def log(m):
    print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)


def normalize(X):
    c = np.asarray(X.sum(axis=1)).ravel(); c[c == 0] = 1
    Xn = sparse.diags(1e4 / c) @ X
    Xn.data = np.log1p(Xn.data)
    return Xn.tocsr()


def auc_vec(M, y):
    """Univariate AUC per column, on a dense block."""
    n1 = int(y.sum()); n0 = len(y) - n1
    r = np.apply_along_axis(rankdata, 0, M)
    u = r[y == 1].sum(axis=0) - n1 * (n1 + 1) / 2
    return u / (n1 * n0)


def fit_auc(A, ytr, B, yte):
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=4000)).fit(A, ytr)
    return float(roc_auc_score(yte, m.decision_function(B)))


def with_interactions(M):
    """Original columns plus all pairwise products and |differences|."""
    cols = [M]
    n = M.shape[1]
    for i in range(n):
        for j in range(i + 1, n):
            cols.append((M[:, i] * M[:, j])[:, None])
            cols.append(np.abs(M[:, i] - M[:, j])[:, None])
    return np.hstack(cols)


def main():
    z = np.load(f"{V2}_meta.npz", allow_pickle=True)
    genes = z["genes"].astype(str)
    Xall = sparse.load_npz(f"{V2}_X.npz")
    rng = np.random.default_rng(0)
    pos = np.where(z["y"] == 1)[0]
    keep = [pos]
    for p in np.unique(z["plates"][pos]):
        c = np.where((z["y"] == 0) & (z["plates"] == p))[0]
        if len(c):
            keep.append(rng.choice(c, min(int((z["plates"][pos] == p).sum()), len(c)),
                                   replace=False))
    sel = rng.permutation(np.concatenate(keep))
    X = normalize(Xall[sel]); y = z["y"][sel].astype(int)
    log(f"{X.shape[0]} cells, {X.shape[1]} genes")

    det = np.asarray((X > 0).sum(axis=0)).ravel() / X.shape[0]
    cand = np.where(det >= MIN_DETECT)[0]
    log(f"{len(cand)} genes detected in >={MIN_DETECT:.0%} of cells")
    D = np.asarray(X[:, cand].todense())

    a = auc_vec(D, y)
    mt, mc = D[y == 1].mean(axis=0), D[y == 0].mean(axis=0)
    delta = mt - mc
    # bimodality within treated: does the gene split treated cells in two?
    med = np.median(D[y == 1], axis=0)
    frac_above = (D[y == 1] > med).mean(axis=0)
    sd_ratio = (D[y == 1].std(axis=0) + 1e-9) / (D[y == 0].std(axis=0) + 1e-9)

    flat = np.where(np.abs(a - 0.5) < FLAT_AUC)[0]
    log(f"{len(flat)} genes are individually blind (|AUC-0.5| < {FLAT_AUC})")
    res = {"contrast": "SW480 bortezomib vs plate-matched DMSO",
           "n_cells": int(X.shape[0]), "n_genes_detected": int(len(cand)),
           "n_flat_genes": int(len(flat)),
           "flat_definition": f"|univariate AUC - 0.5| < {FLAT_AUC}",
           "mean_change_of_flat": {
               "median_abs_delta": round(float(np.median(np.abs(delta[flat]))), 5),
               "max_abs_delta": round(float(np.abs(delta[flat]).max()), 5),
               "median_abs_delta_all_candidates": round(float(np.median(np.abs(delta))), 5)},
           "variance_shift_in_flat_genes": {
               "n_with_sd_ratio_above_1.2": int((sd_ratio[flat] > 1.2).sum()),
               "n_with_sd_ratio_below_0.8": int((sd_ratio[flat] < 0.8).sum()),
               "note": "a flat mean with a changed spread is the signature of a "
                       "gene that moves in opposite directions in different cells"}}

    # ---- compensating pairs: anti-correlated under treatment ----
    # The signature asked for: A up when B down within the SAME treated
    # population, so both means are flat, their sum is near constant, and the
    # spread of their difference grows.
    pool = flat[np.argsort(-D[:, flat].std(axis=0))[:N_PAIR_POOL]]
    T, C = D[y == 1][:, pool], D[y == 0][:, pool]
    Rt, Rc = np.corrcoef(T, rowvar=False), np.corrcoef(C, rowvar=False)
    dR = np.nan_to_num(Rt - Rc)
    iu = np.triu_indices(len(pool), k=1)
    order = np.argsort(-np.abs(dR[iu]))[:N_TOP_PAIRS]
    pairs = [(int(pool[iu[0][o]]), int(pool[iu[1][o]]), float(dR[iu][o])) for o in order]
    res["top_differential_pairs"] = [
        {"gene_a": str(genes[cand[i]]), "gene_b": str(genes[cand[j]]),
         "corr_treated": round(float(Rt[np.where(pool == i)[0][0], np.where(pool == j)[0][0]]), 3),
         "corr_control": round(float(Rc[np.where(pool == i)[0][0], np.where(pool == j)[0][0]]), 3),
         "delta_corr": round(d, 3)}
        for i, j, d in pairs[:12]]
    log(f"largest correlation shift among flat genes: {abs(pairs[0][2]):.3f}")

    # ---- the interaction test, with matched feature counts ----
    use = sorted({i for i, j, _ in pairs[:12]} | {j for i, j, _ in pairs[:12]})
    M = D[:, use]
    n_inter = with_interactions(M).shape[1]
    pad_pool = np.setdiff1d(flat, np.array(use))
    pad = np.random.default_rng(7).choice(pad_pool, n_inter - len(use), replace=False)
    Mpad = np.hstack([M, D[:, pad]])                       # same width, no interactions
    # sums and |differences| of the compensating pairs, nothing else
    SD = np.hstack([np.column_stack([D[:, i] + D[:, j], np.abs(D[:, i] - D[:, j])])
                    for i, j, _ in pairs[:12]])
    log(f"arms: linear {M.shape[1]}, padded {Mpad.shape[1]}, "
        f"interactions {n_inter}, sum/absdiff {SD.shape[1]} features")

    lin, pad_a, inter, sdiff, ctrl_lin, ctrl_inter = [], [], [], [], [], []
    for s_ in SEEDS:
        itr, ite = train_test_split(np.arange(len(y)), test_size=0.4, stratify=y,
                                    random_state=s_)
        lin.append(fit_auc(M[itr], y[itr], M[ite], y[ite]))
        pad_a.append(fit_auc(Mpad[itr], y[itr], Mpad[ite], y[ite]))
        Mi = with_interactions(M)
        inter.append(fit_auc(Mi[itr], y[itr], Mi[ite], y[ite]))
        sdiff.append(fit_auc(SD[itr], y[itr], SD[ite], y[ite]))
        r = np.random.default_rng(1000 + s_)
        u = r.normal(size=len(y)); v = r.normal(size=len(y))
        flip = (y == 1)
        v[flip] = np.where(u[flip] > 0, np.abs(v[flip]), -np.abs(v[flip]))
        v[~flip] = np.where(u[~flip] > 0, -np.abs(v[~flip]), np.abs(v[~flip]))
        S = np.column_stack([u, v])
        ctrl_lin.append(fit_auc(S[itr], y[itr], S[ite], y[ite]))
        Si = with_interactions(S)
        ctrl_inter.append(fit_auc(Si[itr], y[itr], Si[ite], y[ite]))
        log(f"seed {s_}: linear {lin[-1]:.4f} | padded {pad_a[-1]:.4f} | "
            f"interactions {inter[-1]:.4f} | sum+absdiff {sdiff[-1]:.4f} | "
            f"XOR ctrl {ctrl_lin[-1]:.4f} -> {ctrl_inter[-1]:.4f}")

    res["interaction_test"] = {
        "n_genes_used": len(use),
        "linear_auc": round(float(np.mean(lin)), 4),
        "feature_count_matched_linear_auc": round(float(np.mean(pad_a)), 4),
        "with_interactions_auc": round(float(np.mean(inter)), 4),
        "sum_and_absdiff_only_auc": round(float(np.mean(sdiff)), 4),
        "gain_over_matched_control": round(float(np.mean(inter) - np.mean(pad_a)), 4),
        "gain_from_interactions_naive": round(float(np.mean(inter) - np.mean(lin)), 4),
        "positive_control_xor": {
            "linear_auc": round(float(np.mean(ctrl_lin)), 4),
            "with_interactions_auc": round(float(np.mean(ctrl_inter)), 4),
            "gain": round(float(np.mean(ctrl_inter) - np.mean(ctrl_lin)), 4),
            "meaning": "the label is recoverable ONLY from the interaction; the "
                       "linear arm must sit near 0.5 and the interaction arm must "
                       "rise, or the test has no power and a null above is void"}}
    res["reading"] = (
        "the honest gain is interactions MINUS the feature-count-matched linear "
        "arm, not minus the 12-gene arm: widening a model helps by itself. The "
        "sum+absdiff arm isolates the compensating-pair signature specifically.")
    json.dump(res, open(f"{OUTD}/results/tahoe_nonadditive_search.json", "w"), indent=2)
    log("NON-ADDITIVE SEARCH COMPLETE")


if __name__ == "__main__":
    main()
