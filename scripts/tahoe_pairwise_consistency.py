"""How often does a gene point the right way in a single pair of cells?

The DeepViewer's pair-difference pane suggested that very few genes differ
reliably in every cross-class pairing, but that was counted from rendered
pixels with a display threshold, so the number was an artefact of the
drawing. This measures it on the data.

There is an identity that makes it exact. A gene's univariate AUC IS the
probability that a randomly drawn treated cell exceeds a randomly drawn
control cell. So "pairwise consistency" needs no simulation: AUC 0.86 means
14% of random cell pairs are ordered the wrong way by that gene, and AUC
0.978 for the chord means 2.2% are.

Reported:
  the distribution of per-gene consistency, and how many genes clear 0.9,
    0.95 and 0.99, i.e. are nearly always right
  the chord's consistency, for comparison
  a direct simulation over random pairs as a check on the identity, and to
    answer the question the viewer raised: in how many pairs do ALL of the
    top movers agree at once?

Run: ~/miniconda3/envs/tahoe/bin/python tahoe_pairwise_consistency.py
Out: results/tahoe_pairwise_consistency.json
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
TOPK = 60
N_PAIRS = 20000
t0 = time.time()


def log(m):
    print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)


def normalize(X):
    c = np.asarray(X.sum(axis=1)).ravel(); c[c == 0] = 1
    Xn = sparse.diags(1e4 / c) @ X
    Xn.data = np.log1p(Xn.data)
    return Xn.tocsr()


def mass_auc(Xtr, ytr):
    n1 = int(ytr.sum()); n0 = len(ytr) - n1
    a = np.zeros(Xtr.shape[1])
    for lo in range(0, Xtr.shape[1], 4000):
        b = np.asarray(Xtr[:, lo:lo + 4000].todense())
        r = np.apply_along_axis(rankdata, 0, b)
        u = r[ytr == 1].sum(axis=0) - n1 * (n1 + 1) / 2
        a[lo:lo + 4000] = u / (n1 * n0)          # raw, direction kept
    return a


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
    X = normalize(Xall[sel]); y = z["y"][sel]
    itr, ite = train_test_split(np.arange(len(y)), test_size=0.4, stratify=y,
                                random_state=0)
    Xtr, Xte, ytr, yte = X[itr], X[ite], y[itr], y[ite]
    log(f"{len(itr)} train, {len(ite)} test cells")

    raw = mass_auc(Xtr, ytr)
    cons = np.maximum(raw, 1 - raw)      # consistency = P(ordered correctly)
    det = np.asarray((Xtr > 0).sum(axis=0)).ravel() >= 0.01 * Xtr.shape[0]
    top = np.argsort(cons)[::-1][:TOPK]

    a = np.asarray(Xtr[:, top].todense()); b = np.asarray(Xte[:, top].todense())
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(a, ytr)
    chord_auc = float(roc_auc_score(yte, clf.decision_function(b)))

    res = {"contrast": "SW480 bortezomib vs plate-matched DMSO",
           "identity": "a gene's AUC IS P(random treated cell > random control cell), "
                       "so consistency needs no simulation",
           "n_genes_detected": int(det.sum()),
           "chord": {"topk": TOPK, "held_out_auc": round(chord_auc, 4),
                     "pairs_ordered_wrongly_pct": round(100 * (1 - chord_auc), 2)},
           "best_single_gene": {"name": str(genes[top[0]]),
                                "consistency": round(float(cons[top[0]]), 4),
                                "pairs_ordered_wrongly_pct": round(100 * (1 - cons[top[0]]), 2)},
           "genes_by_consistency": {
               f">={t}": int((cons[det] >= t).sum()) for t in (0.6, 0.7, 0.8, 0.9, 0.95, 0.99)},
           "median_consistency_detected": round(float(np.median(cons[det])), 4)}
    log(f"chord {chord_auc:.4f} ({100*(1-chord_auc):.1f}% of pairs wrong) | "
        f"best gene {genes[top[0]]} {cons[top[0]]:.4f} "
        f"({100*(1-cons[top[0]]):.1f}% wrong)")
    log(f"detected genes at or above 0.9 consistency: {res['genes_by_consistency']['>=0.9']}, "
        f"above 0.99: {res['genes_by_consistency']['>=0.99']}")

    # --- direct simulation: the question the viewer actually raised ---
    ia = np.where(ytr == 0)[0]; ib = np.where(ytr == 1)[0]
    r2 = np.random.default_rng(1)
    A = np.asarray(Xtr[:, top].todense())
    sign = np.where(raw[top] >= 0.5, 1.0, -1.0)
    pa = r2.choice(ia, N_PAIRS); pb = r2.choice(ib, N_PAIRS)
    diff = (A[pb] - A[pa]) * sign               # positive = gene agrees with its own direction
    won = diff > 0
    tied = diff == 0                            # usually BOTH cells zero: dropout
    # AUC counts a tie as half a win, so the identity only holds if we do too.
    # Counting ties as losses is what an earlier version did, and it put the
    # check out by 0.34.
    per_gene = won.mean(axis=0) + 0.5 * tied.mean(axis=0)
    informative = ~tied                          # the gene said anything at all
    res["simulation"] = {
        "n_pairs": N_PAIRS,
        "mean_per_gene_agreement": round(float(per_gene.mean()), 4),
        "matches_auc_identity_within": round(float(np.abs(per_gene - cons[top]).max()), 4),
        "median_genes_TIED_per_pair": int(np.median(tied.sum(axis=1))),
        "tied_pct_mean": round(100 * float(tied.mean()), 1),
        "of_the_informative_genes_in_a_pair": {
            "median_agreeing": int(np.median(won.sum(axis=1))),
            "median_informative": int(np.median(informative.sum(axis=1))),
            "pairs_where_every_informative_gene_agrees_pct":
                round(100 * float((won.sum(axis=1) == informative.sum(axis=1)).mean()), 3)},
        "reading": "in a typical pair of cells most of the sixty genes are silent in "
                   "both, and of those that speak only about half agree, yet the "
                   f"chord built from them separates the same cells at {chord_auc:.3f}. "
                   "The signal is in the aggregate, not in any one cell pair."}
    si = res["simulation"]
    log(f"simulation: per pair, median {si['median_genes_TIED_per_pair']}/60 genes are "
        f"tied (silent in both); of the rest, median "
        f"{si['of_the_informative_genes_in_a_pair']['median_agreeing']} agree")
    log(f"identity check: max |simulated - AUC| = "
        f"{res['simulation']['matches_auc_identity_within']}")

    json.dump(res, open(f"{OUTD}/results/tahoe_pairwise_consistency.json", "w"), indent=2)
    log("PAIRWISE CONSISTENCY COMPLETE")


if __name__ == "__main__":
    main()
