"""How few genes can a chord use and keep its separation? (MITO-EXCLUDED)

Deployable-panel variant. All 37 MT- transcripts are barred from the
candidate pool before any ranking, because the unconstrained search
returned a one-gene tofacitinib panel resting on MT-RNR1: mitochondrial
content is a QC covariate that tracks dissociation stress and handling, so
a panel built on it would drift with sample prep rather than with drug
exposure. Selected genes are additionally flagged against a watchlist
(MALAT1, NEAT1, ribosomal proteins) so any remaining reliance on
capture-driven transcripts is visible rather than implicit.

Original question, unchanged:

The panel-design question. Three selection strategies, all fitted and
selected on the TRAIN split only, scored on held-out cells:

  top-k          the first k genes by univariate rank (the naive baseline)
  greedy         forward selection: add the gene that most improves a
                 train-internal validation AUC, given what is already in
                 (this is what exploits complementarity)
  L1 path        logistic with an L1 penalty swept over C; read off how
                 many genes survive and what they score

Reported per contrast: the curve, and the smallest panel reaching 95% and
99% of the full 60-gene chord's held-out AUC.

For adagrasib the objective is the ALLELE GAP, not within-line separation:
greedy maximises (mean G12C transfer - mean non-G12C transfer), because a
small panel that detects dosing but cannot read the allele is the wrong
product.

Run: ~/miniconda3/envs/tahoe/bin/python tahoe_minimal_panel.py
Out: results/tahoe_minimal_panel_nomito.json
"""
from __future__ import annotations
import json, os, time
import numpy as np
from scipy import sparse
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

OUTD = "/media/tansel/PHEAVEN2/GeneChords"
V2 = f"{OUTD}/cache/CVCL_0546_bortezomib_v2"
IMM = f"{OUTD}/cache/CVCL_0546_immune"
ADIR = f"{OUTD}/cache/adagrasib"
REF = "CVCL_1285"
G12C = ["CVCL_0428", "CVCL_1517", "CVCL_1495", "CVCL_1547"]
NONG = ["CVCL_0546", "CVCL_0459", "CVCL_0480", "CVCL_0399", "CVCL_0334", "CVCL_0023"]
CAND = 300          # univariate prefilter (train-only) that greedy searches within
KS = [1, 2, 3, 5, 8, 12, 20, 30, 60]
SEEDS = [0, 1, 2]
WATCH = {"MALAT1", "NEAT1", "TALAM1"}
t0 = time.time()


def allowed_mask(genes):
    """Bar mitochondrial transcripts from the candidate pool entirely."""
    return ~np.char.startswith(genes.astype(str), "MT-")


def flag(g):
    g = str(g)
    if g in WATCH:
        return f"{g}*"                      # nuclear lncRNA, capture-sensitive
    if g.startswith(("RPL", "RPS", "MRPL", "MRPS")):
        return f"{g}~"                      # ribosomal protein
    return g


def log(m):
    print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)


def normalize(X):
    c = np.asarray(X.sum(axis=1)).ravel(); c[c == 0] = 1
    Xn = sparse.diags(1e4 / c) @ X
    Xn.data = np.log1p(Xn.data)
    return Xn.tocsr()


def mass_auc(Xtr, ytr):
    n1 = int(ytr.sum()); n0 = len(ytr) - n1
    aucs = np.zeros(Xtr.shape[1])
    for lo in range(0, Xtr.shape[1], 3000):
        block = np.asarray(Xtr[:, lo:lo + 3000].todense())
        r = np.apply_along_axis(rankdata, 0, block)
        u = r[ytr == 1].sum(axis=0) - n1 * (n1 + 1) / 2
        aucs[lo:lo + 3000] = np.maximum(u / (n1 * n0), 1 - u / (n1 * n0))
    return aucs


def fit(Xa, ya, cols, C=1.0, penalty="l2"):
    a = np.asarray(Xa[:, cols].todense())
    sc = StandardScaler().fit(a)
    solver = "liblinear" if penalty == "l1" else "lbfgs"
    clf = LogisticRegression(max_iter=3000, C=C, penalty=penalty, solver=solver)
    clf.fit(sc.transform(a), ya)
    return sc, clf


def score(sc, clf, Xb, yb, cols):
    v = roc_auc_score(yb, clf.decision_function(sc.transform(np.asarray(Xb[:, cols].todense()))))
    return float(v)


def balance_plate(X, y, plates, seed=0):
    rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]
    keep = [pos]
    for p in np.unique(plates[pos]):
        cand = np.where((y == 0) & (plates == p))[0]
        if len(cand):
            keep.append(rng.choice(cand, min(int((plates[pos] == p).sum()), len(cand)), replace=False))
    sel = rng.permutation(np.concatenate(keep))
    return normalize(X[sel]), y[sel]


def greedy(Xtr, ytr, cand, budget, objective):
    """Forward selection maximising `objective(cols)` on a train-internal split."""
    chosen, trace = [], []
    for _ in range(budget):
        best, best_v = None, -np.inf
        for c in cand:
            if c in chosen:
                continue
            v = objective(chosen + [c])
            if v > best_v:
                best, best_v = c, v
        chosen.append(best); trace.append(round(float(best_v), 4))
    return chosen, trace


def run_within(name, Xb, yb, genes, res):
    entry = {"contrast": name, "topk": {}, "greedy": {}, "l1": [], "n_cells": int(len(yb))}
    per_seed_full = []
    for s in SEEDS:
        itr, ite = train_test_split(np.arange(len(yb)), test_size=0.4, stratify=yb, random_state=s)
        Xtr, Xte, ytr, yte = Xb[itr], Xb[ite], yb[itr], yb[ite]
        ok = np.where(ALLOWED)[0]
        sub = mass_auc(Xtr, ytr)[ok]
        order = ok[np.argsort(sub)[::-1]]
        cand = order[:CAND]
        sc, clf = fit(Xtr, ytr, order[:60]); full = score(sc, clf, Xte, yte, order[:60])
        per_seed_full.append(full)
        for k in KS:
            sc, clf = fit(Xtr, ytr, order[:k])
            entry["topk"].setdefault(k, []).append(score(sc, clf, Xte, yte, order[:k]))
        # greedy on an inner split of TRAIN only
        i2, i3 = train_test_split(np.arange(len(ytr)), test_size=0.35, stratify=ytr, random_state=s)
        Xa, ya, Xv, yv = Xtr[i2], ytr[i2], Xtr[i3], ytr[i3]

        def obj(cols):
            sc2, clf2 = fit(Xa, ya, cols)
            return score(sc2, clf2, Xv, yv, cols)

        chosen, _ = greedy(Xa, ya, cand[:120], 12, obj)
        for k in [1, 2, 3, 5, 8, 12]:
            sc, clf = fit(Xtr, ytr, chosen[:k])
            entry["greedy"].setdefault(k, []).append(score(sc, clf, Xte, yte, chosen[:k]))
        if s == 0:
            entry["greedy_genes"] = [flag(genes[c]) for c in chosen]
            for C in [0.003, 0.01, 0.03, 0.1]:
                sc, clf = fit(Xtr, ytr, cand, C=C, penalty="l1")
                nz = int((clf.coef_[0] != 0).sum())
                entry["l1"].append({"C": C, "n_genes": nz,
                                    "auc": round(score(sc, clf, Xte, yte, cand), 4)})
    entry["full_60"] = round(float(np.mean(per_seed_full)), 4)
    for k in list(entry["topk"]):
        entry["topk"][k] = round(float(np.mean(entry["topk"][k])), 4)
    for k in list(entry["greedy"]):
        entry["greedy"][k] = round(float(np.mean(entry["greedy"][k])), 4)
    f = entry["full_60"]
    for tag, frac in (("k95", 0.95), ("k99", 0.99)):
        entry[tag] = {m: next((k for k in sorted(entry[m]) if entry[m][k] >= frac * f), None)
                      for m in ("topk", "greedy")}
    res["contrasts"].append(entry)
    log(f"{name}: full {f:.3f} | top-k {[entry['topk'][k] for k in KS]} | "
        f"greedy {[entry['greedy'][k] for k in [1,2,3,5,8,12]]} | 95% at "
        f"top-k {entry['k95']['topk']} / greedy {entry['k95']['greedy']}")


def main():
    res = {"question": "smallest DEPLOYABLE panel: mitochondrial transcripts excluded", "candidate_pool": CAND,
           "seeds": SEEDS, "contrasts": []}
    genes = np.load(f"{ADIR}/genes.npy", allow_pickle=True).astype(str)
    global ALLOWED
    ALLOWED = allowed_mask(genes)
    log(f"candidate pool: {int(ALLOWED.sum())} of {len(genes)} genes "
        f"({int((~ALLOWED).sum())} mitochondrial transcripts barred)")

    # --- bortezomib ---
    z = np.load(f"{V2}_meta.npz", allow_pickle=True)
    Xb, yb = balance_plate(sparse.load_npz(f"{V2}_X.npz"), z["y"], z["plates"])
    run_within("bortezomib (SW480)", Xb, yb, genes, res)

    # --- dexamethasone + tofacitinib (the hard, low-capture cases) ---
    zm = np.load(f"{IMM}_meta.npz", allow_pickle=True)
    Xd = sparse.load_npz(f"{IMM}_X.npz"); drug_of, dpl = zm["drug"], zm["plates"]
    ctrl = z["y"] == 0
    Xc, cpl = sparse.load_npz(f"{V2}_X.npz")[ctrl], z["plates"][ctrl]
    rng = np.random.default_rng(0)
    for full_name, short in [("Dexamethasone", "dexamethasone"), ("Tofacitinib", "tofacitinib")]:
        m = drug_of == full_name
        Xp, pp = Xd[np.where(m)[0]], dpl[m]
        keep = []
        for p in np.unique(pp):
            cand = np.where(cpl == p)[0]
            if len(cand):
                keep.append(rng.choice(cand, min(int((pp == p).sum()), len(cand)), replace=False))
        Xk = normalize(sparse.vstack([Xp, Xc[np.concatenate(keep)]]).tocsr())
        yk = np.concatenate([np.ones(Xp.shape[0], np.int8),
                             np.zeros(Xk.shape[0] - Xp.shape[0], np.int8)])
        sel = rng.permutation(len(yk))
        run_within(f"{short} (SW480)", Xk[sel], yk[sel], genes, res)

    # --- adagrasib: objective is the ALLELE GAP ---
    def load_line(cl, seed=0):
        zz = np.load(f"{ADIR}/{cl}_meta.npz", allow_pickle=True)
        return balance_plate(sparse.load_npz(f"{ADIR}/{cl}_X.npz"), zz["y"], zz["plates"], seed)

    Xr, yr = load_line(REF)
    panel = {cl: load_line(cl) for cl in G12C + NONG if os.path.exists(f"{ADIR}/{cl}_meta.npz")}
    itr, ite = train_test_split(np.arange(len(yr)), test_size=0.4, stratify=yr, random_state=0)
    Xtr, ytr = Xr[itr], yr[itr]
    ok = np.where(ALLOWED)[0]
    sub = mass_auc(Xtr, ytr)[ok]
    order = ok[np.argsort(sub)[::-1]]
    cand = order[:120]

    def gap_for(cols):
        sc, clf = fit(Xtr, ytr, cols)
        g = [max(v, 1 - v) for cl in G12C if cl in panel
             for v in [roc_auc_score(panel[cl][1], clf.decision_function(
                 sc.transform(np.asarray(panel[cl][0][:, cols].todense()))))]]
        n = [max(v, 1 - v) for cl in NONG if cl in panel
             for v in [roc_auc_score(panel[cl][1], clf.decision_function(
                 sc.transform(np.asarray(panel[cl][0][:, cols].todense()))))]]
        return float(np.mean(g) - np.mean(n)), float(np.mean(g)), float(np.mean(n))

    full_gap = gap_for(order[:60])
    chosen, trace = greedy(Xtr, ytr, cand[:60], 8, lambda c: gap_for(c)[0])
    entry = {"contrast": "adagrasib allele gap (fit on HOP62)",
             "objective": "mean G12C transfer minus mean non-G12C transfer",
             "full_60": {"gap": round(full_gap[0], 4), "g12c": round(full_gap[1], 4),
                         "non_g12c": round(full_gap[2], 4)},
             "greedy_trace": trace, "greedy_genes": [flag(genes[c]) for c in chosen], "greedy": {}}
    for k in [1, 2, 3, 5, 8]:
        g, a, b = gap_for(chosen[:k])
        entry["greedy"][k] = {"gap": round(g, 4), "g12c": round(a, 4), "non_g12c": round(b, 4)}
        log(f"adagrasib greedy k={k}: gap {g:+.3f} (G12C {a:.3f} / non {b:.3f}) "
            f"genes {[flag(genes[c]) for c in chosen[:k]]}")
    entry["k95_gap"] = next((k for k in sorted(entry["greedy"])
                             if entry["greedy"][k]["gap"] >= 0.95 * full_gap[0]), None)
    res["contrasts"].append(entry)
    log(f"adagrasib: full-60 gap {full_gap[0]:+.3f}; 95% of it reached at k={entry['k95_gap']}")

    json.dump(res, open(f"{OUTD}/results/tahoe_minimal_panel_nomito.json", "w"), indent=2)
    log("MINIMAL PANEL COMPLETE")


if __name__ == "__main__":
    main()
