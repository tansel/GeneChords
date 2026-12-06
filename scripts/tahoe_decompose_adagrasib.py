"""Decomposition of the adagrasib chord, including the allele readout.

For bortezomib we asked where the within-line separation lives. For
adagrasib the claim that matters is the TRANSFER: a chord fitted on one
G12C line scores high in other G12C lines and near chance in KRAS mutants
the drug cannot engage. So each gene subset is tested twice:

  within-line   held-out AUC on the reference line (HOP62)
  transfer      the same fitted chord applied unchanged to 4 other G12C
                lines and 6 non-G12C lines; we report each group's mean and
                the GAP between them, which is the allele readout itself

Subsets: full-60, disjoint rank bands (1-20, 21-40, 41-60, 61-120,
121-300, 301-600), a size-matched random draw, and a curated MAPK-output
panel (the ten MPAS genes plus EGR1) as a biologically-defined comparator.

If the gap survives across bands, the allele signal is redundantly carried
like the bortezomib stress response. If it collapses outside the top ranks,
the on-target readout is localised, which would be a different claim.

Run: ~/miniconda3/envs/tahoe/bin/python tahoe_decompose_adagrasib.py
Out: results/tahoe_adagrasib_decomposition.json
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
CDIR = f"{OUTD}/cache/adagrasib"
REF = "CVCL_1285"                      # HOP62, the reference G12C line
PANEL = {"CVCL_0428": ("MIA PaCa-2", "G12C"), "CVCL_1517": ("NCI-H2030", "G12C"),
         "CVCL_1495": ("NCI-H1792", "G12C"), "CVCL_1547": ("NCI-H23", "G12C"),
         "CVCL_0546": ("SW480", "non-G12C"), "CVCL_0459": ("NCI-H460", "non-G12C"),
         "CVCL_0480": ("PANC-1", "non-G12C"), "CVCL_0399": ("LoVo", "non-G12C"),
         "CVCL_0334": ("Hs 766T", "non-G12C"), "CVCL_0023": ("A549", "non-G12C")}
MAPK_PANEL = ["SPRY2", "SPRY4", "ETV4", "ETV5", "DUSP4", "DUSP6", "CCND1",
              "EPHA2", "EPHA4", "PHLDA1", "EGR1"]
SEEDS = [0, 1, 2]
TOPK = 60
t0 = time.time()


def log(m):
    print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)


def normalize(X):
    c = np.asarray(X.sum(axis=1)).ravel(); c[c == 0] = 1
    Xn = sparse.diags(1e4 / c) @ X
    Xn.data = np.log1p(Xn.data)
    return Xn.tocsr()


def balance(cl, seed=0):
    z = np.load(f"{CDIR}/{cl}_meta.npz", allow_pickle=True)
    X = sparse.load_npz(f"{CDIR}/{cl}_X.npz")
    y, plates = z["y"], z["plates"]
    if len(y) == 0 or y.sum() == 0:
        return None, None
    rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]
    keep = [pos]
    for p in np.unique(plates[pos]):
        cand = np.where((y == 0) & (plates == p))[0]
        if len(cand):
            keep.append(rng.choice(cand, min(int((plates[pos] == p).sum()), len(cand)), replace=False))
    sel = rng.permutation(np.concatenate(keep))
    return normalize(X[sel]), y[sel]


def mass_auc(Xtr, ytr):
    n1 = int(ytr.sum()); n0 = len(ytr) - n1
    aucs = np.zeros(Xtr.shape[1])
    for lo in range(0, Xtr.shape[1], 3000):
        block = np.asarray(Xtr[:, lo:lo + 3000].todense())
        r = np.apply_along_axis(rankdata, 0, block)
        u = r[ytr == 1].sum(axis=0) - n1 * (n1 + 1) / 2
        aucs[lo:lo + 3000] = np.maximum(u / (n1 * n0), 1 - u / (n1 * n0))
    return aucs


def main():
    genes = np.load(f"{CDIR}/genes.npy", allow_pickle=True).astype(str)
    gi = {g: i for i, g in enumerate(genes)}
    Xr, yr = balance(REF)
    log(f"reference HOP62: {Xr.shape[0]} cells")
    others = {}
    for cl, (name, grp) in PANEL.items():
        if not os.path.exists(f"{CDIR}/{cl}_meta.npz"):
            log(f"skip {name}: not cached"); continue
        Xo, yo = balance(cl)
        if Xo is None:
            log(f"skip {name}: no cells"); continue
        others[cl] = (Xo, yo, name, grp)
    log(f"panel lines loaded: {len(others)}")

    res = {"reference_line": "HOP62 (KRAS G12C)", "topK": TOPK, "seeds": SEEDS,
           "question": "is the allele readout carried redundantly, or localised in "
                       "particular genes?", "sets": {}}
    per_set = {}
    for s in SEEDS:
        itr, ite = train_test_split(np.arange(len(yr)), test_size=0.4, stratify=yr, random_state=s)
        Xtr, Xte, ytr, yte = Xr[itr], Xr[ite], yr[itr], yr[ite]
        order = np.argsort(mass_auc(Xtr, ytr))[::-1]
        det = np.asarray((Xr > 0).mean(axis=0)).ravel()
        detected = np.where(det >= 0.01)[0]
        rng = np.random.default_rng(100 + s)
        sets = {
            "full_60": order[:60],
            "rank_1_20": order[:20],
            "rank_21_40": order[20:40],
            "rank_41_60": order[40:60],
            "rank_61_120": order[60:120],
            "rank_121_300": order[120:300],
            "rank_301_600": order[300:600],
            "random_60": rng.choice(detected, 60, replace=False),
            "mapk_panel_curated": np.array([gi[g] for g in MAPK_PANEL if g in gi]),
        }
        for label, cols in sets.items():
            if len(cols) == 0:
                continue
            a = np.asarray(Xtr[:, cols].todense())
            sc = StandardScaler().fit(a)
            clf = LogisticRegression(max_iter=3000, C=1.0).fit(sc.transform(a), ytr)
            within = roc_auc_score(yte, clf.decision_function(
                sc.transform(np.asarray(Xte[:, cols].todense()))))
            g12c, nong = [], []
            for cl, (Xo, yo, name, grp) in others.items():
                v = roc_auc_score(yo, clf.decision_function(
                    sc.transform(np.asarray(Xo[:, cols].todense()))))
                v = max(v, 1 - v)
                (g12c if grp == "G12C" else nong).append(v)
            d = per_set.setdefault(label, {"within": [], "g12c": [], "nong": [], "n_genes": len(cols)})
            d["within"].append(within); d["g12c"].append(float(np.mean(g12c)))
            d["nong"].append(float(np.mean(nong)))
        log(f"seed {s} done")

    for label, d in per_set.items():
        w, g, n = float(np.mean(d["within"])), float(np.mean(d["g12c"])), float(np.mean(d["nong"]))
        res["sets"][label] = {"n_genes": d["n_genes"], "within_line_auc": round(w, 4),
                              "transfer_G12C_mean": round(g, 4),
                              "transfer_nonG12C_mean": round(n, 4),
                              "allele_gap": round(g - n, 4)}
        log(f"{label:22} n={d['n_genes']:3d} within {w:.3f} | G12C {g:.3f} | non {n:.3f} | gap {g-n:+.3f}")
    json.dump(res, open(f"{OUTD}/results/tahoe_adagrasib_decomposition.json", "w"), indent=2)
    log("ADAGRASIB DECOMPOSITION COMPLETE")


if __name__ == "__main__":
    main()
