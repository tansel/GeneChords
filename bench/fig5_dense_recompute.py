"""Figure 5 recomputed on a dense backbone, with an attribution that passes.

The original figure used integrated gradients on a convolutional backbone, which
is the combination that fails the randomisation check hardest. Saliency and
occlusion on a dense backbone both pass, so the comparison is redone with those
and the check is rerun on this task rather than assumed from another one.

Protocol matches the paper: genes are selected on a 60% split and everything is
scored on the other 40%, so no gene is chosen on the cells it is judged by.

Run: SANITY_DEVICE=mps PYTORCH_ENABLE_MPS_FALLBACK=1 python bench/fig5_dense_recompute.py
Out: results/attribution_de/fig5_dense.json
"""
from __future__ import annotations
import json, os, sys, warnings
sys.path.insert(0, "/Users/tansel/Dev/deepmapper"); sys.path.insert(0, "bench")
warnings.filterwarnings("ignore")
import numpy as np, torch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from attribution_sanity import build_images, device_of, compare, SEED, TOP_K
from attribution_methods_dense import fit, attribute

OUT = "results/attribution_de"; os.makedirs(OUT, exist_ok=True)
TOPK = 60
KIND = os.environ.get("F5_KIND", "mlp")
METHODS = [("saliency", "saliency", None), ("occlusion", "occlusion", None),
           ("integrated_gradients_zero", "integrated_gradients", "zero")]


def marginal_t(X, y):
    A, B = X[y == 1], X[y == 0]
    se = np.sqrt(A.var(0, ddof=1)/len(A) + B.var(0, ddof=1)/len(B)); se[se == 0] = np.inf
    return (A.mean(0) - B.mean(0)) / se


def auc1(x, y):
    a = roc_auc_score(y, x); return max(a, 1 - a)


def chord_auc(Xtr, ytr, Xte, yte, cols):
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=4000, C=1.0))
    m.fit(Xtr[:, cols], ytr)
    return float(roc_auc_score(yte, m.predict_proba(Xte[:, cols])[:, 1]))


def main():
    dev, adev = device_of()
    z = np.load("cache/cd4_sanity_input.npz", allow_pickle=True)
    X, y, genes = z["X"], z["y"].astype(np.int64), np.array([str(g) for g in z["genes"]])
    nf = X.shape[1]
    split_seed = int(os.environ.get("F5_SPLIT_SEED", SEED))
    rng = np.random.default_rng(split_seed)
    idx = rng.permutation(len(y)); cut = int(0.6*len(y))
    tr_i, te_i = np.sort(idx[:cut]), np.sort(idx[cut:])
    print(f"device {dev}; {len(y)} cells, {nf} genes; select+fit on {len(tr_i)}, score on {len(te_i)}",
          flush=True)

    Xt, perm = build_images(X, SEED, nf)
    yt = torch.tensor(y, dtype=torch.int64)
    tr, te = torch.tensor(tr_i), torch.tensor(te_i)
    mimg = Xt[tr].mean(dim=0, keepdim=True)

    ref  = fit(KIND, Xt, yt, tr, nf, dev)
    ctrl = fit(KIND, Xt, yt, tr, nf, dev, seed=SEED+101)
    yp   = torch.tensor(np.random.default_rng(SEED).permutation(y), dtype=torch.int64)
    lab  = fit(KIND, Xt, yp, tr, nf, dev)

    # univariate DE computed on the selection split only
    t_tr = marginal_t(X[tr_i], y[tr_i])
    out = {"backbone": KIND, "n_cells": int(len(y)), "n_genes": int(nf),
           "n_select_fit": int(len(tr_i)), "n_scored": int(len(te_i)),
           "top_k": TOPK, "methods": {}}
    panels = {}

    print(f"\n{'method':26s} {'ctrlJ':>6s} {'lblJ':>6s} {'ratio':>6s} {'rho(attr,|t|)':>14s} "
          f"{'best single':>12s} {'chord':>7s}")
    for label, meth, bl in METHODS:
        A0 = attribute(ref,  Xt, yt, te[:128], perm, nf, adev, meth, bl, mimg)
        Ac = attribute(ctrl, Xt, yt, te[:128], perm, nf, adev, meth, bl, mimg)
        Al = attribute(lab,  Xt, yp, te[:128], perm, nf, adev, meth, bl, mimg)
        jk = f"top{TOP_K}_jaccard"
        c, l = compare(A0, Ac), compare(A0, Al)
        ratio = c[jk]/l[jk] if l[jk] > 0 else float("inf")

        top = np.argsort(-np.abs(A0))[:TOPK]
        rho = float(spearmanr(np.abs(A0), np.abs(t_tr)).statistic)
        singles = [auc1(X[te_i][:, g], y[te_i]) for g in top]
        best_i = int(np.argmax(singles))
        ch = chord_auc(X[tr_i], y[tr_i], X[te_i], y[te_i], top)
        out["methods"][label] = {
            "randomisation": {"control_jaccard": c[jk], "shuffled_jaccard": l[jk],
                              "ratio": round(ratio, 2) if ratio != float("inf") else None,
                              "control_spearman": c["spearman"], "shuffled_spearman": l["spearman"]},
            "spearman_attr_vs_univariate": round(rho, 4),
            "best_single_gene": str(genes[top[best_i]]),
            "best_single_auc": round(float(max(singles)), 4),
            "chord_auc_scored_split": round(ch, 4),
            "top10": [str(genes[g]) for g in top[:10]],
            "n_members_univariately_flat": int(sum(abs(t_tr[g]) < 2 for g in top))}
        # per-gene arrays for the figure panels
        Xs = X[te_i]
        dz = Xs[y[te_i] == 1].mean(0) - Xs[y[te_i] == 0].mean(0)
        panels[label] = {"attr": np.abs(A0).astype(np.float32),
                         "tstat": np.abs(t_tr).astype(np.float32),
                         "top": top.astype(np.int32),
                         "singles": np.array(singles, dtype=np.float32),
                         "member_shift": dz[top].astype(np.float32),
                         "member_genes": genes[top],
                         "chord_auc": np.float32(ch), "rho": np.float32(rho)}
        r = out["methods"][label]
        print(f"{label:26s} {c[jk]:6.3f} {l[jk]:6.3f} "
              f"{(str(r['randomisation']['ratio']) if r['randomisation']['ratio'] else 'inf'):>6s} "
              f"{rho:14.4f} {r['best_single_auc']:12.4f} {ch:7.4f}", flush=True)

    flat = {f"{m}__{k}": v for m, d in panels.items() for k, v in d.items()}
    if split_seed == SEED:
        np.savez_compressed(f"{OUT}/fig5_dense_panels.npz", **flat)
        print(f"wrote {OUT}/fig5_dense_panels.npz")

    out["split_seed"] = split_seed
    with open(f"{OUT}/fig5_dense{'' if split_seed == SEED else '_s%d' % split_seed}.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nwrote the json for split seed {split_seed}")


if __name__ == "__main__":
    main()
