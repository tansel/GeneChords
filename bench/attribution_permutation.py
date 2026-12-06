"""Permutation importance, and whether it passes the sanity check the rest failed.

Thirteen gradient, baseline and occlusion methods all failed the Adebayo test on
this pipeline, for one shared reason: on sparse non-negative counts every signal
they use is dominated by which entries are non-zero and how large they are.

Permutation importance does not use any of those signals. It shuffles one gene's
values across cells and measures the drop in AUC, so it destroys the
gene-to-label relationship while leaving the gene's marginal distribution exactly
intact. There is no input factor, no baseline to choose and no spatial pooling.
If any attribution survives on this data type, this is the one.

The same four models as the earlier sweeps: a reference, a second seed as the
positive control, a model trained on shuffled labels, and one with every weight
tensor randomised. A method passes if the two randomised arms decorrelate from
the reference while the seed control does not.

Cost is one forward pass per gene per model over the scored cells, so the sweep
runs on a gene subset: every ribosomal-protein gene, so their ranking can be read
directly, plus a random sample of the rest. A rank correlation over that many
genes is ample for the comparison.

Run: SANITY_DEVICE=mps PYTORCH_ENABLE_MPS_FALLBACK=1 \
     /opt/anaconda3/envs/deepmapper/bin/python bench/attribution_permutation.py
Out: results/attribution_de/attribution_permutation.json
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import warnings

sys.path.insert(0, "/Users/tansel/Dev/deepmapper")
sys.path.insert(0, "bench")
warnings.filterwarnings("ignore")

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from attribution_sanity import (accuracy, build_images, compare, device_of,
                                train, SEED, TOP_K)

OUT = "results/attribution_de"
os.makedirs(OUT, exist_ok=True)
RIBO = re.compile(r"^(RPL|RPS|MRPL|MRPS|RPLP|FAU)", re.I)
N_CELLS = 256
N_RANDOM_GENES = 2000
N_REPEATS = 1


def auc_of(model, Xf, y, dev):
    model.eval()
    with torch.no_grad():
        p = torch.softmax(model(Xf), dim=1)[:, 1].cpu().numpy()
    return roc_auc_score(y, p)


def permutation_importance(model, Xflat, y, cols, dev, rng, label=""):
    """Xflat is (N, P) on `dev`, a flat view of the images. `cols` are the
    flattened pixel indices to test. Columns are shuffled in place and restored,
    which avoids allocating a copy of the batch per gene."""
    shape = (Xflat.shape[0], 1, int(np.sqrt(Xflat.shape[1])),
             int(np.sqrt(Xflat.shape[1])))
    base = auc_of(model, Xflat.view(shape), y, dev)
    imp = np.zeros(len(cols), dtype=np.float64)
    t0 = time.time()
    for i, c in enumerate(cols):
        col = Xflat[:, c].clone()
        for _ in range(N_REPEATS):
            Xflat[:, c] = col[torch.randperm(len(col), device=Xflat.device)]
            imp[i] += base - auc_of(model, Xflat.view(shape), y, dev)
        Xflat[:, c] = col
        if i and i % 500 == 0:
            el = time.time() - t0
            print(f"    {label} {i}/{len(cols)} genes, {el:.0f}s elapsed, "
                  f"{el / i * (len(cols) - i):.0f}s left", flush=True)
    return imp / N_REPEATS, base


def main():
    dev, _ = device_of()
    z = np.load("cache/cd4_sanity_input.npz", allow_pickle=True)
    X, y, genes = z["X"], z["y"].astype(np.int64), z["genes"]
    n_features = X.shape[1]
    num_classes = int(y.max()) + 1
    mean_expr = X.mean(axis=0)
    print(f"device {dev}; {X.shape[0]} cells, {n_features} genes", flush=True)

    Xt, perm = build_images(X, SEED, n_features)
    yt = torch.tensor(y, dtype=torch.int64)
    g = torch.Generator().manual_seed(SEED)
    order = torch.randperm(len(y), generator=g)
    n_test = max(1, int(0.25 * len(y)))
    te, tr = order[:n_test], order[n_test:]

    print("\ntraining the four models", flush=True)
    ref = train(Xt, yt, tr, num_classes, n_features, SEED, dev)
    print(f"  reference {accuracy(ref, Xt, yt, te, dev):.3f}", flush=True)
    seed2 = train(Xt, yt, tr, num_classes, n_features, SEED + 101, dev)
    rng_np = np.random.default_rng(SEED)
    yp = torch.tensor(rng_np.permutation(y), dtype=torch.int64)
    permm = train(Xt, yp, tr, num_classes, n_features, SEED, dev)
    randm = train(Xt, yt, tr, num_classes, n_features, SEED, dev)
    with torch.no_grad():
        for n, p in randm.named_parameters():
            if p.dim() > 1:
                torch.nn.init.kaiming_uniform_(p, a=5 ** 0.5)
    print(f"  shuffled-label {accuracy(permm, Xt, yp, te, dev):.3f}, "
          f"randomised {accuracy(randm, Xt, yt, te, dev):.3f}", flush=True)

    # gene -> flattened pixel: pixel j carries feature perm[j]
    inv = np.empty(n_features, dtype=np.int64)
    inv[np.asarray(perm)] = np.arange(n_features)
    is_rp = np.array([bool(RIBO.match(x)) for x in genes])
    rp_idx = np.where(is_rp)[0]
    rest = np.setdiff1d(np.arange(n_features), rp_idx)
    sub = np.concatenate([rp_idx,
                          rng_np.choice(rest, N_RANDOM_GENES, replace=False)])
    cols = inv[sub]
    print(f"\ntesting {len(sub)} genes ({len(rp_idx)} ribosomal, "
          f"{N_RANDOM_GENES} random) on {N_CELLS} cells", flush=True)

    idx = te[:N_CELLS]
    yv = yt[idx].numpy()
    results, imps = {}, {}
    for name, model, yy in [("reference", ref, yv), ("seed2", seed2, yv),
                            ("shuffled_labels", permm, yp[idx].numpy()),
                            ("fully_randomised", randm, yv)]:
        Xflat = Xt[idx].reshape(len(idx), -1).clone().to(dev)
        imp, base = permutation_importance(model, Xflat, yy, cols, dev, rng_np,
                                           label=name)
        imps[name] = imp
        print(f"  {name:18s} base AUC {base:.4f}, "
              f"max importance {imp.max():+.4f}", flush=True)
        del Xflat

    a0 = imps["reference"]
    rho_ab = float(spearmanr(a0, mean_expr[sub]).statistic)
    out = {"n_genes_tested": int(len(sub)), "n_cells": N_CELLS,
           "reference_vs_abundance_rho": round(rho_ab, 4), "arms": {}}
    print(f"\n{'arm':20s} {'spearman':>10s} {'top100 jaccard':>16s}")
    for name in ["seed2", "shuffled_labels", "fully_randomised"]:
        c = compare(a0, imps[name])
        out["arms"][name] = c
        print(f"{name:20s} {c['spearman']:+10.3f} {c[f'top{TOP_K}_jaccard']:16.3f}")
    ok = (abs(out["arms"]["shuffled_labels"]["spearman"]) < 0.5
          and abs(out["arms"]["fully_randomised"]["spearman"]) < 0.5
          and out["arms"]["seed2"]["spearman"] > 0.5)
    out["passes"] = bool(ok)
    print(f"\nreference importance vs abundance: rho {rho_ab:+.3f}")
    print(f"VERDICT: {'PASS' if ok else 'FAIL'}")

    top = np.argsort(-a0)[:20]
    out["top20_genes"] = [str(genes[sub[i]]) for i in top]
    out["ribosomal_share_of_top100"] = float(
        is_rp[sub[np.argsort(-a0)[:100]]].mean())
    print(f"top 20: {', '.join(out['top20_genes'][:10])}")
    print(f"ribosomal share of top 100: {out['ribosomal_share_of_top100']:.1%}")

    with open(f"{OUT}/attribution_permutation.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nwrote {OUT}/attribution_permutation.json")


if __name__ == "__main__":
    main()
