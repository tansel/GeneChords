"""Does a locality-preserving layout rescue spatially pooling attribution?

The layout used throughout is random by design, so no conclusion depends on
pixel adjacency. That is why Grad-CAM is meaningless here: it pools over genes
that have nothing to do with each other. DeepInsight's premise is the opposite,
that co-varying features should sit near one another so convolution can exploit
proximity.

This builds a layout with genuine locality and reruns the sanity check. Genes are
embedded by PCA of the gene-by-cell matrix, ordered along the first component so
that co-varying genes are adjacent in one dimension, then written onto the grid
along a Hilbert curve, which carries 1D adjacency into 2D. It is not DeepInsight's
t-SNE placement, but it has the property that matters for the test: neighbouring
pixels are correlated genes.

If Grad-CAM passes here and fails on the random layout, the failure is the
layout's and locality-preserving arrangements keep spatial attribution available.
If it fails on both, the problem is the data type.
"""
from __future__ import annotations
import json, os, sys, warnings
sys.path.insert(0, "/Users/tansel/Dev/deepmapper"); sys.path.insert(0, "bench")
warnings.filterwarnings("ignore")
import numpy as np, torch
from scipy.stats import spearmanr
from attribution_sanity import accuracy, compare, device_of, train, SEED, TOP_K
from attribution_methods2 import attr_pixels
from pydeepmapper import backbones
from pydeepmapper.config import BackboneSpec
from pydeepmapper.transform import square_dim, pixels_to_features

OUT = "results/attribution_de"; os.makedirs(OUT, exist_ok=True)
N_SAMPLES = 128


def hilbert_order(order_1d, dim):
    """Place a 1D ordering on a dim x dim grid along a Hilbert curve."""
    def d2xy(n, d):
        x = y = 0; t = d; s = 1
        while s < n:
            rx = 1 & (t // 2); ry = 1 & (t ^ rx)
            if ry == 0:
                if rx == 1: x, y = s - 1 - x, s - 1 - y
                x, y = y, x
            x += s * rx; y += s * ry; t //= 4; s *= 2
        return x, y
    n = 1
    while n < dim: n *= 2
    pos = np.full(dim * dim, -1, dtype=np.int64)
    k = 0
    for d in range(n * n):
        x, y = d2xy(n, d)
        if x < dim and y < dim and k < len(order_1d):
            pos[y * dim + x] = order_1d[k]; k += 1
    return pos


def main():
    dev, adev = device_of()
    z = np.load("cache/cd4_sanity_input.npz", allow_pickle=True)
    X, y, genes = z["X"], z["y"].astype(np.int64), z["genes"]
    nf = X.shape[1]; dim = square_dim(nf, 0)
    print(f"device {dev}; {X.shape[0]} cells, {nf} genes, grid {dim}x{dim}", flush=True)

    Xc = X - X.mean(axis=0, keepdims=True)
    u, s, vt = np.linalg.svd(Xc[np.random.default_rng(0).choice(len(X), 500, False)],
                             full_matrices=False)
    pc1 = vt[0]
    order_1d = np.argsort(pc1)
    print(f"  ordered genes on PC1 (explains {s[0]**2/ (s**2).sum():.1%} of variance)",
          flush=True)

    pix2gene = hilbert_order(order_1d, dim)
    valid = pix2gene >= 0
    perm = pix2gene[:nf].copy()
    perm[perm < 0] = np.setdiff1d(np.arange(nf), perm[perm >= 0])[:int((perm < 0).sum())]

    # locality check: correlation of adjacent pixels' genes vs random pairs
    sub = np.random.default_rng(1).choice(nf - 1, 2000, replace=False)
    adj = [abs(np.corrcoef(X[:, perm[i]], X[:, perm[i + 1]])[0, 1]) for i in sub]
    rnd = [abs(np.corrcoef(X[:, np.random.default_rng(i).integers(nf)],
                           X[:, np.random.default_rng(i + 7).integers(nf)])[0, 1])
           for i in range(2000)]
    adj = np.nan_to_num(adj); rnd = np.nan_to_num(rnd)
    print(f"  adjacent-pixel |r| {np.mean(adj):.4f} vs random pairs {np.mean(rnd):.4f} "
          f"({np.mean(adj)/max(np.mean(rnd),1e-9):.1f}x)", flush=True)

    Xi = np.transpose(np.pad(X[:, perm], ((0, 0), (0, dim * dim - nf)))
                      .reshape(len(X), dim, dim, 1), (0, 3, 1, 2))
    Xt = torch.tensor(Xi, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.int64)
    g = torch.Generator().manual_seed(SEED)
    order = torch.randperm(len(y), generator=g)
    te, tr = order[:500], order[500:]
    ref = train(Xt, yt, tr, 2, nf, SEED, dev)
    print(f"\nreference accuracy on the locality layout "
          f"{accuracy(ref, Xt, yt, te, dev):.3f}", flush=True)
    seed2 = train(Xt, yt, tr, 2, nf, SEED + 101, dev)
    randm = train(Xt, yt, tr, 2, nf, SEED, dev)
    with torch.no_grad():
        for n, p in randm.named_parameters():
            if p.dim() > 1: torch.nn.init.kaiming_uniform_(p, a=5**0.5)
    torch.manual_seed(SEED)
    untr = backbones.build(BackboneSpec(kind="cnn"), 2, nf).to(dev)

    idx = te[:N_SAMPLES]; mean_img = Xt.mean(dim=0, keepdim=True)
    mean_expr = X.mean(axis=0)

    def A(model, m):
        home = next(model.parameters()).device; model.to(adev)
        pix = attr_pixels(model, Xt[idx].to(adev), yt[idx].to(adev), m,
                          mean_img.to(adev))
        model.to(home)
        return np.asarray(pixels_to_features(pix.mean(axis=0), perm, nf), dtype=float)

    out = {"layout": "PC1 ordering on a Hilbert curve",
           "adjacent_corr": round(float(np.mean(adj)), 4),
           "random_corr": round(float(np.mean(rnd)), 4), "methods": {}}
    print(f"\n{'method':18s} {'untrained~abund':>15s} {'seed2':>8s} {'randomised':>11s}  verdict")
    for m in ["grad_cam", "guided_backprop", "deeplift"]:
        try:
            au = A(untr, m); a0 = A(ref, m)
            rho = float(spearmanr(au, mean_expr).statistic)
            c2 = compare(a0, A(seed2, m)); cr = compare(a0, A(randm, m))
            ok = abs(cr["spearman"]) < 0.5 and c2["spearman"] > 0.5
            out["methods"][m] = {"untrained_vs_abundance_rho": round(rho, 4),
                                 "seed2": c2, "fully_randomised": cr, "passes": bool(ok)}
            print(f"{m:18s} {rho:+15.3f} {c2['spearman']:+8.3f} {cr['spearman']:+11.3f}"
                  f"  {'PASS' if ok else 'FAIL'}", flush=True)
        except Exception as e:
            print(f"{m:18s} FAILED {type(e).__name__}: {str(e)[:50]}", flush=True)
    json.dump(out, open(f"{OUT}/locality_layout.json", "w"), indent=2)
    print(f"\nwrote {OUT}/locality_layout.json")


if __name__ == "__main__":
    main()
