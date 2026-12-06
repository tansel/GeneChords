"""A fair test of DeepInsight's premise: does locality help the model, or only the explanation?

DeepInsight (Sharma et al. 2019) places co-varying features near one another with
a locality-preserving embedding, on the argument that convolution can then
exploit spatial proximity. DeepMapper departs from this with an arbitrary seeded
layout and makes no locality claim.

An earlier test here used a crude locality proxy, genes ordered on the first
principal component and written along a Hilbert curve, which cost accuracy
(0.930 against 0.962) and made Grad-CAM pass its sanity check. That proxy is too
weak to test DeepInsight, since PC1 explains 1.4% of the variance.

This builds the real thing: genes embedded in two dimensions by t-SNE over their
expression profiles, then assigned to grid cells by nearest free position, which
is DeepInsight's construction. Three layouts are compared on the same data, the
same architecture and the same splits:

  random          the arrangement DeepMapper uses
  pc1_hilbert     the weak proxy, kept for continuity
  deepinsight     t-SNE placement

Reported for each: locality achieved, accuracy, and whether Grad-CAM passes the
Adebayo randomisation test. The two questions DeepInsight's premise and this
work's finding pull apart are whether locality buys accuracy and whether it buys
attribution.

Run: SANITY_DEVICE=mps PYTORCH_ENABLE_MPS_FALLBACK=1 python bench/deepinsight_layout.py
Out: results/attribution_de/deepinsight_layout.json
"""
from __future__ import annotations
import json, os, sys, time, warnings
sys.path.insert(0, "/Users/tansel/Dev/deepmapper"); sys.path.insert(0, "bench")
warnings.filterwarnings("ignore")
import numpy as np, torch
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from attribution_sanity import accuracy, compare, device_of, train, SEED
from attribution_methods2 import attr_pixels
from pydeepmapper import backbones
from pydeepmapper.config import BackboneSpec
from pydeepmapper.transform import permutation, square_dim, pixels_to_features
from locality_layout import hilbert_order

OUT = "results/attribution_de"; os.makedirs(OUT, exist_ok=True)
N_SAMPLES = 128


def assign_grid(xy, dim):
    """DeepInsight-style: scale the embedding to the grid, then give each gene the
    nearest free cell. Collisions are resolved in order of distance to the ideal
    spot, so densely embedded regions spread outward rather than overwriting."""
    xy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0) + 1e-9) * (dim - 1)
    cells = np.stack(np.meshgrid(np.arange(dim), np.arange(dim)), -1).reshape(-1, 2)
    free = np.ones(len(cells), bool)
    tree = cKDTree(cells)
    perm = np.full(dim * dim, -1, dtype=np.int64)
    order = np.argsort(np.linalg.norm(xy - xy.mean(0), axis=1))
    for gi in order:
        k = 1
        while True:
            _, idx = tree.query(xy[gi], k=k)
            idx = np.atleast_1d(idx)
            cand = [i for i in idx if free[i]]
            if cand:
                perm[cand[0]] = gi; free[cand[0]] = False; break
            k = min(k * 4, len(cells))
    return perm


def locality(X, perm, nf, dim, rng):
    # layouts differ in length: the random one is nf long, grid ones dim*dim
    sub = rng.choice(len(perm) - 1, 2000, replace=False)
    a = []
    for i in sub:
        g1, g2 = perm[i], perm[i + 1]
        if 0 <= g1 < nf and 0 <= g2 < nf:
            c = np.corrcoef(X[:, g1], X[:, g2])[0, 1]
            if np.isfinite(c): a.append(abs(c))
    r = [abs(np.corrcoef(X[:, rng.integers(nf)], X[:, rng.integers(nf)])[0, 1])
         for _ in range(2000)]
    return float(np.mean(a)), float(np.nanmean(r))


def main():
    dev, adev = device_of()
    z = np.load("cache/cd4_sanity_input.npz", allow_pickle=True)
    X, y, genes = z["X"], z["y"].astype(np.int64), z["genes"]
    nf = X.shape[1]; dim = square_dim(nf, 0)
    mean_expr = X.mean(axis=0)
    print(f"device {dev}; {X.shape[0]} cells, {nf} genes, grid {dim}x{dim}", flush=True)

    print("embedding genes with PCA(50) then t-SNE (this is the slow part)", flush=True)
    t0 = time.time()
    P = PCA(n_components=50, random_state=0).fit_transform(X.T)
    xy = TSNE(n_components=2, init="pca", perplexity=30, random_state=0,
              max_iter=500).fit_transform(P)
    print(f"  t-SNE done in {time.time()-t0:.0f}s", flush=True)

    rng = np.random.default_rng(0)
    layouts = {"random": np.asarray(permutation(SEED, nf)),
               "pc1_hilbert": None, "deepinsight": None}
    pc1 = PCA(n_components=1, random_state=0).fit(X).components_[0]
    ph = hilbert_order(np.argsort(pc1), dim)
    # the grid is 23 cells larger than the gene count; unfilled cells are padding
    left = np.setdiff1d(np.arange(nf), ph[ph >= 0])
    holes = np.where(ph < 0)[0]
    for k, h in enumerate(holes[:len(left)]):
        ph[h] = left[k]
    layouts["pc1_hilbert"] = ph[:dim * dim]
    layouts["deepinsight"] = assign_grid(xy, dim)

    yt = torch.tensor(y, dtype=torch.int64)
    g = torch.Generator().manual_seed(SEED)
    order = torch.randperm(len(y), generator=g); te, tr = order[:500], order[500:]
    out = {"n_genes": int(nf), "grid": int(dim), "layouts": {}}

    print(f"\n{'layout':14s} {'adj |r|':>9s} {'rand |r|':>9s} {'ratio':>7s} "
          f"{'accuracy':>9s} {'gradcam rand':>13s} {'seed2':>7s}  verdict")
    for name, pm in layouts.items():
        pm = np.asarray(pm)
        pf = pm[:nf] if len(pm) >= nf else pm
        valid = (pf >= 0) & (pf < nf)
        pf = np.where(valid, pf, 0)
        Xi = np.transpose(np.pad(X[:, pf], ((0, 0), (0, dim * dim - nf)))
                          .reshape(len(X), dim, dim, 1), (0, 3, 1, 2))
        Xt = torch.tensor(Xi, dtype=torch.float32)
        la, lr = locality(X, pm, nf, dim, np.random.default_rng(1))
        ref = train(Xt, yt, tr, 2, nf, SEED, dev)
        acc = accuracy(ref, Xt, yt, te, dev)
        seed2 = train(Xt, yt, tr, 2, nf, SEED + 101, dev)
        randm = train(Xt, yt, tr, 2, nf, SEED, dev)
        with torch.no_grad():
            for n2, p in randm.named_parameters():
                if p.dim() > 1: torch.nn.init.kaiming_uniform_(p, a=5**0.5)
        idx = te[:N_SAMPLES]; mi = Xt.mean(dim=0, keepdim=True)

        def A(model):
            home = next(model.parameters()).device; model.to(adev)
            pix = attr_pixels(model, Xt[idx].to(adev), yt[idx].to(adev),
                              "grad_cam", mi.to(adev))
            model.to(home)
            return np.asarray(pixels_to_features(pix.mean(axis=0), pf, nf), dtype=float)

        a0 = A(ref); c2 = compare(a0, A(seed2)); cr = compare(a0, A(randm))
        ok = abs(cr["spearman"]) < 0.5 and c2["spearman"] > 0.5
        out["layouts"][name] = {"adjacent_corr": round(la, 4), "random_corr": round(lr, 4),
                                "locality_ratio": round(la / max(lr, 1e-9), 2),
                                "accuracy": round(acc, 4), "gradcam_seed2": c2,
                                "gradcam_randomised": cr, "gradcam_passes": bool(ok)}
        print(f"{name:14s} {la:9.4f} {lr:9.4f} {la/max(lr,1e-9):7.1f} {acc:9.4f} "
              f"{cr['spearman']:+13.3f} {c2['spearman']:+7.3f}  "
              f"{'PASS' if ok else 'FAIL'}", flush=True)
        del Xt
    json.dump(out, open(f"{OUT}/deepinsight_layout.json", "w"), indent=2)
    print(f"\nwrote {OUT}/deepinsight_layout.json")


if __name__ == "__main__":
    main()
