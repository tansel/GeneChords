"""A fair comparison: DeepMapper as it is actually run, against DeepInsight.

The earlier layout comparison was not fair to DeepMapper. It trained one model on
one arbitrary arrangement, whereas DeepMapper's pipeline runs several passes with
a different arrangement each time and accumulates the result. Averaging over
arrangements is the point of the design, so testing a single arrangement tests
something DeepMapper does not do.

This runs both methods as their authors intend.

  deepmapper    n_passes with a fresh random arrangement each pass, accuracy per
                pass, attribution accumulated across accepted passes
  deepinsight   the fixed t-SNE layout, the same number of passes, differing only
                in training seed since the layout is deterministic
  random_1pass  one arrangement, kept for continuity with the earlier numbers

The Adebayo check then runs on the accumulated attribution rather than on one
pass, which is the object DeepMapper actually reports. Accumulation across
arrangements could in principle average out arrangement-specific artefacts; it
cannot average out abundance, which is the same in every arrangement, so the
prediction is that accumulation stabilises the ranking without rescuing it.

Run on a CUDA box: python bench/deepmapper_vs_deepinsight.py
Out: results/attribution_de/deepmapper_vs_deepinsight.json
"""
from __future__ import annotations
import json, os, sys, time, warnings
sys.path.insert(0, "."); sys.path.insert(0, "bench")
warnings.filterwarnings("ignore")
import numpy as np, torch
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader, TensorDataset
from pydeepmapper import attribution, backbones
from pydeepmapper.config import BackboneSpec
from pydeepmapper.transform import permutation, pixels_to_features, square_dim
from deepinsight_layout import assign_grid

OUT = "results/attribution_de"; os.makedirs(OUT, exist_ok=True)
N_PASSES, EPOCHS, MIN_EPOCHS, PATIENCE, VAL, BATCH = 5, 250, 40, 20, 0.15, 64
N_ATTR, TOPK, SEED = 128, 100, 0
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def images(X, pf, dim):
    return torch.tensor(np.transpose(
        np.pad(X[:, pf], ((0, 0), (0, dim * dim - X.shape[1])))
        .reshape(len(X), dim, dim, 1), (0, 3, 1, 2)), dtype=torch.float32)


def train(Xt, yt, tr, nf, seed):
    torch.manual_seed(seed)
    nv = max(1, int(round(VAL * len(tr)))); val, trf = tr[:nv], tr[nv:]
    m = backbones.build(BackboneSpec(kind="cnn"), 2, nf).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3); lf = torch.nn.CrossEntropyLoss()
    ld = DataLoader(TensorDataset(Xt[trf], yt[trf]), batch_size=BATCH, shuffle=True)
    best, bl, since = None, float("inf"), 0
    for ep in range(EPOCHS):
        m.train()
        for xb, yb in ld:
            opt.zero_grad(); lf(m(xb.to(DEV)), yb.to(DEV)).backward(); opt.step()
        m.eval()
        with torch.no_grad():
            vl = float(lf(m(Xt[val].to(DEV)), yt[val].to(DEV)))
        if vl < bl - 1e-3:
            bl, since = vl, 0
            best = {k: v.detach().clone() for k, v in m.state_dict().items()}
        else: since += 1
        if ep + 1 >= MIN_EPOCHS and since >= PATIENCE: break
    if best: m.load_state_dict(best)
    return m


def acc(m, Xt, yt, i):
    m.eval()
    with torch.no_grad():
        return float((m(Xt[i].to(DEV)).argmax(1).cpu() == yt[i]).float().mean())


def attr(m, Xt, yt, i, pf, nf):
    return np.asarray(attribution.feature_importances(
        m, Xt[i].to(DEV), yt[i].to(DEV), "integrated_gradients", pf, nf,
        ig_steps=32, ig_internal_batch=16), dtype=float)


def run_arm(name, X, y, layouts, nf, dim, te, tr, yt, randomise=False, ylab=None):
    """One arm: N passes, accumulate mean importance and top-K selection frequency."""
    accs, imps, tops = [], [], []
    yy = ylab if ylab is not None else yt
    for p, pf in enumerate(layouts):
        Xt = images(X, pf, dim)
        m = train(Xt, yy, tr, nf, SEED + p)
        if randomise:
            with torch.no_grad():
                for n2, prm in m.named_parameters():
                    if prm.dim() > 1: torch.nn.init.kaiming_uniform_(prm, a=5 ** 0.5)
        a = acc(m, Xt, yt, te); accs.append(a)
        imp = attr(m, Xt, yy, te[:N_ATTR], pf, nf)
        imps.append(imp); tops.append(set(np.argsort(-imp)[:TOPK]))
        print(f"  {name} pass {p+1}/{len(layouts)}: acc {a:.4f}", flush=True)
        del Xt, m
        if DEV == "cuda": torch.cuda.empty_cache()
    freq = np.zeros(nf)
    for t in tops:
        for g in t: freq[g] += 1
    return {"accs": [round(v, 4) for v in accs],
            "mean_acc": round(float(np.mean(accs)), 4),
            "sd": round(float(np.std(accs)), 4)}, np.mean(imps, axis=0), freq / len(tops)


def main():
    z = np.load("cache/cd4_sanity_input.npz", allow_pickle=True)
    X, y, genes = z["X"], z["y"].astype(np.int64), z["genes"]
    nf = X.shape[1]; dim = square_dim(nf, 0)
    print(f"{DEV}; {X.shape[0]} cells, {nf} genes, grid {dim}x{dim}, "
          f"{N_PASSES} passes", flush=True)
    yt = torch.tensor(y, dtype=torch.int64)
    g = torch.Generator().manual_seed(SEED); order = torch.randperm(len(y), generator=g)
    te, tr = order[:500], order[500:]
    mean_expr = X.mean(axis=0)

    t0 = time.time()
    P = PCA(n_components=50, random_state=0).fit_transform(X.T)
    xy = TSNE(n_components=2, init="pca", perplexity=30, random_state=0).fit_transform(P)
    di = assign_grid(xy, dim); di = np.where((di[:nf] >= 0) & (di[:nf] < nf), di[:nf], 0)
    print(f"t-SNE layout built in {time.time()-t0:.0f}s", flush=True)

    dm_layouts = [np.asarray(permutation(SEED + 100 * p, nf)) for p in range(N_PASSES)]
    di_layouts = [di] * N_PASSES

    out = {"n_passes": N_PASSES, "device": DEV, "arms": {}}
    dm_acc, dm_imp, dm_freq = run_arm("deepmapper", X, y, dm_layouts, nf, dim, te, tr, yt)
    di_acc, di_imp, di_freq = run_arm("deepinsight", X, y, di_layouts, nf, dim, te, tr, yt)
    out["arms"]["deepmapper_multipass"] = dm_acc
    out["arms"]["deepinsight_multipass"] = di_acc

    rng = np.random.default_rng(SEED)
    yp = torch.tensor(rng.permutation(y), dtype=torch.int64)
    _, dm_imp_perm, _ = run_arm("dm_shuffled", X, y, dm_layouts, nf, dim, te, tr, yt, ylab=yp)
    _, dm_imp_rand, _ = run_arm("dm_randomised", X, y, dm_layouts, nf, dim, te, tr, yt,
                                randomise=True)

    def cmp(a, b):
        ta, tb = set(np.argsort(-a)[:TOPK]), set(np.argsort(-b)[:TOPK])
        return {"spearman": round(float(spearmanr(a, b).statistic), 4),
                "jaccard": round(len(ta & tb) / len(ta | tb), 4)}

    out["accumulated_attribution"] = {
        "vs_abundance_rho": round(float(spearmanr(dm_imp, mean_expr).statistic), 4),
        "shuffled_labels": cmp(dm_imp, dm_imp_perm),
        "fully_randomised": cmp(dm_imp, dm_imp_rand),
        "top20": [str(genes[i]) for i in np.argsort(-dm_imp)[:20]],
        "n_genes_selected_every_pass": int((dm_freq == 1.0).sum()),
        "n_genes_selected_once": int((dm_freq > 0).sum())}

    print(f"\naccuracy   deepmapper {dm_acc['mean_acc']:.4f} (sd {dm_acc['sd']:.4f})"
          f"   deepinsight {di_acc['mean_acc']:.4f} (sd {di_acc['sd']:.4f})")
    a = out["accumulated_attribution"]
    print(f"accumulated attribution vs abundance rho {a['vs_abundance_rho']:+.3f}")
    print(f"  shuffled labels   {a['shuffled_labels']['spearman']:+.3f}")
    print(f"  fully randomised  {a['fully_randomised']['spearman']:+.3f}")
    print(f"  genes in top-{TOPK} on every pass: {a['n_genes_selected_every_pass']} "
          f"(of {a['n_genes_selected_once']} ever selected)")
    json.dump(out, open(f"{OUT}/deepmapper_vs_deepinsight.json", "w"), indent=2)
    print(f"\nwrote {OUT}/deepmapper_vs_deepinsight.json")


if __name__ == "__main__":
    main()
