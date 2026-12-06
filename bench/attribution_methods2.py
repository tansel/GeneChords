"""Extended attribution sweep: every captum method feasible at this scale.

`attribution_methods.py` covered the four methods the pydeepmapper attribution
module exposes. This adds the rest, including DeepLift, which the 1K1K notebooks
used alongside saliency, and Grad-CAM, which was asked for specifically.

Methods are called through captum directly rather than through the library, so
the library is not modified for the sake of a test. Back-projection from pixels
to features uses the same inverse permutation the library uses.

Two families behave differently and the distinction is the point of the sweep.
Methods that multiply by the input (integrated gradients against a zero
baseline, input times gradient, DeepLift with a zero baseline) carry an input
factor and so track abundance on sparse counts. Methods that do not (saliency,
guided backprop, deconvolution, Grad-CAM) have no such term.

Grad-CAM is included but should be read with a caveat stated in the output: it
produces a map at the resolution of a convolutional feature map, which is then
upsampled. On imagified data one pixel is one gene and neighbouring pixels are
unrelated genes, so any spatial pooling blurs across genes that have nothing to
do with each other.

Run: SANITY_DEVICE=mps PYTORCH_ENABLE_MPS_FALLBACK=1 \
     /opt/anaconda3/envs/deepmapper/bin/python bench/attribution_methods2.py
Out: results/attribution_de/attribution_methods2.json
"""

from __future__ import annotations

import json
import os
import sys
import warnings

sys.path.insert(0, "/Users/tansel/Dev/deepmapper")
sys.path.insert(0, "bench")
warnings.filterwarnings("ignore")

import numpy as np
import torch
from scipy.stats import spearmanr

from attribution_sanity import (accuracy, build_images, compare, device_of,
                                train, SEED, TOP_K)
from pydeepmapper import backbones
from pydeepmapper.config import BackboneSpec
from pydeepmapper.transform import pixels_to_features

OUT = "results/attribution_de"
os.makedirs(OUT, exist_ok=True)
N_SAMPLES = 128


def attr_pixels(model, X, targets, method, mean_img=None):
    from captum.attr import (DeepLift, Deconvolution, GradientShap,
                             GuidedBackprop, LayerAttribution, LayerGradCam,
                             NoiseTunnel, Saliency)
    X = X.clone().requires_grad_(True)
    if method == "deeplift":
        a = DeepLift(model).attribute(X, baselines=torch.zeros_like(X),
                                      target=targets)
    elif method == "deeplift_mean":
        bl = mean_img.expand_as(X).clone()
        a = DeepLift(model).attribute(X, baselines=bl, target=targets)
    elif method == "guided_backprop":
        a = GuidedBackprop(model).attribute(X, target=targets)
    elif method == "deconvolution":
        a = Deconvolution(model).attribute(X, target=targets)
    elif method == "gradient_shap":
        bl = torch.cat([torch.zeros_like(X[:1]), mean_img], dim=0)
        a = GradientShap(model).attribute(X, baselines=bl, target=targets,
                                          n_samples=8, stdevs=0.09)
    elif method == "smoothgrad":
        a = NoiseTunnel(Saliency(model)).attribute(
            X, target=targets, nt_type="smoothgrad", nt_samples=8, stdevs=0.1)
    elif method == "grad_cam":
        layer = model.features[12]
        g = LayerGradCam(model, layer).attribute(X, target=targets,
                                                 relu_attributions=False)
        a = LayerAttribution.interpolate(g, (X.shape[2], X.shape[3]),
                                         interpolate_mode="bilinear")
    else:
        raise ValueError(method)
    return a.detach().abs().sum(dim=1).cpu().numpy()


def attr_of(model, Xt, yt, idx, perm, n_features, adev, method, mean_img):
    home = next(model.parameters()).device
    model.to(adev)
    pix = attr_pixels(model, Xt[idx].to(adev), yt[idx].to(adev), method,
                      mean_img.to(adev))
    model.to(home)
    return np.asarray(pixels_to_features(pix.mean(axis=0), perm, n_features),
                      dtype=np.float64)


METHODS = ["deeplift", "deeplift_mean", "guided_backprop", "deconvolution",
           "gradient_shap", "smoothgrad", "grad_cam"]


def main():
    dev, adev = device_of()
    z = np.load("cache/cd4_sanity_input.npz", allow_pickle=True)
    X, y, genes = z["X"], z["y"].astype(np.int64), z["genes"]
    n_features = X.shape[1]
    num_classes = int(y.max()) + 1
    mean_expr = X.mean(axis=0)
    print(f"device {dev}; {X.shape[0]} cells, {n_features} genes", flush=True)

    Xt, perm = build_images(X, SEED, n_features)
    yt = torch.tensor(y, dtype=torch.int64)
    mean_img = Xt.mean(dim=0, keepdim=True)
    g = torch.Generator().manual_seed(SEED)
    order = torch.randperm(len(y), generator=g)
    te, tr = order[:max(1, int(0.25 * len(y)))], order[max(1, int(0.25 * len(y))):]
    idx = te[:N_SAMPLES]

    print("\ntraining (same four models as the first sweep)", flush=True)
    ref = train(Xt, yt, tr, num_classes, n_features, SEED, dev)
    print(f"  reference {accuracy(ref, Xt, yt, te, dev):.3f}", flush=True)
    seed2 = train(Xt, yt, tr, num_classes, n_features, SEED + 101, dev)
    rng = np.random.default_rng(SEED)
    yp = torch.tensor(rng.permutation(y), dtype=torch.int64)
    permm = train(Xt, yp, tr, num_classes, n_features, SEED, dev)
    randm = train(Xt, yt, tr, num_classes, n_features, SEED, dev)
    with torch.no_grad():
        for n, p in randm.named_parameters():
            if p.dim() > 1:
                torch.nn.init.kaiming_uniform_(p, a=5 ** 0.5)
    torch.manual_seed(SEED)
    untrained = backbones.build(BackboneSpec(kind="cnn"), num_classes,
                                n_features).to(dev)

    results = {}
    print(f"\n{'method':22s} {'untrained~abund':>15s} {'seed2':>8s} "
          f"{'shuffled':>9s} {'randomised':>11s}  verdict", flush=True)
    for m in METHODS:
        try:
            a_un = attr_of(untrained, Xt, yt, idx, perm, n_features, adev, m, mean_img)
            rho_ab = float(spearmanr(a_un, mean_expr).statistic)
            a0 = attr_of(ref, Xt, yt, idx, perm, n_features, adev, m, mean_img)
            c2 = compare(a0, attr_of(seed2, Xt, yt, idx, perm, n_features, adev, m, mean_img))
            cp = compare(a0, attr_of(permm, Xt, yp, idx, perm, n_features, adev, m, mean_img))
            cr = compare(a0, attr_of(randm, Xt, yt, idx, perm, n_features, adev, m, mean_img))
        except Exception as e:
            print(f"{m:22s} FAILED: {type(e).__name__}: {str(e)[:60]}", flush=True)
            results[m] = {"error": f"{type(e).__name__}: {e}"}
            continue
        ok = (abs(cp["spearman"]) < 0.5 and abs(cr["spearman"]) < 0.5
              and c2["spearman"] > 0.5)
        results[m] = {"untrained_vs_abundance_rho": round(rho_ab, 4),
                      "positive_control_seed2": c2, "shuffled_labels": cp,
                      "fully_randomised": cr, "passes": bool(ok),
                      "top20_genes": [str(genes[i]) for i in np.argsort(-a0)[:20]]}
        print(f"{m:22s} {rho_ab:+15.3f} {c2['spearman']:+8.3f} "
              f"{cp['spearman']:+9.3f} {cr['spearman']:+11.3f}  "
              f"{'PASS' if ok else 'FAIL'}", flush=True)

    with open(f"{OUT}/attribution_methods2.json", "w") as fh:
        json.dump({"n_genes": int(n_features), "n_samples": N_SAMPLES,
                   "top_k": TOP_K, "methods": results,
                   "grad_cam_caveat": "Grad-CAM pools spatially; on an "
                   "arbitrary feature-to-pixel layout neighbouring pixels are "
                   "unrelated genes, so its map blurs across them"}, fh, indent=2)
    print(f"\nwrote {OUT}/attribution_methods2.json")


if __name__ == "__main__":
    main()
