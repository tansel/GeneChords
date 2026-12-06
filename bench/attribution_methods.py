"""Which attribution methods pass the sanity check on gene expression?

`attribution_sanity.py` showed that integrated gradients with a zero baseline
fails the Adebayo test on this pipeline and is substantially an abundance
detector. That result is about one configuration, not about attribution in
general, and the mechanism suggests which others will share the fault.

Integrated gradients with a zero baseline approximates input times average
gradient, so its output is proportional to the input. Input-times-gradient is the
same product without the path integral. Both should track abundance. Saliency
uses gradient magnitude alone and occlusion perturbs the input and measures the
change in output, so neither carries an input factor. Integrated gradients
against a mean-expression baseline replaces x with x minus the mean, which is the
standard correction.

Five configurations, two tests each.

  screen    Attribution from an untrained network, correlated with mean
            expression. Anything that scores high here is reading the input
            rather than the model, and needs no further testing.

  adebayo   Attribution from a model trained on shuffled labels, and from a model
            with every weight tensor randomised, each correlated with the trained
            model's. A second trained seed gives the positive control.

Occlusion runs on fewer samples because it costs one forward pass per pixel.

Run: SANITY_DEVICE=mps PYTORCH_ENABLE_MPS_FALLBACK=1 \
     /opt/anaconda3/envs/deepmapper/bin/python bench/attribution_methods.py
Out: results/attribution_de/attribution_methods.json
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

from attribution_sanity import (accuracy, build_images, device_of, train,
                                compare, TOP_K, SEED)
from pydeepmapper import attribution, backbones
from pydeepmapper.config import BackboneSpec

OUT = "results/attribution_de"
os.makedirs(OUT, exist_ok=True)

# (label, captum method, baseline mode, samples)
CONFIGS = [
    ("integrated_gradients_zero", "integrated_gradients", "zero", 128),
    ("integrated_gradients_mean", "integrated_gradients", "mean", 128),
    ("input_x_gradient", "input_x_gradient", None, 128),
    ("saliency", "saliency", None, 128),
    ("occlusion", "occlusion", None, 8),
]


def attr_of(model, Xt, yt, idx, perm, n_features, adev, method, baseline_mode,
            mean_img=None):
    home = next(model.parameters()).device
    model.to(adev)
    Xb = Xt[idx].to(adev)
    bl = None
    if baseline_mode == "mean":
        bl = mean_img.to(adev).expand_as(Xb).clone()
    imp = attribution.feature_importances(
        model, Xb, yt[idx].to(adev), method, perm, n_features,
        baseline=bl, ig_steps=32, ig_internal_batch=16)
    model.to(home)
    return np.asarray(imp, dtype=np.float64)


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
    n_test = max(1, int(0.25 * len(y)))
    te, tr = order[:n_test], order[n_test:]

    print("\ntraining the models (once, reused across methods)", flush=True)
    ref = train(Xt, yt, tr, num_classes, n_features, SEED, dev)
    print(f"  reference accuracy {accuracy(ref, Xt, yt, te, dev):.3f}", flush=True)
    seed2 = train(Xt, yt, tr, num_classes, n_features, SEED + 101, dev)

    rng = np.random.default_rng(SEED)
    yp = torch.tensor(rng.permutation(y), dtype=torch.int64)
    permmodel = train(Xt, yp, tr, num_classes, n_features, SEED, dev)
    print(f"  shuffled-label accuracy {accuracy(permmodel, Xt, yp, te, dev):.3f}",
          flush=True)

    randmodel = train(Xt, yt, tr, num_classes, n_features, SEED, dev)
    with torch.no_grad():
        for n, p in randmodel.named_parameters():
            if p.dim() > 1:
                torch.nn.init.kaiming_uniform_(p, a=5 ** 0.5)
    print(f"  fully-randomised accuracy {accuracy(randmodel, Xt, yt, te, dev):.3f}",
          flush=True)

    torch.manual_seed(SEED)
    untrained = backbones.build(BackboneSpec(kind="cnn"), num_classes,
                                n_features).to(dev)

    results = {}
    hdr = (f"\n{'method':30s} {'untrained~abund':>15s} {'seed2':>8s} "
           f"{'shuffled':>9s} {'randomised':>11s}")
    print(hdr, flush=True)
    print("  (untrained~abund: high means it reads the input, not the model)",
          flush=True)

    for label, method, bl_mode, n_s in CONFIGS:
        idx = te[:n_s]
        try:
            a_un = attr_of(untrained, Xt, yt, idx, perm, n_features, adev,
                           method, bl_mode, mean_img)
            rho_ab = float(spearmanr(a_un, mean_expr).statistic)
            ov = len(set(np.argsort(-a_un)[:100]) &
                     set(np.argsort(-mean_expr)[:100]))

            a0 = attr_of(ref, Xt, yt, idx, perm, n_features, adev,
                         method, bl_mode, mean_img)
            c2 = compare(a0, attr_of(seed2, Xt, yt, idx, perm, n_features, adev,
                                     method, bl_mode, mean_img))
            cp = compare(a0, attr_of(permmodel, Xt, yp, idx, perm, n_features,
                                     adev, method, bl_mode, mean_img))
            cr = compare(a0, attr_of(randmodel, Xt, yt, idx, perm, n_features,
                                     adev, method, bl_mode, mean_img))
        except Exception as e:                       # a method may be unavailable
            print(f"{label:30s} FAILED: {type(e).__name__}: {e}", flush=True)
            results[label] = {"error": f"{type(e).__name__}: {e}"}
            continue

        results[label] = {
            "n_samples": int(n_s),
            "untrained_vs_abundance_rho": round(rho_ab, 4),
            "untrained_top100_overlap_with_abundance": ov,
            "positive_control_seed2": c2,
            "shuffled_labels": cp,
            "fully_randomised": cr,
            "passes": bool(abs(cp["spearman"]) < 0.5 and abs(cr["spearman"]) < 0.5
                           and c2["spearman"] > 0.5),
            "top20_genes": [str(genes[i]) for i in np.argsort(-a0)[:20]],
        }
        print(f"{label:30s} {rho_ab:+15.3f} {c2['spearman']:+8.3f} "
              f"{cp['spearman']:+9.3f} {cr['spearman']:+11.3f}", flush=True)

    print("\nverdict (a method passes if the two randomised arms decorrelate "
          "while the seed control does not):", flush=True)
    for k, v in results.items():
        if "error" in v:
            continue
        print(f"  {k:30s} {'PASS' if v['passes'] else 'FAIL'}", flush=True)

    with open(f"{OUT}/attribution_methods.json", "w") as fh:
        json.dump({"n_genes": int(n_features), "top_k": TOP_K,
                   "methods": results}, fh, indent=2)
    print(f"\nwrote {OUT}/attribution_methods.json")


if __name__ == "__main__":
    main()
