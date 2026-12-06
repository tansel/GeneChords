"""Every attribution method, on a dense backbone and a convolutional one, side by side.

The thirteen-methods-fail result was measured on a convolutional model and judged
mostly on Spearman. Both of those turned out to be the wrong choice: Spearman sits
above 0.98 for every architecture in every arm because |attribution| tracks mean
expression at about +0.87 and that floor survives destroying the model, and the
convolutional backbones are the ones whose attributions ignore the model entirely.

This reruns the whole method list on mlp and cnn, on identical OneK1K data with the
split taken on donor, and reports top-K Jaccard alongside Spearman so the two can be
compared directly. The positive control, two independently trained models on the true
labels, is the ceiling; the randomisation arms are the floor. A method passes if the
ceiling is clearly above the floor.

Run: SANITY_DEVICE=mps PYTORCH_ENABLE_MPS_FALLBACK=1 python bench/attribution_methods_dense.py
Out: results/attribution_de/attribution_methods_dense.json
"""
from __future__ import annotations
import json, os, sys, time, warnings
sys.path.insert(0, "/Users/tansel/Dev/deepmapper"); sys.path.insert(0, "bench")
warnings.filterwarnings("ignore")
import gc
import numpy as np, torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from pydeepmapper import attribution, backbones
from pydeepmapper.config import BackboneSpec
from pydeepmapper.transform import pixels_to_features
from attribution_sanity import build_images, device_of, compare, SEED, TOP_K
from attribution_sanity import EPOCHS, MIN_EPOCHS, PATIENCE, MIN_DELTA, VAL_SIZE, BATCH

OUT = "results/attribution_de"; os.makedirs(OUT, exist_ok=True)
N = int(os.environ.get("M_N", 2000))
KINDS = os.environ.get("M_KINDS", "mlp,cnn").split(",")
N_SAMPLES = int(os.environ.get("M_SAMPLES", 64))
OCCL_SAMPLES = 4            # occlusion is far slower than the gradient methods

CAPTUM_NATIVE = {"integrated_gradients", "saliency", "input_x_gradient", "occlusion"}
EXTRA = ["deeplift", "deeplift_mean", "guided_backprop", "deconvolution",
         "gradient_shap", "smoothgrad"]
CONV_ONLY = {"grad_cam"}


def fit(kind, Xt, yt, tr, nf, dev, seed=SEED):
    yt2 = yt
    torch.manual_seed(seed)
    n_val = max(1, int(round(VAL_SIZE * len(tr))))
    val, trf = tr[:n_val], tr[n_val:]
    model = backbones.build(BackboneSpec(kind=kind), 2, nf).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.CrossEntropyLoss()
    # A DataLoader over TensorDataset(Xt[trf]) copies the whole training tensor,
    # about 215 MB here, and that copy is what the OOM killer kept taking. Dense
    # backbones batch fine from an index; the conv ones need a contiguous batch
    # because their forward does a view, so they pay for a per-batch copy instead.
    # The conv backbones' backward pass needs a batch that came from a contiguous
    # source, so they get a DataLoader over a materialised copy of the training
    # tensor. The dense ones index straight into Xt and pay nothing, which is what
    # keeps the 10,000-cell runs inside memory.
    is_conv = kind.startswith(("cnn", "resnet", "vit"))
    loader = None
    if is_conv:
        from torch.utils.data import DataLoader, TensorDataset
        loader = DataLoader(TensorDataset(Xt[trf].contiguous(), yt2[trf]),
                            batch_size=BATCH, shuffle=True)
    best, best_loss, best_ep, since = None, float("inf"), 0, 0
    for ep in range(EPOCHS):
        model.train()
        if is_conv:
            for xb, yb in loader:
                opt.zero_grad()
                loss_fn(model(xb.to(dev)), yb.to(dev)).backward(); opt.step()
        else:
            order = trf[torch.randperm(len(trf))]
            for i in range(0, len(order), BATCH):
                b = order[i:i+BATCH]
                opt.zero_grad()
                loss_fn(model(Xt[b].to(dev)), yt2[b].to(dev)).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            tot, n = 0.0, 0
            for i in range(0, len(val), 256):
                b = val[i:i+256]
                tot += float(loss_fn(model(Xt[b].contiguous().to(dev)),
                                     yt2[b].to(dev))) * len(b); n += len(b)
            vl = tot / n
        if vl < best_loss - MIN_DELTA:
            best_loss, best_ep, since = vl, ep, 0
            best = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            since += 1
        if ep + 1 >= MIN_EPOCHS and since >= PATIENCE: break
    if best is not None: model.load_state_dict(best)
    return model


def auc_of(model, Xt, yt, te, dev, chunk=256):
    model.eval(); ps = []
    with torch.no_grad():
        for i in range(0, len(te), chunk):
            ps.append(torch.softmax(model(Xt[te[i:i+chunk]].contiguous().to(dev)),
                                    1)[:, 1].cpu().numpy())
    return float(roc_auc_score(yt[te].numpy(), np.concatenate(ps)))


def attr_extra(model, X, targets, method, mean_img):
    from captum.attr import (DeepLift, Deconvolution, GradientShap,
                             GuidedBackprop, LayerAttribution, LayerGradCam,
                             NoiseTunnel, Saliency)
    X = X.clone().requires_grad_(True)
    if method == "deeplift":
        a = DeepLift(model).attribute(X, baselines=torch.zeros_like(X), target=targets)
    elif method == "deeplift_mean":
        a = DeepLift(model).attribute(X, baselines=mean_img.expand_as(X).clone(),
                                      target=targets)
    elif method == "guided_backprop":
        a = GuidedBackprop(model).attribute(X, target=targets)
    elif method == "deconvolution":
        a = Deconvolution(model).attribute(X, target=targets)
    elif method == "gradient_shap":
        bl = torch.cat([torch.zeros_like(X[:1]), mean_img], dim=0)
        a = GradientShap(model).attribute(X, baselines=bl, target=targets,
                                          n_samples=8, stdevs=0.09)
    elif method == "smoothgrad":
        a = NoiseTunnel(Saliency(model)).attribute(X, target=targets,
                                                   nt_type="smoothgrad",
                                                   nt_samples=8, stdevs=0.1)
    elif method == "grad_cam":
        g = LayerGradCam(model, model.features[12]).attribute(
            X, target=targets, relu_attributions=False)
        a = LayerAttribution.interpolate(g, (X.shape[2], X.shape[3]),
                                         interpolate_mode="bilinear")
    else:
        raise ValueError(method)
    return a.detach().abs().sum(dim=1).cpu().numpy()


def attribute(model, Xt, yt, idx, perm, nf, adev, method, baseline, mean_img):
    home = next(model.parameters()).device
    model.to(adev)
    try:
        if method in CAPTUM_NATIVE:
            bl = None
            if baseline == "mean": bl = mean_img.to(adev)
            imp = attribution.feature_importances(
                model, Xt[idx].contiguous().to(adev), yt[idx].to(adev), method, perm, nf,
                baseline=bl, ig_steps=32, ig_internal_batch=16)
            a = np.asarray(imp, dtype=np.float64)
        else:
            pix = attr_extra(model, Xt[idx].contiguous().to(adev), yt[idx].to(adev),
                             method, mean_img.to(adev))
            a = np.asarray(pixels_to_features(pix.mean(axis=0), perm, nf),
                           dtype=np.float64)
    finally:
        model.to(home)
    return a


def main():
    dev, adev = device_of()
    z = np.load("cache/onek1k_sanity_input.npz", allow_pickle=True)
    X, y, genes, donor = z["X"], z["y"].astype(np.int64), z["genes"], z["donor"]
    r0 = np.random.default_rng(SEED)
    if N < len(y):
        sub = np.concatenate([r0.choice(np.where(y == k)[0], N // 2, replace=False)
                              for k in (0, 1)])
        sub.sort(); X, y, donor = X[sub], y[sub], donor[sub]
    nf = X.shape[1]
    r2 = np.random.default_rng(SEED)
    uds = np.array(sorted(set(donor))); r2.shuffle(uds)
    te_d = set(uds[:int(round(0.25 * len(uds)))].tolist())
    iste = np.array([d in te_d for d in donor])
    te = torch.tensor(np.where(iste)[0]); tr = torch.tensor(np.where(~iste)[0])
    Xt, perm = build_images(X, SEED, nf)
    yt = torch.tensor(y, dtype=torch.int64)
    mean_expr = X.mean(axis=0)
    print(f"device {dev}, attribution on {adev}; {len(y)} cells, {nf} genes; "
          f"donor-disjoint train {len(tr)} test {len(te)}", flush=True)

    out = {"data": "OneK1K, donor-disjoint, memory vs naive CD4",
           "n_cells": int(len(y)), "n_genes": int(nf), "top_k": TOP_K,
           "note": "control is two independently trained models on true labels; "
                   "arms are shuffled labels and fully randomised weights",
           "backbones": {}}

    for kind in KINDS:
        print(f"\n{'='*78}\n{kind}\n{'='*78}", flush=True)
        methods = [("integrated_gradients_zero", "integrated_gradients", "zero", N_SAMPLES),
                   ("integrated_gradients_mean", "integrated_gradients", "mean", N_SAMPLES),
                   ("input_x_gradient", "input_x_gradient", None, N_SAMPLES),
                   ("saliency", "saliency", None, N_SAMPLES),
                   ("occlusion", "occlusion", None, OCCL_SAMPLES)]
        methods += [(m, m, None, N_SAMPLES) for m in EXTRA]
        if kind.startswith("cnn"): methods += [("grad_cam", "grad_cam", None, N_SAMPLES)]

        yp = torch.tensor(np.random.default_rng(SEED).permutation(y), dtype=torch.int64)
        mimg = Xt[tr].mean(dim=0, keepdim=True)
        # one model in memory at a time: train, attribute with every method, free
        A = {}          # A[arm][method] -> vector
        auc = None
        for arm in ["ref", "ctrl", "lab", "rnd"]:
            if arm == "ref":   m, yy = fit(kind, Xt, yt, tr, nf, dev), yt
            elif arm == "ctrl": m, yy = fit(kind, Xt, yt, tr, nf, dev, seed=SEED + 101), yt
            elif arm == "lab":  m, yy = fit(kind, Xt, yp, tr, nf, dev), yp
            else:
                m, yy = fit(kind, Xt, yt, tr, nf, dev), yt
                with torch.no_grad():
                    for n_, p_ in m.named_parameters():
                        if p_.dim() > 1: torch.nn.init.kaiming_uniform_(p_, a=5 ** 0.5)
            if arm == "ref":
                auc = auc_of(m, Xt, yt, te, dev)
                print(f"reference AUC {auc:.4f}", flush=True)
            A[arm] = {}
            for label, meth, bl, ns in methods:
                try:
                    A[arm][label] = attribute(m, Xt, yy, te[:ns], perm, nf, adev,
                                              meth, bl, mimg)
                except Exception as e:
                    A[arm][label] = None
                    if arm == "ref":
                        print(f"  {label}: FAILED {type(e).__name__}: {str(e)[:50]}",
                              flush=True)
            del m
            gc.collect()
            if dev == "mps": torch.mps.empty_cache()
            print(f"  [{arm}] attributions done", flush=True)

        res = {"reference_auc": round(auc, 4), "methods": {}}
        jk = f"top{TOP_K}_jaccard"
        print(f"{'method':27s} {'ctrlJ':>6s} {'lblJ':>6s} {'rndJ':>6s} {'ratio':>6s} "
              f"{'ctrlRho':>8s} {'lblRho':>8s} {'abund':>7s}", flush=True)
        for label, meth, bl, ns in methods:
            A0 = A["ref"].get(label)
            if A0 is None or any(A[a].get(label) is None for a in ["ctrl", "lab", "rnd"]):
                res["methods"][label] = {"error": "attribution failed"}
                print(f"{label:27s}  FAILED", flush=True)
                continue
            c = compare(A0, A["ctrl"][label]); l = compare(A0, A["lab"][label])
            r = compare(A0, A["rnd"][label])
            worst = max(l[jk], r[jk])
            ratio = c[jk] / worst if worst > 0 else float("inf")
            ab = float(spearmanr(np.abs(A0), mean_expr).statistic)
            res["methods"][label] = {
                "control": c, "shuffled_labels": l, "fully_randomised": r,
                "ratio_control_over_worst_arm": round(ratio, 2) if ratio != float("inf") else None,
                "abundance_rho": round(ab, 4), "n_attr_samples": int(ns),
                "top10": [str(genes[i]) for i in np.argsort(-A0)[:10]]}
            print(f"{label:27s} {c[jk]:6.3f} {l[jk]:6.3f} {r[jk]:6.3f} {ratio:6.2f} "
                  f"{c['spearman']:8.4f} {l['spearman']:8.4f} {ab:+7.3f}", flush=True)
        out["backbones"][kind] = res
        del A
        gc.collect()

    with open(f"{OUT}/attribution_methods_dense.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nwrote {OUT}/attribution_methods_dense.json")


if __name__ == "__main__":
    main()
