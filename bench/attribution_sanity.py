"""Adebayo-style sanity checks for gene-expression attribution.

Adebayo et al. (2018) showed that several widely used saliency methods are
invariant to randomising a model's weights or its training labels, which means
they can produce confident-looking explanations from a model that learned
nothing. Those tests have been run on vision models and, via Majdandzic et al.
(2023), on sequence models. They have not been published for attribution over
gene expression, which is what names the genes in a gene chord.

Three arms, and the third is the one that makes the other two mean anything.

  reinit      Cascading parameter randomisation. Starting from the output layer
              and working back, each parameter tensor is reinitialised and the
              attribution recomputed. A valid method should decorrelate from the
              trained attribution as soon as the top layers go.

  permlabel   Label randomisation. Labels are shuffled, a fresh model is trained
              to fit them, and attribution recomputed. A valid method should
              produce something unrelated to the trained attribution.

  seeds       Positive control. Two independently trained models on the true
              labels. Without this arm a low correlation in the other two proves
              nothing, because it could simply mean the attribution is noisy.
              This arm sets the ceiling the other two are read against.

Reported per arm: Spearman correlation over all genes and Jaccard overlap of the
top-K gene sets, both against the reference trained model.

Run: PYTORCH_ENABLE_MPS_FALLBACK=1 conda run --no-capture-output -n deepmapper \
     python bench/attribution_sanity.py
Out: results/attribution_de/attribution_sanity.json
"""

from __future__ import annotations

import json
import os
import sys
import warnings

sys.path.insert(0, "/Users/tansel/Dev/deepmapper")
warnings.filterwarnings("ignore")

import numpy as np
import torch
from scipy.stats import spearmanr
from torch.utils.data import DataLoader, TensorDataset

from pydeepmapper import attribution, backbones
from pydeepmapper.config import BackboneSpec, DeepMapperConfig
from pydeepmapper.io import load_10x_populations
from pydeepmapper.transform import permutation, to_images

OUT = "results/attribution_de"
os.makedirs(OUT, exist_ok=True)

SPECS = [("data/cd4/cd4_t_helper", "Other"), ("data/cd4/regulatory_t", "Other"),
         ("data/cd4/naive_t", "Other"), ("data/cd4/memory_t", "Memory")]
DATA_ROOT = "/Users/tansel/Dev/deepmapper"
N_PER_CLASS = 500
TOP_K = 100
EPOCHS = 250          # ceiling; early stopping ends sooner, as in the runner
MIN_EPOCHS = 40
PATIENCE = 20
MIN_DELTA = 1e-3
VAL_SIZE = 0.15
BATCH = 64
ATTR_SAMPLES = 128
SEED = 0


def device_of():
    forced = os.environ.get("SANITY_DEVICE")
    if forced:
        return forced, "cpu" if forced == "mps" else forced
    if torch.cuda.is_available():
        return "cuda", "cuda"
    if torch.backends.mps.is_available():
        return "mps", "cpu"          # captum gradients are unreliable on MPS
    return "cpu", "cpu"


def build_images(X, seed, n_features):
    perm = permutation(seed, n_features)
    imgs = to_images(X, buffer=0, perm=perm)
    imgs = np.transpose(imgs, (0, 3, 1, 2))
    return torch.tensor(imgs, dtype=torch.float32), perm


def train(Xt, yt, tr, num_classes, n_features, seed, dev, epochs=EPOCHS):
    """Matches the runner: early stopping on a validation slice, best weights kept.
    Training to a fixed 40 epochs leaves the model barely above the majority-class
    baseline, which would make every sanity-check arm uninterpretable."""
    torch.manual_seed(seed)
    n_val = max(1, int(round(VAL_SIZE * len(tr))))
    val, trf = tr[:n_val], tr[n_val:]
    model = backbones.build(BackboneSpec(kind="cnn"), num_classes, n_features).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.CrossEntropyLoss()
    loader = DataLoader(TensorDataset(Xt[trf], yt[trf]), batch_size=BATCH, shuffle=True)
    best, best_loss, best_ep, since = None, float("inf"), 0, 0
    for ep in range(epochs):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss_fn(model(xb.to(dev)), yb.to(dev)).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(loss_fn(model(Xt[val].to(dev)), yt[val].to(dev)))
        if vl < best_loss - MIN_DELTA:
            best_loss, best_ep, since = vl, ep, 0
            best = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            since += 1
        if ep + 1 >= MIN_EPOCHS and since >= PATIENCE:
            break
    if best is not None:
        model.load_state_dict(best)
    print(f"    trained to epoch {best_ep + 1} (val loss {best_loss:.4f})", flush=True)
    return model


def accuracy(model, Xt, yt, idx, dev):
    model.eval()
    with torch.no_grad():
        pred = model(Xt[idx].to(dev)).argmax(1).cpu()
    return float((pred == yt[idx]).float().mean())


def attribute(model, Xt, yt, idx, perm, n_features, adev):
    """Captum gradients are unreliable on MPS, so attribution runs on CPU. The
    model is put back where it was afterwards: leaving it on CPU makes the next
    forward pass fail against MPS inputs."""
    home = next(model.parameters()).device
    model.to(adev)
    imp = attribution.feature_importances(
        model, Xt[idx].to(adev), yt[idx].to(adev),
        "integrated_gradients", perm, n_features, ig_steps=32, ig_internal_batch=16)
    model.to(home)
    return np.asarray(imp, dtype=np.float64)


def compare(a, b, k=TOP_K):
    rho = float(spearmanr(a, b).statistic)
    ta, tb = set(np.argsort(-a)[:k]), set(np.argsort(-b)[:k])
    return {"spearman": round(rho, 4),
            "top%d_jaccard" % k: round(len(ta & tb) / len(ta | tb), 4)}


def main():
    dev, adev = device_of()
    print(f"device {dev}, attribution on {adev}")

    cache = "cache/cd4_sanity_input.npz"
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        X, y, genes = z["X"], z["y"].astype(np.int64), z["genes"]
        label_names = list(z["labels"])
        print(f"loaded cached input {X.shape}")
    else:
        specs = [(os.path.join(DATA_ROOT, p), lab) for p, lab in SPECS]
        ds = load_10x_populations(specs, normalize=True,
                                  n_per_class=N_PER_CLASS, seed=SEED)
        X = np.asarray(ds.X, np.float32)
        y = np.asarray(ds.y).astype(np.int64)
        genes = np.array([str(g) for g in ds.var_names])
        label_names = ds.label_names
    n_features = X.shape[1]
    num_classes = int(y.max()) + 1
    print(f"{X.shape[0]} cells, {n_features} genes, classes {label_names}", flush=True)

    print("imagifying...", flush=True)
    Xt, perm = build_images(X, SEED, n_features)
    print(f"  images {tuple(Xt.shape)}", flush=True)
    yt = torch.tensor(y, dtype=torch.int64)
    g = torch.Generator().manual_seed(SEED)
    order = torch.randperm(len(y), generator=g)
    n_test = max(1, int(0.25 * len(y)))
    te, tr = order[:n_test], order[n_test:]
    attr_idx = te[:ATTR_SAMPLES]

    print("\ntraining the reference model...")
    ref = train(Xt, yt, tr, num_classes, n_features, SEED, dev)
    acc_ref = accuracy(ref, Xt, yt, te, dev)
    base = float(max(np.bincount(y)) / len(y))
    print(f"  majority-class baseline {base:.3f}", flush=True)
    out_baseline = base
    A0 = attribute(ref, Xt, yt, attr_idx, perm, n_features, adev)
    print(f"  reference accuracy {acc_ref:.3f}")

    out = {"n_cells": int(X.shape[0]), "n_genes": int(n_features),
           "top_k": TOP_K, "reference_accuracy": round(acc_ref, 4),
           "majority_baseline": round(out_baseline, 4), "arms": {}}
    if acc_ref < out_baseline + 0.10:
        print("  WARNING: reference model is close to the majority baseline; "
              "the sanity check arms will not be interpretable", flush=True)

    # ---- positive control: an independently trained model on the true labels
    print("\npositive control: independent seeds, true labels")
    ctrl = []
    for s in [1, 2]:
        m = train(Xt, yt, tr, num_classes, n_features, SEED + 100 + s, dev)
        a = accuracy(m, Xt, yt, te, dev)
        c = compare(A0, attribute(m, Xt, yt, attr_idx, perm, n_features, adev))
        c["accuracy"] = round(a, 4)
        ctrl.append(c)
        print(f"  seed {s}: acc {a:.3f}  rho {c['spearman']:+.3f}  "
              f"jaccard {c[f'top{TOP_K}_jaccard']:.3f}")
    out["arms"]["seeds_true_labels"] = ctrl

    # ---- label randomisation
    print("\nlabel randomisation: shuffled labels, retrained")
    rng = np.random.default_rng(SEED)
    yp = torch.tensor(rng.permutation(y), dtype=torch.int64)
    mp = train(Xt, yp, tr, num_classes, n_features, SEED, dev)
    acc_p = accuracy(mp, Xt, yp, te, dev)
    cp = compare(A0, attribute(mp, Xt, yp, attr_idx, perm, n_features, adev))
    cp["accuracy_on_shuffled_labels"] = round(acc_p, 4)
    out["arms"]["permuted_labels"] = cp
    print(f"  fit to shuffled labels {acc_p:.3f}  rho {cp['spearman']:+.3f}  "
          f"jaccard {cp[f'top{TOP_K}_jaccard']:.3f}")

    # ---- cascading parameter randomisation, output layer backwards
    print("\ncascading parameter randomisation (output layer first)")
    names = [n for n, p in ref.named_parameters() if p.dim() > 1]
    casc = []
    model = train(Xt, yt, tr, num_classes, n_features, SEED, dev)   # fresh copy
    for i, nm in enumerate(reversed(names)):
        mod = model
        parts = nm.split(".")
        for p in parts[:-1]:
            mod = getattr(mod, p)
        w = getattr(mod, parts[-1])
        with torch.no_grad():
            torch.nn.init.kaiming_uniform_(w, a=5 ** 0.5)
        a = accuracy(model, Xt, yt, te, dev)
        c = compare(A0, attribute(model, Xt, yt, attr_idx, perm, n_features, adev))
        c.update({"layer": nm, "cumulative_layers_randomised": i + 1,
                  "accuracy": round(a, 4)})
        casc.append(c)
        print(f"  +{nm:28s} acc {a:.3f}  rho {c['spearman']:+.3f}  "
              f"jaccard {c[f'top{TOP_K}_jaccard']:.3f}")
    out["arms"]["cascading_reinit"] = casc

    top_ref = [str(genes[i]) for i in np.argsort(-A0)[:20]]
    out["reference_top20_genes"] = top_ref
    print(f"\nreference top 20: {', '.join(top_ref[:10])} ...")

    with open(f"{OUT}/attribution_sanity.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nwrote {OUT}/attribution_sanity.json")


if __name__ == "__main__":
    main()
