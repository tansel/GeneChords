"""The Adebayo randomisation test on the dense backbones, mlp and linear.

The thirteen-method failure was measured on a CONVOLUTIONAL model over a
pseudo-image. Convolution mixes each pixel with its spatial neighbours, and the
arrangement is arbitrary, so a gradient at a pixel carries genes that are only
adjacent by accident. The dense backbones have no such mixing: every pixel keeps
its own weight and maps one-to-one to a gene. That predicts the spatial
contamination should go and says nothing about the abundance confound, which is a
property of gradients over sparse non-negative counts rather than of architecture.

Same arms and the same two statistics as attribution_sanity.py, so the numbers sit
beside the CNN ones. Split is on donor. Adds an abundance arm, because passing the
randomisation test would not by itself show the attribution names genes rather than
sizes.

Run: SANITY_DEVICE=mps PYTORCH_ENABLE_MPS_FALLBACK=1 python bench/attribution_sanity_dense.py
Out: results/attribution_de/attribution_sanity_dense.json
"""
from __future__ import annotations
import json, os, sys, warnings
sys.path.insert(0, "/Users/tansel/Dev/deepmapper"); sys.path.insert(0, "bench")
warnings.filterwarnings("ignore")
import numpy as np, torch
from scipy.stats import spearmanr, pearsonr
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score
from pydeepmapper import attribution, backbones
from pydeepmapper.config import BackboneSpec
from attribution_sanity import build_images, device_of, compare, SEED, TOP_K, ATTR_SAMPLES
from attribution_sanity import EPOCHS, MIN_EPOCHS, PATIENCE, MIN_DELTA, VAL_SIZE, BATCH

OUT = "results/attribution_de"; os.makedirs(OUT, exist_ok=True)
N = int(os.environ.get("ATTR_N", 2000))
KINDS = os.environ.get("ATTR_KINDS", "mlp,linear").split(",")


def fit(kind, Xt, yt, tr, nf, dev, seed=SEED, extra=None):
    torch.manual_seed(seed)
    n_val = max(1, int(round(VAL_SIZE * len(tr))))
    val, trf = tr[:n_val], tr[n_val:]
    model = backbones.build(BackboneSpec(kind=kind, extra=extra or {}), 2, nf).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.CrossEntropyLoss()
    # same loader as attribution_sanity.train, so the arms stay comparable; at
    # ATTR_N=2000 the copy is about 215 MB, which is affordable here
    loader = DataLoader(TensorDataset(Xt[trf].contiguous(), yt[trf]),
                        batch_size=BATCH, shuffle=True)
    best, best_loss, best_ep, since = None, float("inf"), 0, 0
    for ep in range(EPOCHS):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss_fn(model(xb.to(dev)), yb.to(dev)).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            tot, n = 0.0, 0
            for i in range(0, len(val), 256):
                b = val[i:i+256]
                tot += float(loss_fn(model(Xt[b].contiguous().to(dev)), yt[b].to(dev))) * len(b); n += len(b)
            vl = tot / n
        if vl < best_loss - MIN_DELTA:
            best_loss, best_ep, since = vl, ep, 0
            best = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            since += 1
        if ep + 1 >= MIN_EPOCHS and since >= PATIENCE:
            break
    if best is not None: model.load_state_dict(best)
    return model


def acc_auc(model, Xt, yt, te, dev, chunk=256):
    model.eval(); ps = []
    with torch.no_grad():
        for i in range(0, len(te), chunk):
            ps.append(torch.softmax(model(Xt[te[i:i+chunk]].contiguous().to(dev)), 1)[:, 1].cpu().numpy())
    p = np.concatenate(ps); yv = yt[te].numpy()
    return float(((p > .5).astype(int) == yv).mean()), float(roc_auc_score(yv, p))


def attribute(model, Xt, yt, idx, perm, nf, adev):
    home = next(model.parameters()).device
    model.to(adev)
    imp = attribution.feature_importances(
        model, Xt[idx].contiguous().to(adev), yt[idx].to(adev),
        "integrated_gradients", perm, nf, ig_steps=32, ig_internal_batch=16)
    model.to(home)
    return np.asarray(imp, dtype=np.float64)


def main():
    dev, adev = device_of()
    z = np.load("cache/onek1k_sanity_input.npz", allow_pickle=True)
    X, y, genes, donor = z["X"], z["y"].astype(np.int64), z["genes"], z["donor"]
    rng0 = np.random.default_rng(SEED)
    if N < len(y):
        sub = np.concatenate([rng0.choice(np.where(y == k)[0], N // 2, replace=False)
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
    attr_idx = te[:ATTR_SAMPLES]
    mean_expr = X.mean(axis=0)
    print(f"device {dev}, attribution on {adev}; {len(y)} cells, {nf} genes, "
          f"{len(uds)} donors; donor-disjoint train {len(tr)} test {len(te)}", flush=True)

    out = {"data": "OneK1K, donor-disjoint, memory vs naive CD4", "n_cells": int(len(y)),
           "n_genes": int(nf), "top_k": TOP_K, "attr_samples": int(len(attr_idx)),
           "backbones": {}}

    for kind in KINDS:
        print(f"\n{'='*66}\n{kind}\n{'='*66}", flush=True)
        res = {}
        ref = fit(kind, Xt, yt, tr, nf, dev)
        a_ref, auc_ref = acc_auc(ref, Xt, yt, te, dev)
        A0 = attribute(ref, Xt, yt, attr_idx, perm, nf, adev)
        res["reference"] = {"accuracy": round(a_ref, 4), "auc": round(auc_ref, 4)}
        print(f"reference: acc {a_ref:.4f}  AUC {auc_ref:.4f}", flush=True)

        # abundance confound: does |attribution| just track how big the gene is?
        rho_ab = float(spearmanr(np.abs(A0), mean_expr).statistic)
        res["abundance"] = {"spearman_absattr_vs_mean_expression": round(rho_ab, 4)}
        print(f"  |attribution| vs mean expression: rho {rho_ab:+.4f}", flush=True)

        # positive control: independently trained models, true labels
        print("positive control: independent seeds, true labels", flush=True)
        ctrl = []
        for s in [1, 2]:
            m = fit(kind, Xt, yt, tr, nf, dev, seed=SEED + 100 + s)
            a, au = acc_auc(m, Xt, yt, te, dev)
            c = compare(A0, attribute(m, Xt, yt, attr_idx, perm, nf, adev))
            c.update({"accuracy": round(a, 4), "auc": round(au, 4)})
            ctrl.append(c)
            print(f"  seed {s}: acc {a:.4f}  rho {c['spearman']:+.4f}  "
                  f"jaccard {c[f'top{TOP_K}_jaccard']:.4f}", flush=True)
            del m
        res["seeds_true_labels"] = ctrl

        # label randomisation
        print("label randomisation", flush=True)
        yp = torch.tensor(np.random.default_rng(SEED).permutation(y), dtype=torch.int64)
        mp = fit(kind, Xt, yp, tr, nf, dev)
        ap, _ = acc_auc(mp, Xt, yp, te, dev)
        cp = compare(A0, attribute(mp, Xt, yp, attr_idx, perm, nf, adev))
        cp["accuracy_on_shuffled_labels"] = round(ap, 4)
        res["permuted_labels"] = cp
        print(f"  fit to shuffled labels {ap:.4f}  rho {cp['spearman']:+.4f}  "
              f"jaccard {cp[f'top{TOP_K}_jaccard']:.4f}", flush=True)
        del mp

        # cascading parameter randomisation, output layer backwards
        print("cascading parameter randomisation (output layer first)", flush=True)
        model = fit(kind, Xt, yt, tr, nf, dev)
        names = [n for n, p in model.named_parameters() if p.dim() > 1]
        casc = []
        for i, nm in enumerate(reversed(names)):
            mod = model; parts = nm.split(".")
            for p in parts[:-1]: mod = getattr(mod, p)
            w = getattr(mod, parts[-1])
            with torch.no_grad():
                torch.nn.init.kaiming_uniform_(w, a=5 ** 0.5)
            a, _ = acc_auc(model, Xt, yt, te, dev)
            c = compare(A0, attribute(model, Xt, yt, attr_idx, perm, nf, adev))
            c.update({"layer": nm, "cumulative_layers_randomised": i + 1,
                      "accuracy": round(a, 4)})
            casc.append(c)
            print(f"  +{nm:26s} acc {a:.4f}  rho {c['spearman']:+.4f}  "
                  f"jaccard {c[f'top{TOP_K}_jaccard']:.4f}", flush=True)
        res["cascading_reinit"] = casc
        del model

        res["reference_top20_genes"] = [str(genes[i]) for i in np.argsort(-A0)[:20]]
        print(f"top 20: {', '.join(res['reference_top20_genes'][:10])} ...", flush=True)
        out["backbones"][kind] = res
        del ref

    with open(f"{OUT}/attribution_sanity_dense.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nwrote {OUT}/attribution_sanity_dense.json")


if __name__ == "__main__":
    main()
