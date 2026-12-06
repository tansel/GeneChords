"""Which backbone does the OneK1K memory-vs-naive task justice?

attribution_sanity hardcodes kind="cnn", the mid-size 4-block net. DeepMapper's
own registry calls resnet18 the legacy parity baseline, and flags the small-stem
variant as the likely reason a PyTorch port underperforms the TensorFlow original:
the ImageNet stem downsamples 4x immediately, which throws away the single-pixel
gene signal that a sparse pseudo-image is almost entirely made of.

Split is on donor throughout, so every number is scored on cells from donors the
model never saw. L2 logistic regression on the same split reaches AUC 0.9628,
which is the bar each backbone is measured against.

Run: SANITY_DEVICE=mps PYTORCH_ENABLE_MPS_FALLBACK=1 python bench/backbone_sweep_onek1k.py
Out: results/attribution_de/backbone_sweep_onek1k.json
"""
from __future__ import annotations
import json, os, sys, time, warnings
sys.path.insert(0, "/Users/tansel/Dev/deepmapper"); sys.path.insert(0, "bench")
warnings.filterwarnings("ignore")
import numpy as np, torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score
from pydeepmapper import backbones
from pydeepmapper.config import BackboneSpec
from attribution_sanity import build_images, device_of, SEED
from attribution_sanity import EPOCHS, MIN_EPOCHS, PATIENCE, MIN_DELTA, VAL_SIZE, BATCH

OUT = "results/attribution_de"; os.makedirs(OUT, exist_ok=True)
N = int(os.environ.get("SWEEP_N", 2000))
KINDS = os.environ.get("SWEEP_KINDS",
                       "linear,mlp,cnn_small,cnn,resnet18,resnet18_s").split(",")


def train_kind(kind, Xt, yt, tr, nf, dev, seed=SEED):
    torch.manual_seed(seed)
    n_val = max(1, int(round(VAL_SIZE * len(tr))))
    val, trf = tr[:n_val], tr[n_val:]
    model = backbones.build(BackboneSpec(kind=kind), 2, nf).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.CrossEntropyLoss()
    loader = DataLoader(TensorDataset(Xt[trf], yt[trf]), batch_size=BATCH, shuffle=True)
    best, best_loss, best_ep, since = None, float("inf"), 0, 0
    for ep in range(EPOCHS):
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
    return model, best_ep + 1, best_loss


def score(model, Xt, yt, te, dev, chunk=256):
    model.eval(); ps = []
    with torch.no_grad():
        for i in range(0, len(te), chunk):
            ps.append(torch.softmax(model(Xt[te[i:i+chunk]].to(dev)), 1)[:, 1].cpu().numpy())
    p = np.concatenate(ps); yv = yt[te].numpy()
    return float(roc_auc_score(yv, p)), float(((p > .5).astype(int) == yv).mean())


def main():
    dev, _ = device_of()
    z = np.load("cache/onek1k_sanity_input.npz", allow_pickle=True)
    X, y, donor = z["X"], z["y"].astype(np.int64), z["donor"]
    rng = np.random.default_rng(SEED)
    if N < len(y):
        sub = np.concatenate([rng.choice(np.where(y == k)[0], N // 2, replace=False)
                              for k in (0, 1)])
        sub.sort(); X, y, donor = X[sub], y[sub], donor[sub]
    nf = X.shape[1]

    r2 = np.random.default_rng(SEED)
    uds = np.array(sorted(set(donor))); r2.shuffle(uds)
    te_d = set(uds[:int(round(0.25 * len(uds)))].tolist())
    iste = np.array([d in te_d for d in donor])
    te = torch.tensor(np.where(iste)[0]); tr = torch.tensor(np.where(~iste)[0])
    print(f"device {dev}; {len(y)} cells, {nf} genes, {len(uds)} donors", flush=True)
    print(f"donor-disjoint: train {len(tr)}, test {len(te)}, "
          f"donors on both sides {len(set(donor[tr.numpy()]) & set(donor[te.numpy()]))}",
          flush=True)

    Xt, _ = build_images(X, SEED, nf)
    yt = torch.tensor(y, dtype=torch.int64)
    out = {"n_cells": int(len(y)), "n_genes": int(nf), "n_donors": int(len(uds)),
           "split": "donor-disjoint", "reference_logreg_auc": 0.9628, "backbones": {}}

    print(f"\n{'backbone':14s} {'AUC':>8s} {'acc':>8s} {'epoch':>6s} {'val':>8s} {'sec':>7s}")
    for kind in KINDS:
        t0 = time.time()
        try:
            m, ep, vl = train_kind(kind, Xt, yt, tr, nf, dev)
            auc, acc = score(m, Xt, yt, te, dev)
            dt = time.time() - t0
            out["backbones"][kind] = {"auc": round(auc, 4), "acc": round(acc, 4),
                                      "best_epoch": ep, "val_loss": round(vl, 4),
                                      "seconds": round(dt, 1)}
            print(f"{kind:14s} {auc:8.4f} {acc:8.4f} {ep:6d} {vl:8.4f} {dt:7.1f}", flush=True)
            del m
        except Exception as e:
            out["backbones"][kind] = {"error": f"{type(e).__name__}: {e}"}
            print(f"{kind:14s}  FAILED  {type(e).__name__}: {e}", flush=True)

    with open(f"{OUT}/backbone_sweep_onek1k_n{N}.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nwrote {OUT}/backbone_sweep_onek1k_n{N}.json")


if __name__ == "__main__":
    main()
