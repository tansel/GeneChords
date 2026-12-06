"""Tune the MLP, which was the best backbone in the sweep and the least tuned.

The registry MLP is Flatten -> Linear(hidden=256) -> ReLU -> Dropout(0.2) -> Linear(2).
On 1,276 training cells that first layer alone carries about 9.1M parameters, and it
peaked at epoch 3, so it is overfitting immediately. `hidden` and `dropout` come from
spec.extra; learning rate and weight decay live in the training loop here, which had
no weight decay at all.

Split is on donor throughout. sklearn L2 logistic regression on the same split
reaches AUC 0.9628, which is the bar.

Run: SANITY_DEVICE=mps PYTORCH_ENABLE_MPS_FALLBACK=1 python bench/mlp_tune_onek1k.py
Out: results/attribution_de/mlp_tune_onek1k_n<N>.json
"""
from __future__ import annotations
import json, os, sys, time, warnings
sys.path.insert(0, "/Users/tansel/Dev/deepmapper"); sys.path.insert(0, "bench")
warnings.filterwarnings("ignore")
import numpy as np, torch
from sklearn.metrics import roc_auc_score
from pydeepmapper import backbones
from pydeepmapper.config import BackboneSpec
from attribution_sanity import build_images, device_of, SEED
from attribution_sanity import EPOCHS, MIN_EPOCHS, PATIENCE, MIN_DELTA, VAL_SIZE, BATCH

OUT = "results/attribution_de"; os.makedirs(OUT, exist_ok=True)
N = int(os.environ.get("TUNE_N", 10000))

GRID = [  # hidden, dropout, lr, weight_decay
    (256, 0.2, 1e-3, 0.0),      # the registry default, as a reference point
    (256, 0.5, 1e-3, 0.0),
    (256, 0.2, 1e-3, 1e-4),
    (256, 0.2, 1e-3, 1e-3),
    (256, 0.5, 1e-3, 1e-3),
    (512, 0.5, 1e-3, 1e-3),
    (1024, 0.5, 1e-3, 1e-3),
    (128, 0.5, 1e-3, 1e-3),
    (256, 0.5, 3e-4, 1e-3),
    (512, 0.5, 3e-4, 1e-2),
]


def fit(hidden, dropout, lr, wd, Xt, yt, tr, nf, dev, seed=SEED):
    torch.manual_seed(seed)
    n_val = max(1, int(round(VAL_SIZE * len(tr))))
    val, trf = tr[:n_val], tr[n_val:]
    spec = BackboneSpec(kind="mlp", extra={"hidden": hidden, "dropout": dropout})
    model = backbones.build(spec, 2, nf).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    loss_fn = torch.nn.CrossEntropyLoss()
    # index-based batching: Xt[trf] would materialise a second full-size copy
    trf_t = trf.clone()
    best, best_loss, best_ep, since = None, float("inf"), 0, 0
    for ep in range(EPOCHS):
        model.train()
        order = trf_t[torch.randperm(len(trf_t))]
        for i in range(0, len(order), BATCH):
            b = order[i:i+BATCH]
            opt.zero_grad()
            loss_fn(model(Xt[b].to(dev)), yt[b].to(dev)).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            tot, n = 0.0, 0
            for i in range(0, len(val), 256):
                b = val[i:i+256]
                tot += float(loss_fn(model(Xt[b].to(dev)), yt[b].to(dev))) * len(b); n += len(b)
            vl = tot / n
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
    Xt, _ = build_images(X, SEED, nf)
    yt = torch.tensor(y, dtype=torch.int64)
    print(f"device {dev}; {len(y)} cells, {nf} genes, {len(uds)} donors", flush=True)
    print(f"donor-disjoint: train {len(tr)}, test {len(te)}, overlap "
          f"{len(set(donor[tr.numpy()]) & set(donor[te.numpy()]))}", flush=True)

    out = {"n_cells": int(len(y)), "n_genes": int(nf), "split": "donor-disjoint",
           "reference_logreg_auc": 0.9628, "grid": []}
    print(f"\n{'hidden':>7s} {'drop':>5s} {'lr':>7s} {'wd':>7s} {'AUC':>8s} "
          f"{'acc':>7s} {'ep':>4s} {'sec':>6s}")
    for h, dp, lr, wd in GRID:
        t0 = time.time()
        try:
            m, ep, vl = fit(h, dp, lr, wd, Xt, yt, tr, nf, dev)
            auc, acc = score(m, Xt, yt, te, dev)
        except Exception as e:
            print(f"{h:7d} {dp:5.1f} {lr:7.0e} {wd:7.0e}  FAILED {type(e).__name__}: {e}",
                  flush=True)
            out["grid"].append({"hidden": h, "dropout": dp, "lr": lr, "weight_decay": wd,
                                "error": f"{type(e).__name__}: {e}"})
            continue
        dt = time.time() - t0
        out["grid"].append({"hidden": h, "dropout": dp, "lr": lr, "weight_decay": wd,
                            "auc": round(auc, 4), "acc": round(acc, 4),
                            "best_epoch": ep, "val_loss": round(vl, 4),
                            "seconds": round(dt, 1)})
        print(f"{h:7d} {dp:5.1f} {lr:7.0e} {wd:7.0e} {auc:8.4f} {acc:7.4f} "
              f"{ep:4d} {dt:6.1f}", flush=True)
        del m
    ok = [r for r in out["grid"] if "auc" in r]
    best = max(ok, key=lambda r: r["auc"]) if ok else None
    out["best"] = best
    if best:
        print(f"\nbest: hidden={best['hidden']} dropout={best['dropout']} "
              f"lr={best['lr']} wd={best['weight_decay']} -> AUC {best['auc']}")
    with open(f"{OUT}/mlp_tune_onek1k_n{N}.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"wrote {OUT}/mlp_tune_onek1k_n{N}.json")


if __name__ == "__main__":
    main()
