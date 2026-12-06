"""Convergence check, train ONE model and evaluate held-out accuracy every K epochs.

Gives a real accuracy-vs-epoch curve (single fixed arrangement, single split) so we can
see whether a backbone keeps climbing and where it plateaus, far cheaper than retraining
per epoch-count. Saves results/convergence/<name>_<backbone>/curve.{json,png,pdf}.

    python bench/convergence.py --dataset cd4_4way --backbone resnet18 --max-epochs 300 --eval-every 25
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, "."); sys.path.insert(0, "bench")

DATASETS = {
    "cd4_4way": [("data/cd4/cd4_t_helper", "Helper"), ("data/cd4/regulatory_t", "Treg"),
                 ("data/cd4/naive_t", "Naive"), ("data/cd4/memory_t", "Memory")],
    "cd8_2way": [("data/pbmc/cytotoxic_t", "Cytotoxic"), ("data/pbmc/naive_cytotoxic", "NaiveCytotoxic")],
    "broad": [("data/cd4/cd4_t_helper", "CD4_Helper"), ("data/pbmc/cytotoxic_t", "CD8_Cytotoxic"),
              ("data/pbmc/b_cells", "B"), ("data/pbmc/cd14_monocytes", "Monocyte"),
              ("data/pbmc/cd56_nk", "NK")],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cd4_4way", choices=list(DATASETS) + ["cd4_memory"])
    ap.add_argument("--backbone", default="resnet18")
    ap.add_argument("--per-class", type=int, default=600)
    ap.add_argument("--max-epochs", type=int, default=300)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--scheduler", default="none", choices=["none", "cosine"])
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--batch-size", type=int, default=64,
                    help="train+eval mini-batch; lower for small-stem backbones that keep full resolution")
    a = ap.parse_args()

    import numpy as np
    import torch
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import train_test_split
    from torch.utils.data import DataLoader, TensorDataset
    from pydeepmapper.io import load_10x_populations, Dataset
    from pydeepmapper import backbones
    from pydeepmapper.config import BackboneSpec
    from pydeepmapper.transform import permutation, to_images

    key = "cd4_4way" if a.dataset == "cd4_memory" else a.dataset
    ds = load_10x_populations(DATASETS[key], normalize=True, n_per_class=a.per_class, seed=0)
    if a.dataset == "cd4_memory":
        mi = ds.label_names.index("Memory")
        ds = Dataset(X=ds.X, y=(ds.y == mi).astype(np.int64), var_names=ds.var_names,
                     label_names=["Other", "Memory"], obs_label_key="memory")
    X, y = np.asarray(ds.X, dtype=np.float32), np.asarray(ds.y, np.int64)
    n, F = X.shape
    num_classes = int(y.max()) + 1
    device = ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
              else "cuda" if torch.cuda.is_available() else "cpu")
    print(f"{a.dataset} ({a.backbone}): {n} cells x {F} genes, {num_classes} classes, dev={device}")

    perm = permutation(0, F)
    imgs = np.transpose(to_images(X, perm=perm), (0, 3, 1, 2))
    Xt = torch.tensor(imgs, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.int64)
    tr, te = train_test_split(np.arange(n), test_size=0.25, stratify=y, random_state=0)
    loader = DataLoader(TensorDataset(Xt[tr], yt[tr]), batch_size=a.batch_size, shuffle=True)

    model = backbones.build(BackboneSpec(kind=a.backbone), num_classes, F).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.max_epochs)
             if a.scheduler == "cosine" else None)
    loss_fn = torch.nn.CrossEntropyLoss()

    curve = []
    t0 = time.time()
    for epoch in range(1, a.max_epochs + 1):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(); loss_fn(model(xb), yb).backward(); opt.step()
        if sched is not None:
            sched.step()
        if epoch % a.eval_every == 0 or epoch == a.max_epochs:
            model.eval()
            with torch.no_grad():
                preds = []
                for i in range(0, len(te), a.batch_size):
                    xb = Xt[te[i:i + a.batch_size]].to(device)
                    preds.append(model(xb).argmax(1).cpu().numpy())
                pred = np.concatenate(preds)
            acc = float(accuracy_score(y[te], pred))
            f1 = float(f1_score(y[te], pred, average="macro", zero_division=0))
            curve.append({"epoch": epoch, "acc": acc, "macro_f1": f1,
                          "sec": round(time.time() - t0, 1)})
            print(f"  epoch {epoch:4d}: acc={acc:.3f} macroF1={f1:.3f} ({time.time()-t0:.0f}s)", flush=True)

    out = os.path.join("results", "convergence", f"{a.dataset}_{a.backbone}")
    os.makedirs(out, exist_ok=True)
    json.dump({"dataset": a.dataset, "backbone": a.backbone, "per_class": a.per_class,
               "lr": a.lr, "curve": curve}, open(os.path.join(out, "curve.json"), "w"), indent=2)
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ep = [c["epoch"] for c in curve]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(ep, [c["acc"] for c in curve], "-o", label="accuracy")
        ax.plot(ep, [c["macro_f1"] for c in curve], "-s", label="macro-F1")
        ax.set_xlabel("epoch"); ax.set_ylabel("held-out score"); ax.set_ylim(0, 1.02)
        ax.set_title(f"{a.dataset}, {a.backbone} convergence"); ax.legend(frameon=False)
        ax.grid(alpha=0.3)
        fig.savefig(os.path.join(out, "curve.png"), dpi=300, bbox_inches="tight")
        fig.savefig(os.path.join(out, "curve.pdf"), bbox_inches="tight")
    except Exception as e:
        print("plot skipped:", e)
    best = max(curve, key=lambda c: c["acc"])
    print(f"BEST: epoch {best['epoch']} acc={best['acc']:.3f} macroF1={best['macro_f1']:.3f} -> {out}")


if __name__ == "__main__":
    main()
