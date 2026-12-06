"""Head-to-head: standard ResNet-18 stem (7x7 s2 + maxpool, 4x early downsample) vs the
small-stem variant (3x3 s1, no maxpool) on CD4 4-way convergence. Tests whether preserving
the single-pixel gene signal in sparse pseudo-images closes the TF-vs-PyTorch reproduction gap.

Reads the two committed curve.json files and overlays accuracy-vs-epoch, with the scanpy
PCA+logreg baseline and the original-paper target as reference lines.

    python bench/compare_stem.py
"""
from __future__ import annotations
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = "results/convergence"
SERIES = [
    ("cd4_4way_resnet18",   "ResNet-18 (ImageNet stem, 4x downsample)", "#c44e52", "-o"),
    ("cd4_4way_resnet18_s", "ResNet-18 small-stem (no downsample)",      "#4c72b0", "-s"),
]
SCANPY_PCA_LOGREG = 0.652   # results/cd4_4way/metrics.json
PAPER_TARGET = 0.93         # original TF/Keras DeepMapper result

fig, ax = plt.subplots(figsize=(6.5, 4.2))
for name, label, color, mark in SERIES:
    p = os.path.join(ROOT, name, "curve.json")
    c = json.load(open(p))
    ep = [d["epoch"] for d in c["curve"]]
    acc = [d["acc"] for d in c["curve"]]
    best = max(acc)
    ax.plot(ep, acc, mark, color=color,
            label=f"{label}  (n={c['per_class']}/cls, best {best:.3f})")

ax.axhline(SCANPY_PCA_LOGREG, ls="--", color="#7f7f7f", lw=1,
           label=f"scanpy PCA+logreg ({SCANPY_PCA_LOGREG:.3f})")
ax.axhline(PAPER_TARGET, ls=":", color="#55a868", lw=1.2,
           label=f"original paper target ({PAPER_TARGET:.2f})")

ax.set_xlabel("epoch"); ax.set_ylabel("held-out accuracy")
ax.set_ylim(0.5, 0.97)
ax.set_title("CD4 4-way: ResNet stem ablation (single-split convergence)")
ax.legend(frameon=False, fontsize=8, loc="lower right")
ax.grid(alpha=0.3)

out = os.path.join(ROOT, "cd4_4way_stem_compare")
fig.savefig(out + ".png", dpi=300, bbox_inches="tight")
fig.savefig(out + ".pdf", bbox_inches="tight")
print("wrote", out + ".{png,pdf}")
