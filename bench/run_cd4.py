"""Verify the paper's CD4 case on real FACS-sorted Zheng-2017 10x data (full genes, no DR).

Tests the headline claims of docs/paper-cases.md C1:
  * 4-way CD4 subtype classification (Helper/Memory/Naive/Treg),
  * Memory-vs-rest is the cleanly separable axis,
  * the separation is driven by RIBOSOMAL genes, and those genes are exactly what HVG
    selection would discard (the "dimension reduction loses weak signal" thesis).

    python bench/run_cd4.py --per-class 1000 --passes 3 --epochs 25 --backbone cnn
"""
from __future__ import annotations

import argparse
import re
import sys
import time

RIBO = re.compile(r"^(RP[SL]|MRP[SL])", re.I)   # cytoplasmic + mito ribosomal protein genes


def ribo_fraction(genes):
    return sum(1 for g in genes if RIBO.match(g)) / len(genes) if genes else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=1000)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--backbone", default="cnn")
    ap.add_argument("--top-genes", type=int, default=40)
    a = ap.parse_args()

    sys.path.insert(0, "."); sys.path.insert(0, "bench")
    import numpy as np
    from pydeepmapper.io import load_10x_populations
    from pydeepmapper.config import DeepMapperConfig, BackboneSpec
    from pydeepmapper.runner import run
    from scanpy_baseline import run_scanpy, marker_overlap

    specs = [("data/cd4/cd4_t_helper", "Helper"), ("data/cd4/regulatory_t", "Treg"),
             ("data/cd4/naive_t", "Naive"), ("data/cd4/memory_t", "Memory")]
    ds = load_10x_populations(specs, normalize=True, n_per_class=a.per_class, seed=0)
    print(f"CD4: {ds.n_cells} cells x {ds.n_genes} genes (FULL, no filtering); {ds.label_names}")

    def dm(y, label):
        t = time.time()
        cfg = DeepMapperConfig(n_passes=a.passes, epochs=a.epochs, top_k=a.top_genes, seed=0,
                               backbone=BackboneSpec(kind=a.backbone))
        f = run(ds.X, y, cfg, feature_names=ds.var_names)
        acc = sum(f.accuracies) / len(f.accuracies) if f.accuracies else 0.0
        top = [n for n, _s, _m in f.ranking(a.top_genes)]
        print(f"\n[DeepMapper {label}] acc={acc:.3f} ({f.n_accepted} passes, {time.time()-t:.0f}s)")
        print(f"   top-{len(top)} attribution genes: {top[:20]}")
        print(f"   ribosomal fraction of top genes: {ribo_fraction(top):.0%}")
        return f, top, acc

    # 1) 4-way
    f4, top4, acc4 = dm(ds.y, "4-way")
    # 2) Memory vs rest (the paper's clean axis)
    mem = (ds.y == ds.label_names.index("Memory")).astype("int64")
    fM, topM, accM = dm(mem, "Memory-vs-rest")

    # 3) scanpy standard pipeline + HVG-survival of the attribution genes
    print("\n[scanpy] standard DR pipeline ...")
    sp = run_scanpy(ds, n_top_genes=2000, n_pcs=50, n_markers=a.top_genes)
    print(f"   leiden ARI={sp['clustering']['ari']:.3f} NMI={sp['clustering']['nmi']:.3f} "
          f"| PCA+logreg acc={sp['supervised']['pca_logreg_accuracy']:.3f} | HVG kept={sp['n_hvg_kept']}")
    hvg = set(sp["hvg_gene_names"])
    ribo_in_hvg = ribo_fraction(list(hvg))
    print(f"   ribosomal fraction of the 2000 HVG genes: {ribo_in_hvg:.1%}")
    for tag, top in [("4-way", top4), ("Memory", topM)]:
        ov = marker_overlap(top, sp["markers"], sp["hvg_gene_names"])
        dropped_ribo = [g for g in ov["dropped_by_hvg"] if RIBO.match(g)]
        print(f"   [{tag}] DeepMapper top genes dropped by HVG: {ov['dropped_by_hvg_frac']:.0%}"
              f"  (of which ribosomal: {len(dropped_ribo)})")

    print("\n=== VERDICT (vs paper C1) ===")
    print(f"   4-way acc: DeepMapper {acc4:.3f} vs scanpy PCA+logreg {sp['supervised']['pca_logreg_accuracy']:.3f}"
          f"  (paper ~0.93)")
    print(f"   Memory-vs-rest acc: DeepMapper {accM:.3f}  (paper ~0.999)")
    print(f"   ribosomal signal in Memory attribution: {ribo_fraction(topM):.0%} of top genes")


if __name__ == "__main__":
    main()
