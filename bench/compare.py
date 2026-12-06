"""Head-to-head: DeepMapper (no DR) vs scanpy (standard DR pipeline) on one dataset.

    python bench/compare.py data/cd4_subtypes.h5ad --label cell_type --passes 10

Loads an AnnData, runs both methods on the *same* matrix + labels, and prints the three
comparison axes from docs/paper-cases.md (classification, clustering, marker recovery, including how many DeepMapper genes HVG would have discarded). Seurat parity is a separate
R script; its FindAllMarkers CSV can be folded into the marker-overlap the same way.
"""
from __future__ import annotations

import argparse
import sys
import time


def compare(h5ad: str, label: str, passes: int, epochs: int, backbone: str,
            normalize: bool, top_genes: int):
    sys.path.insert(0, ".")
    from pydeepmapper.io import load_h5ad
    from pydeepmapper.config import DeepMapperConfig, BackboneSpec
    from pydeepmapper.runner import run
    from scanpy_baseline import run_scanpy, marker_overlap

    ds = load_h5ad(h5ad, label_key=label, normalize=normalize)
    print(f"loaded {ds.n_cells} cells × {ds.n_genes} genes; "
          f"{len(ds.label_names)} classes: {ds.label_names}")

    # --- DeepMapper (no DR, no HVG) ---
    t0 = time.time()
    cfg = DeepMapperConfig(n_passes=passes, epochs=epochs, top_k=top_genes,
                           backbone=BackboneSpec(kind=backbone))
    f = run(ds.X, ds.y, cfg, feature_names=ds.var_names)
    dm_secs = round(time.time() - t0, 2)
    dm_acc = sum(f.accuracies) / len(f.accuracies) if f.accuracies else 0.0
    dm_top = [name for name, _sf, _mi in f.ranking(top_genes)]

    # --- scanpy (standard DR) ---
    sp = run_scanpy(ds, seed=0, n_markers=top_genes)

    # --- marker recovery / weak-signal ---
    ov = marker_overlap(dm_top, sp["markers"], sp["hvg_gene_names"])

    print("\n================ HEAD-TO-HEAD ================")
    print(f"{'axis':<26}{'DeepMapper':>16}{'scanpy':>16}")
    print("-" * 58)
    print(f"{'classification acc':<26}{dm_acc:>16.3f}"
          f"{sp['supervised']['pca_logreg_accuracy']:>16.3f}")
    print(f"{'clustering ARI':<26}{'(latent: TODO)':>16}{sp['clustering']['ari']:>16.3f}")
    print(f"{'clustering NMI':<26}{'(latent: TODO)':>16}{sp['clustering']['nmi']:>16.3f}")
    print(f"{'genes used':<26}{ds.n_genes:>16}{sp['n_hvg_kept']:>16}")
    print(f"{'wall-clock (s)':<26}{dm_secs:>16}{sp['seconds']:>16}")
    print("\n--- weak-signal / marker recovery ---")
    print(f"DeepMapper top-{len(dm_top)} genes in scanpy DE markers: {ov['in_scanpy_markers']}")
    print(f"DeepMapper genes HVG would DROP: {ov['dropped_by_hvg_frac']:.0%} "
          f"({len(ov['dropped_by_hvg'])} genes)")
    if ov["dropped_by_hvg"][:15]:
        print("  e.g. dropped:", ", ".join(ov["dropped_by_hvg"][:15]))
    print("\nDeepMapper passes accepted:", f.n_accepted, "/", f.n_passes_run)
    return {"deepmapper": {"acc": dm_acc, "top": dm_top, "secs": dm_secs,
                           "accepted": f.n_accepted},
            "scanpy": sp, "overlap": ov}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("h5ad")
    ap.add_argument("--label", required=True, help="obs column with ground-truth class")
    ap.add_argument("--passes", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--backbone", default="cnn_small")
    ap.add_argument("--no-normalize", action="store_true", help="matrix already log-normalized")
    ap.add_argument("--top-genes", type=int, default=30)
    a = ap.parse_args()
    compare(a.h5ad, a.label, a.passes, a.epochs, a.backbone,
            not a.no_normalize, a.top_genes)


if __name__ == "__main__":
    main()
