"""One reusable experiment: DeepMapper vs scanpy on a labeled dataset, with
publication-quality figures + a metrics.json.

Produces, under results/<name>/:
  confusion.{png,pdf}, DeepMapper ensemble confusion matrix (recall-normalized + counts)
  per_class.{png,pdf}, per-class precision / recall / F1
  compare.{png,pdf}, DeepMapper vs scanpy accuracy
  top_genes.{png,pdf}, top attribution genes (ribosomal highlighted)
  metrics.json, all numbers (accuracy, macro-F1, per-class, scanpy ARI/NMI,
                               ribosomal fractions, HVG-dropped fraction)

Used by run_cd4 / run_cd8 / run_broad wrappers; importable as run_experiment().
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import List, Optional

RIBO = re.compile(r"^(RP[SL]|MRP[SL])", re.I)


def _ribo_frac(genes):
    return round(sum(1 for g in genes if RIBO.match(g)) / len(genes), 3) if genes else 0.0


def run_experiment(name: str, ds, passes: int = 3, epochs: int = 15,
                   backbone: str = "cnn", outdir: str = "results",
                   do_attribution: bool = True) -> dict:
    import sys
    sys.path.insert(0, "."); sys.path.insert(0, "bench")
    from pydeepmapper.config import DeepMapperConfig, BackboneSpec
    from pydeepmapper.evaluate import evaluate
    from pydeepmapper import plots
    from scanpy_baseline import run_scanpy, marker_overlap

    out = os.path.join(outdir, name)
    os.makedirs(out, exist_ok=True)
    cfg = DeepMapperConfig(n_passes=passes, epochs=epochs, top_k=40,
                           backbone=BackboneSpec(kind=backbone))

    # --- DeepMapper held-out ensemble eval -> confusion matrix + per-class metrics ---
    t0 = time.time()
    ev = evaluate(ds.X, ds.y, cfg, class_names=ds.label_names)
    dm_secs = round(time.time() - t0, 1)
    figs = []
    figs += plots.confusion_matrix(ev.y_true, ev.y_pred, ds.label_names,
                                   os.path.join(out, "confusion"),
                                   title=f"{name}: DeepMapper ({backbone})  acc={ev.accuracy:.3f}")
    figs += plots.per_class_metrics(ev.report, ds.label_names,
                                    os.path.join(out, "per_class"),
                                    title=f"{name}: per-class precision/recall/F1")

    # --- scanpy baseline (standard DR) ---
    sp = run_scanpy(ds, n_top_genes=2000, n_pcs=50, n_markers=40)
    figs += plots.method_comparison(
        [{"method": f"DeepMapper\n({backbone})", "accuracy": ev.accuracy},
         {"method": "scanpy\nPCA+LR", "accuracy": sp["supervised"]["pca_logreg_accuracy"]}],
        os.path.join(out, "compare"), title=f"{name}: classification accuracy")

    metrics = {
        "name": name, "n_cells": int(ds.n_cells), "n_genes": int(ds.n_genes),
        "classes": ds.label_names, "backbone": backbone, "passes": passes, "epochs": epochs,
        "deepmapper": {"accuracy": ev.accuracy, "macro_f1": ev.macro_f1,
                       "per_pass_acc": ev.per_pass_acc, "seconds": dm_secs,
                       "report": ev.report, "y_true": ev.y_true, "y_pred": ev.y_pred},
        "scanpy": {"leiden_ari": sp["clustering"]["ari"], "leiden_nmi": sp["clustering"]["nmi"],
                   "pca_logreg_accuracy": sp["supervised"]["pca_logreg_accuracy"],
                   "n_hvg_kept": sp["n_hvg_kept"], "seconds": sp["seconds"],
                   "ribo_frac_of_hvg": _ribo_frac(sp["hvg_gene_names"])},
    }

    # --- attribution (top genes + ribosomal / HVG-dropped) ---
    if do_attribution:
        from pydeepmapper.runner import run
        f = run(ds.X, ds.y, cfg, feature_names=ds.var_names)
        top = f.ranking(40)
        genes = [str(g) for g, _sf, _mi in top]
        scores = [float(sf) for _g, sf, _mi in top]
        figs += plots.top_genes(genes, scores, os.path.join(out, "top_genes"),
                                highlight=lambda g: bool(RIBO.match(g)),
                                title=f"{name}: top attribution genes")
        ov = marker_overlap(genes, sp["markers"], sp["hvg_gene_names"])
        metrics["attribution"] = {
            "top_genes": genes,
            "ribo_frac_of_top": _ribo_frac(genes),
            "in_scanpy_markers": ov["in_scanpy_markers"],
            "dropped_by_hvg_frac": round(ov["dropped_by_hvg_frac"], 3),
            "dropped_by_hvg": ov["dropped_by_hvg"],
        }

    with open(os.path.join(out, "metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=2)
    metrics["_figures"] = figs
    print(f"[{name}] DeepMapper acc={ev.accuracy:.3f} macroF1={ev.macro_f1:.3f} | "
          f"scanpy PCA+LR={sp['supervised']['pca_logreg_accuracy']:.3f} ARI={sp['clustering']['ari']:.3f}")
    if do_attribution:
        print(f"  top-gene ribosomal frac={metrics['attribution']['ribo_frac_of_top']:.0%} | "
              f"HVG-dropped frac={metrics['attribution']['dropped_by_hvg_frac']:.0%}")
    print(f"  figures -> {out}/  ({len(figs)} files)")
    return metrics
