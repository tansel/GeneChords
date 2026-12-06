"""Run the real FACS-sorted (Zheng 2017) experiments and emit publication figures.

Each produces results/<name>/{confusion,per_class,compare,top_genes}.{png,pdf} + metrics.json.
Full gene set (~32,738), NO filtering, the thesis condition. Heavy (181x181 images), so
per-class cell counts and passes are modest for a first figure pass; scale up later.
"""
from __future__ import annotations

import sys

sys.path.insert(0, "."); sys.path.insert(0, "bench")
import numpy as np
from pydeepmapper.io import Dataset, load_10x_populations
from experiment import run_experiment

import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--per", type=int, default=500)
_ap.add_argument("--passes", type=int, default=2)
_ap.add_argument("--epochs", type=int, default=200)
_ap.add_argument("--backbone", default="cnn")
_ap.add_argument("--no-attr", action="store_true", help="skip attribution (faster; unreliable until converged)")
_args, _ = _ap.parse_known_args()
PER = _args.per
PASSES = _args.passes
EPOCHS = _args.epochs
BACKBONE = _args.backbone
DO_ATTR = not _args.no_attr

CD4 = [("data/cd4/cd4_t_helper", "Helper"), ("data/cd4/regulatory_t", "Treg"),
       ("data/cd4/naive_t", "Naive"), ("data/cd4/memory_t", "Memory")]
CD8 = [("data/pbmc/cytotoxic_t", "Cytotoxic"), ("data/pbmc/naive_cytotoxic", "NaiveCytotoxic")]
BROAD = [("data/cd4/cd4_t_helper", "CD4_Helper"), ("data/pbmc/cytotoxic_t", "CD8_Cytotoxic"),
         ("data/pbmc/b_cells", "B"), ("data/pbmc/cd14_monocytes", "Monocyte"),
         ("data/pbmc/cd56_nk", "NK")]


def binary_memory(ds: Dataset) -> Dataset:
    mi = ds.label_names.index("Memory")
    y = (ds.y == mi).astype(np.int64)
    return Dataset(X=ds.X, y=y, var_names=ds.var_names,
                   label_names=["Other", "Memory"], obs_label_key="memory_vs_rest")


def main():
    # 1) CD4 4-way (headline) + reuse the loaded matrix for Memory-vs-rest
    print("\n###### CD4 4-way ######")
    cd4 = load_10x_populations(CD4, normalize=True, n_per_class=PER, seed=0)
    run_experiment("cd4_4way", cd4, passes=PASSES, epochs=EPOCHS, backbone=BACKBONE,
                   do_attribution=DO_ATTR)

    print("\n###### CD4 Memory-vs-rest (the clean axis; ribosomal claim) ######")
    run_experiment("cd4_memory_vs_rest", binary_memory(cd4),
                   passes=PASSES, epochs=EPOCHS, backbone=BACKBONE, do_attribution=DO_ATTR)

    print("\n###### CD8 2-way ######")
    cd8 = load_10x_populations(CD8, normalize=True, n_per_class=PER, seed=0)
    run_experiment("cd8_2way", cd8, passes=PASSES, epochs=EPOCHS, backbone=BACKBONE,
                   do_attribution=DO_ATTR)

    print("\n###### Broad 5-lineage (CD4 / CD8 / B / Monocyte / NK) ######")
    broad = load_10x_populations(BROAD, normalize=True, n_per_class=PER, seed=0)
    run_experiment("pbmc_broad", broad, passes=PASSES, epochs=EPOCHS, backbone=BACKBONE, do_attribution=DO_ATTR)

    print("\nALL EXPERIMENTS DONE -> results/")


if __name__ == "__main__":
    main()
