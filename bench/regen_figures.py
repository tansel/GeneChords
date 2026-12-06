"""Re-render existing results/ figures with the current plots.py renderer WITHOUT retraining.

The older runs saved only the per-class ``report`` (not y_true/y_pred), so the confusion
matrices are reconstructed from their (published) integer counts and re-expanded into
y_true/y_pred. Every reconstruction is asserted against the saved report (support, recall,
precision) so a mis-transcribed count aborts the run instead of silently shipping a wrong
figure. Numbers are therefore identical to the published figures; only the rendering changes
(sklearn ConfusionMatrixDisplay, corrected colorbar, top-right legends).

    python bench/regen_figures.py
"""
from __future__ import annotations
import json
import os
import numpy as np
from pydeepmapper import plots

# Confusion COUNTS read off the committed figures, rows in each dataset's `classes` order.
# C[i][j] = #(true=i, predicted=j).
COUNTS = {
    "cd4_4way": [           # Helper, Memory, Naive, Treg
        [27, 1, 31, 66],
        [0, 115, 0, 10],
        [23, 2, 76, 24],
        [9, 0, 5, 111]],
    "cd4_memory_vs_rest": [  # Other, Memory
        [374, 1],
        [5, 120]],
    "cd8_2way": [            # Cytotoxic, NaiveCytotoxic
        [89, 36],
        [2, 123]],
    "pbmc_broad": [         # B, CD4_Helper, CD8_Cytotoxic, Monocyte, NK
        [17, 0, 54, 0, 54],
        [0, 32, 51, 0, 42],
        [0, 0, 119, 0, 6],
        [0, 0, 0, 23, 102],
        [0, 0, 2, 0, 123]],
}
ROOT = "results"


def reconstruct(counts):
    """Counts matrix -> (y_true, y_pred) integer arrays that reproduce it exactly."""
    yt, yp = [], []
    for i, row in enumerate(counts):
        for j, c in enumerate(row):
            yt += [i] * int(c)
            yp += [j] * int(c)
    return np.array(yt), np.array(yp)


def validate(counts, classes, report):
    """Assert the counts reconcile with the saved report (support, recall, precision)."""
    C = np.array(counts, dtype=float)
    assert C.shape == (len(classes), len(classes)), f"shape {C.shape} != {len(classes)}"
    col = C.sum(0)
    for i, c in enumerate(classes):
        r = report[c]
        support, tp, rowsum = r["support"], C[i, i], C[i].sum()
        assert abs(rowsum - support) < 0.5, f"{c}: rowsum {rowsum} != support {support}"
        assert abs(tp / rowsum - r["recall"]) < 1e-2, f"{c}: recall mismatch"
        if col[i] > 0:
            assert abs(tp / col[i] - r["precision"]) < 1e-2, f"{c}: precision mismatch"


def main():
    for name, counts in COUNTS.items():
        d = os.path.join(ROOT, name)
        m = json.load(open(os.path.join(d, "metrics.json")))
        classes, rep = m["classes"], m["deepmapper"]["report"]
        backbone, acc = m["backbone"], m["deepmapper"]["accuracy"]
        validate(counts, classes, rep)                 # aborts on any mismatch
        yt, yp = reconstruct(counts)

        plots.confusion_matrix(yt, yp, classes, os.path.join(d, "confusion"),
                               title=f"{name}: DeepMapper ({backbone})  acc={acc:.3f}")
        plots.per_class_metrics(rep, classes, os.path.join(d, "per_class"),
                                title=f"{name}: per-class precision/recall/F1")
        plots.method_comparison(
            [{"method": f"DeepMapper\n({backbone})", "accuracy": acc},
             {"method": "scanpy\nPCA+LR", "accuracy": m["scanpy"]["pca_logreg_accuracy"]}],
            os.path.join(d, "compare"), title=f"{name}: classification accuracy")
        print(f"  {name}: validated + re-rendered confusion / per_class / compare ({len(yt)} cells)")
    print("done, all figures regenerated with the current renderer, numbers unchanged.")


if __name__ == "__main__":
    main()
