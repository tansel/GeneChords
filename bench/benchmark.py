"""DeepMapper benchmark, verify the two project hypotheses empirically.

H1 (augmentation): pseudo-images need no/minimal augmentation, aug-off is as good
    or better than aug-on.
H2 (small model): a small locality-biased CNN is faster and at least as accurate as
    ResNet-18 / a ViT here.

It also checks **signal recovery**: a synthetic "needle-in-haystack" (NIHS) dataset
plants a few real signal features among many noise features; a good run gives those
planted features a high top-k selection frequency.

Runs standalone (synthetic data) once torch is installed:

    python bench/benchmark.py --samples 1500 --features 400 --signal 8 --passes 10

Reports, per backbone × augmentation: mean held-out accuracy, wall-clock/pass, and
the recall of planted signal features in the accumulated top-k. Pure-core logic
(data generation, signal recovery scoring) is importable/testable without torch.
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from dataclasses import dataclass
from typing import List, Tuple


def make_nihs(n_samples: int, n_features: int, n_signal: int, n_classes: int = 2,
              seed: int = 0) -> Tuple[list, list, List[int]]:
    """Synthetic needle-in-haystack. Returns (X, y, signal_indices).

    `n_signal` features carry a class-dependent shift; the rest are noise. Pure
    Python (no numpy) so it is importable without heavy deps; the harness converts
    to arrays when torch is present.
    """
    rng = random.Random(seed)
    signal = sorted(rng.sample(range(n_features), n_signal))
    # per-class mean shift on each signal feature
    shifts = {c: {j: rng.uniform(0.8, 2.0) * (1 if rng.random() < 0.5 else -1)
                  for j in signal} for c in range(n_classes)}
    X, y = [], []
    for _ in range(n_samples):
        c = rng.randrange(n_classes)
        row = [rng.gauss(0, 1) for _ in range(n_features)]
        for j in signal:
            row[j] += shifts[c][j]
        X.append(row)
        y.append(c)
    return X, y, signal


def signal_recall(findings, signal: List[int], k: int) -> float:
    """Fraction of planted signal features that land in the accumulated top-k
    (by selection frequency)."""
    ranked = [idx for idx, _f, _m in findings.ranking(top=k)]
    hit = sum(1 for s in signal if s in ranked)
    return hit / len(signal) if signal else 0.0


@dataclass
class Row:
    backbone: str
    augment: str
    mean_acc: float
    sec_per_pass: float
    signal_recall: float


def run_benchmark(samples, features, signal, passes, epochs, classes, seed):
    try:
        import numpy as np  # noqa: F401
    except ImportError:
        print("This benchmark needs torch + numpy installed to execute.\n"
              "The synthetic generator and scoring are importable without them.")
        return []

    from pydeepmapper.config import AugmentConfig, BackboneSpec, DeepMapperConfig
    from pydeepmapper.runner import run

    X, y, planted = make_nihs(samples, features, signal, classes, seed)
    k = max(signal, 10)
    grid = [("cnn_small", False), ("cnn_small", True),
            ("resnet18", False), ("vit_cct", False)]
    rows: List[Row] = []
    for kind, aug_on in grid:
        cfg = DeepMapperConfig(
            n_passes=passes, epochs=epochs, top_k=k, seed=seed,
            backbone=BackboneSpec(kind=kind, in_chans=1),
            augment=AugmentConfig(enabled=aug_on, gaussian_noise_std=0.1 if aug_on else 0.0))
        t0 = time.time()
        try:
            f = run(X, y, cfg)
        except Exception as e:                     # backbone dep missing etc.
            print(f"  [skip] {kind} aug={aug_on}: {e}")
            continue
        dt = time.time() - t0
        mean_acc = sum(f.accuracies) / len(f.accuracies) if f.accuracies else 0.0
        rows.append(Row(kind, "on" if aug_on else "off", mean_acc,
                        dt / max(1, f.n_passes_run), signal_recall(f, planted, k)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=1500)
    ap.add_argument("--features", type=int, default=400)
    ap.add_argument("--signal", type=int, default=8)
    ap.add_argument("--passes", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--classes", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = run_benchmark(a.samples, a.features, a.signal, a.passes, a.epochs,
                         a.classes, a.seed)
    if not rows:
        return
    print(f"\n{'backbone':<12}{'aug':<5}{'acc':>8}{'sec/pass':>10}{'signal_recall':>15}")
    print("-" * 50)
    for r in rows:
        print(f"{r.backbone:<12}{r.augment:<5}{r.mean_acc:>8.3f}"
              f"{r.sec_per_pass:>10.2f}{r.signal_recall:>15.2f}")
    print("\nH1 (aug): compare cnn_small aug=off vs aug=on.")
    print("H2 (small): compare cnn_small vs resnet18 vs vit_cct on acc AND sec/pass.")


if __name__ == "__main__":
    sys.path.insert(0, ".")
    main()
