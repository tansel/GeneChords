"""Attribution stability: are the genes DeepMapper names reproducible across runs (Reviewer R3.4)?
Runs DeepMapper attribution on CD4 memory-vs-rest with several seeds, takes the top-K genes each time,
and reports the pairwise Jaccard overlap of the top-K lists plus the consensus set (genes recovered in
every run). High Jaccard -> the named genes are stable, not run-to-run noise.

Run: PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1 conda run --no-capture-output -n deepmapper \
     python bench/attribution_stability.py
Out: results/attribution_de/attribution_stability.json
"""
from __future__ import annotations
import os, sys, json, time, warnings, itertools
sys.path.insert(0, "."); sys.path.insert(0, "bench")
warnings.filterwarnings("ignore")
import numpy as np
from pydeepmapper.io import load_10x_populations
from pydeepmapper.config import DeepMapperConfig, BackboneSpec
from pydeepmapper.runner import run

OUT = "results/attribution_de"; os.makedirs(OUT, exist_ok=True)
SEEDS = [0, 1, 2, 3, 4]
TOPK = 40


def main():
    t0 = time.time()
    specs = [("data/cd4/cd4_t_helper", "Helper"), ("data/cd4/regulatory_t", "Treg"),
             ("data/cd4/naive_t", "Naive"), ("data/cd4/memory_t", "Memory")]
    ds = load_10x_populations(specs, normalize=True, n_per_class=1000, seed=0)
    y0 = (ds.y == ds.label_names.index("Memory")).astype(int); X0 = np.asarray(ds.X)
    rng = np.random.default_rng(0)
    mem = np.where(y0 == 1)[0]
    rest = np.concatenate([rng.choice(np.where(ds.y == c)[0], len(mem) // 3 + 1, replace=False)
                           for c in range(4) if c != ds.label_names.index("Memory")])
    rest = rng.permutation(rest)[:len(mem)]
    sel = rng.permutation(np.concatenate([mem, rest])); X, y = X0[sel], y0[sel]
    genes = [str(g) for g in ds.var_names]
    print(f"balanced {len(y)} cells ({time.time()-t0:.0f}s)", flush=True)

    topsets = []
    for s in SEEDS:
        cfg = DeepMapperConfig(n_passes=3, epochs=25, top_k=TOPK, seed=s, backbone=BackboneSpec(kind="cnn"))
        f = run(X, y, cfg, feature_names=genes)
        top = [str(n) for n, _sc, _mi in f.ranking(TOPK)]
        topsets.append(set(top))
        print(f"  seed {s}: top-{TOPK} done ({time.time()-t0:.0f}s); e.g. {top[:8]}", flush=True)

    jac = [len(a & b) / len(a | b) for a, b in itertools.combinations(topsets, 2)]
    from collections import Counter
    cnt = Counter(g for ts in topsets for g in ts)
    consensus_all = sorted(g for g, c in cnt.items() if c == len(SEEDS))
    consensus_maj = sorted(g for g, c in cnt.items() if c >= len(SEEDS) - 1)
    res = {"task": "cd4_memory_vs_rest", "topK": TOPK, "seeds": SEEDS,
           "pairwise_jaccard": {"mean": round(float(np.mean(jac)), 3), "sd": round(float(np.std(jac)), 3),
                                "min": round(float(np.min(jac)), 3), "max": round(float(np.max(jac)), 3)},
           "n_in_all_runs": len(consensus_all), "n_in_>=4_of_5_runs": len(consensus_maj),
           "consensus_all_runs": consensus_all}
    json.dump(res, open(f"{OUT}/attribution_stability.json", "w"), indent=2)
    print(f"\nSTABILITY: pairwise Jaccard {res['pairwise_jaccard']['mean']}+/-{res['pairwise_jaccard']['sd']} "
          f"| {len(consensus_all)}/{TOPK} genes in ALL runs, {len(consensus_maj)}/{TOPK} in >=4/5 "
          f"({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
