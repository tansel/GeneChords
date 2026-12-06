"""Phase 2a: multi-seed attribution stability for mouse naive-vs-TEM CD4.
Runs the DeepMapper CNN + IG pipeline under several seeds (arrangement + training)
and measures how reproducible the top-40 attributed genes are (pairwise Jaccard,
consensus genes). Also reports the de-novo ribosomal fraction per seed. Uses the
refined plateau early-stop, so it doubles as the Phase 1 re-run.

  python bench/mouse_phase2_stability.py --per-class 1500 --passes 2 --seeds 5
Loads the matrix once, then loops seeds. Read-only on the data.
"""
import argparse, json, os, re, sys, random
import numpy as np, pandas as pd
from itertools import combinations

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pydeepmapper.config import DeepMapperConfig, BackboneSpec
from pydeepmapper.runner import run

D = "data/SCP490/"

def is_ribo(g):
    if g.startswith("Rps6k"): return False
    return bool(re.match(r"^Rp[ls]\d", g)) or g in {"Rplp0","Rplp1","Rplp2","Rpsa","Fau"}

def top40(F, genes):
    order = sorted(range(F.n_features), key=lambda i:-F.median_importance[i])
    return [genes[i] for i in order[:40]]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=1500)
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default="results/mouse_cd4_naive_vs_tem/phase2_stability.json")
    a = ap.parse_args()
    random.seed(0)

    lab = {}
    with open(D+"Metadata.txt", encoding="latin-1") as fh:
        fh.readline(); fh.readline()
        for ln in fh:
            f = ln.rstrip("\n").split("\t"); bc, sub = f[0], f[7]
            if sub == "TEM": lab[bc] = 1
            elif sub.startswith("Na") and "Isg" not in sub: lab[bc] = 0
    naive = [b for b,v in lab.items() if v==0]; tem = [b for b,v in lab.items() if v==1]
    k = min(a.per_class, len(tem))
    pick = random.sample(naive, k) + random.sample(tem, k)
    y = np.array([lab[b] for b in pick], dtype=np.int64)
    print(f"loading {2*k} cells (matrix read once) ...", flush=True)
    df = pd.read_csv(D+"RawData1.csv", usecols=["GENE"]+pick, index_col="GENE")[pick]
    genes = df.index.tolist()
    X = df.values.T.astype(np.float32); del df
    tot = X.sum(1, keepdims=True); tot[tot==0] = 1
    X = np.log1p(X / tot * 1e4).astype(np.float32)
    print(f"X {X.shape}; running {a.seeds} seeds x {a.passes} passes (early-stop) ...", flush=True)

    runs = []
    for s in range(a.seeds):
        cfg = DeepMapperConfig(n_passes=a.passes, epochs=250, batch_size=16,
                               backbone=BackboneSpec(kind="cnn"),
                               attribution="integrated_gradients", ig_internal_batch=16,
                               attribution_samples=64, lr=1e-3, seed=s)
        F = run(X, y, cfg, feature_names=genes)
        t = top40(F, genes)
        rp = [g for g in t if is_ribo(g)]
        runs.append({"seed": s, "acc": [round(x,3) for x in F.accuracies],
                     "stop_epochs": F.stop_epochs, "rp_frac": len(rp)/40, "top40": t})
        print(f"  seed {s}: acc {runs[-1]['acc']} stop {F.stop_epochs} RP {len(rp)}/40", flush=True)

    sets = [set(r["top40"]) for r in runs]
    jac = [len(a_ & b_)/len(a_ | b_) for a_, b_ in combinations(sets, 2)]
    from collections import Counter
    freq = Counter(g for s_ in sets for g in s_)
    consensus_all = sorted(g for g,c in freq.items() if c == len(sets))
    consensus_4 = sorted(g for g,c in freq.items() if c >= max(1, len(sets)-1))
    rp_consensus = [g for g in consensus_all if is_ribo(g)]
    res = {"n_seeds": a.seeds, "passes": a.passes, "per_class": int(k),
           "jaccard_mean": round(float(np.mean(jac)),3), "jaccard_sd": round(float(np.std(jac)),3),
           "jaccard_min": round(float(min(jac)),3), "jaccard_max": round(float(max(jac)),3),
           "rp_frac_per_seed": [r["rp_frac"] for r in runs],
           "consensus_all_n": len(consensus_all), "consensus_all_rp_n": len(rp_consensus),
           "consensus_all_rp": rp_consensus, "consensus_ge4": consensus_4, "runs": runs}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=2)
    print(f"\nJaccard top-40 across {a.seeds} seeds: mean {res['jaccard_mean']} "
          f"(min {res['jaccard_min']}, max {res['jaccard_max']})")
    print(f"consensus in ALL seeds: {len(consensus_all)} genes, {len(rp_consensus)} ribosomal")
    print(f"RP fraction per seed: {res['rp_frac_per_seed']}")
    print("wrote", a.out)

if __name__ == "__main__":
    main()
