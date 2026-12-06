"""DeepMapper attribution vs univariate (marginal) differential expression, on CD4 memory-vs-rest.

The point: DeepMapper ranks a gene by how much the CNN (which models JOINT structure) relies on it.
A univariate DE test ranks a gene by its MARGINAL shift between groups. Genes that DeepMapper ranks
high but marginal DE ranks low are candidates for non-additive / conditional ('joint-pattern') signal -
the differentiation lives in the combination, not in any single gene's margin. This script saves both
rankings and the per-gene DE so the figures and the paper can show the divergence honestly.

Run: PYTORCH_ENABLE_MPS_FALLBACK=1 conda run -n deepmapper python bench/dm_attribution_vs_de.py
Out: results/attribution_de/cd4_memory_vs_rest.json  (+ all_genes.csv)
"""
from __future__ import annotations
import os, sys, json, time
sys.path.insert(0, "."); sys.path.insert(0, "bench")
import numpy as np, pandas as pd
from pydeepmapper.io import load_10x_populations
from pydeepmapper.config import DeepMapperConfig, BackboneSpec
from pydeepmapper.runner import run
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import roc_auc_score

OUT = "results/attribution_de"; os.makedirs(OUT, exist_ok=True)
TOPK = 60


def marginal_de(X, y):
    """Vectorised Welch t and log2FC for every gene; group1 (=1) vs group0 (=0)."""
    A, B = X[y == 1], X[y == 0]
    mA, mB = A.mean(0), B.mean(0)
    vA, vB = A.var(0, ddof=1), B.var(0, ddof=1)
    se = np.sqrt(vA / len(A) + vB / len(B)); se[se == 0] = np.inf
    t = (mA - mB) / se
    log2fc = np.log2((mA + 1e-6) / (mB + 1e-6))
    return mA, mB, t, log2fc


def single_auc(x, y):
    a = roc_auc_score(y, x); return max(a, 1 - a)


def cv_auc(X, y, seed=0):
    """5-fold CV AUC of an L2 logistic on the given gene columns (the linear multivariate signal)."""
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    return float(cross_val_score(clf, X, y, scoring="roc_auc",
                                 cv=StratifiedKFold(5, shuffle=True, random_state=seed)).mean())


def main():
    t0 = time.time()
    specs = [("data/cd4/cd4_t_helper", "Helper"), ("data/cd4/regulatory_t", "Treg"),
             ("data/cd4/naive_t", "Naive"), ("data/cd4/memory_t", "Memory")]
    ds = load_10x_populations(specs, normalize=True, n_per_class=1000, seed=0)
    y0 = (ds.y == ds.label_names.index("Memory")).astype(int)
    X0 = np.asarray(ds.X)
    # BALANCE to 1000 memory vs 1000 rest (rest sampled evenly across the 3 other subsets)
    rng = np.random.default_rng(0)
    mem_idx = np.where(y0 == 1)[0]
    rest_idx = np.concatenate([rng.choice(np.where(ds.y == c)[0], len(mem_idx) // 3 + 1, replace=False)
                               for c in range(4) if c != ds.label_names.index("Memory")])
    rest_idx = rng.permutation(rest_idx)[:len(mem_idx)]
    sel = rng.permutation(np.concatenate([mem_idx, rest_idx]))
    X, y = X0[sel], y0[sel]
    genes = np.asarray([str(g) for g in ds.var_names])
    print(f"balanced {len(y)} cells x {ds.n_genes} genes; memory={int(y.sum())} rest={int((1-y).sum())}", flush=True)

    # DeepMapper attribution (on the balanced set)
    cfg = DeepMapperConfig(n_passes=3, epochs=25, top_k=ds.n_genes, seed=0, backbone=BackboneSpec(kind="cnn"))
    f = run(X, y, cfg, feature_names=ds.var_names)
    acc = sum(f.accuracies) / len(f.accuracies) if f.accuracies else 0.0
    full = f.ranking(ds.n_genes)
    dm_rank = {str(n): i + 1 for i, (n, _s, _m) in enumerate(full)}
    dm_score = {str(n): float(s) for n, s, _m in full}
    print(f"DeepMapper balanced acc={acc:.3f} ({f.n_accepted} passes, {time.time()-t0:.0f}s)", flush=True)

    # marginal DE + per-gene AUC on the same balanced matrix
    mA, mB, t, log2fc = marginal_de(X, y)
    abst = np.abs(t)
    uni_rank = (-abst).argsort().argsort() + 1
    df = pd.DataFrame({
        "gene": genes, "dm_score": [dm_score[g] for g in genes], "dm_rank": [dm_rank[g] for g in genes],
        "uni_abs_t": abst, "uni_rank": uni_rank, "log2fc_mem_minus_rest": log2fc,
        "mean_memory": mA, "mean_rest": mB,
    })
    df.to_csv(f"{OUT}/cd4_memory_vs_rest_all_genes.csv", index=False)

    top = df.sort_values("dm_rank").head(TOPK).copy()
    top["class"] = np.where(top["uni_rank"] <= 200, "marginal-strong", "joint-pattern")
    top["single_auc"] = [single_auc(X[:, list(genes).index(g)], y) for g in top["gene"]]

    # --- the decomposition: marginal vs linear-multivariate (gene chord) ---
    gi = {g: i for i, g in enumerate(genes)}
    topk_cols = [gi[g] for g in top["gene"]]
    jp = top[top["class"] == "joint-pattern"]
    jp_cols = [gi[g] for g in jp["gene"]]
    best_single = float(top["single_auc"].max())
    best_single_jp = float(jp["single_auc"].max()) if len(jp) else float("nan")
    chord_topk = cv_auc(X[:, topk_cols], y)
    chord_jp = cv_auc(X[:, jp_cols], y) if len(jp) >= 2 else float("nan")

    res = {
        "name": "cd4_memory_vs_rest", "n_genes": int(ds.n_genes), "dm_balanced_accuracy": float(acc),
        "spearman_dm_vs_uni": float(pd.Series(df.dm_rank).corr(pd.Series(df.uni_rank), method="spearman")),
        "topK": TOPK, "n_joint_pattern_in_topK": int(len(jp)),
        "decomposition": {
            "best_single_gene_auc": round(best_single, 3),
            "best_single_gene_auc_joint_pattern": round(best_single_jp, 3),
            "linear_chord_auc_topK": round(chord_topk, 3),
            "linear_chord_auc_joint_pattern_only": round(chord_jp, 3),
            "note": "joint-pattern genes are marginally weak (single AUC ~0.5) but their linear "
                    "combination (the gene chord) separates the states well above chance.",
        },
        "top_genes": top[["gene", "dm_rank", "uni_rank", "single_auc", "log2fc_mem_minus_rest",
                          "class"]].round(4).to_dict("records"),
    }
    json.dump(res, open(f"{OUT}/cd4_memory_vs_rest.json", "w"), indent=2)
    print(f"saved -> {OUT}/cd4_memory_vs_rest.json", flush=True)
    print(f"  spearman(dm_rank, uni_rank) = {res['spearman_dm_vs_uni']:.3f}", flush=True)
    d = res["decomposition"]
    print(f"  joint-pattern genes in top-{TOPK}: {len(jp)}", flush=True)
    print(f"  best single-gene AUC (joint-pattern) = {d['best_single_gene_auc_joint_pattern']}", flush=True)
    print(f"  linear chord AUC (joint-pattern only) = {d['linear_chord_auc_joint_pattern_only']}", flush=True)
    print(f"  linear chord AUC (all top-{TOPK})      = {d['linear_chord_auc_topK']}", flush=True)


if __name__ == "__main__":
    main()
