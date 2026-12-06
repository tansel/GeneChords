"""DeepMapper attribution vs marginal DE on FACS/bead-sorted 10x PBMC: CD4+ vs CD8+.

CD4 = {T-helper, Treg, naive, memory}; CD8 = {cytotoxic, naive-cytotoxic} (Zheng17).
Well-powered (thousands of cells) contrast — the opposite regime to Daniel's n=8 — so it
tests whether DeepMapper (as classifier + attribution) recovers the DE signal at scale, and
whether it surfaces joint-pattern (gene-chord) genes marginal DE misses.
"""
from __future__ import annotations
import os, sys, json, time
sys.path.insert(0, "."); sys.path.insert(0, "bench")
import numpy as np, pandas as pd
from pydeepmapper.io import load_10x_populations
from pydeepmapper.config import DeepMapperConfig, BackboneSpec
from pydeepmapper.runner import run
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

OUT = "results/attribution_de"; os.makedirs(OUT, exist_ok=True); TOPK = 60

def marginal_de(X, y):
    A, B = X[y == 1], X[y == 0]
    mA, mB = A.mean(0), B.mean(0)
    vA, vB = A.var(0, ddof=1), B.var(0, ddof=1)
    se = np.sqrt(vA/len(A) + vB/len(B)); se[se == 0] = np.inf
    return mA, mB, (mA-mB)/se, np.log2((mA+1e-6)/(mB+1e-6))
def single_auc(x, y): a = roc_auc_score(y, x); return max(a, 1-a)
def cv_auc(X, y, seed=0):
    return float(cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5)),
                                 X, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed), scoring="roc_auc").mean())

def main():
    t0 = time.time()
    cd4 = [("data/cd4/cd4_t_helper","Helper"),("data/cd4/regulatory_t","Treg"),
           ("data/cd4/naive_t","Naive"),("data/cd4/memory_t","Memory")]
    cd8 = [("data/pbmc/cytotoxic_t","Cyto"),("data/pbmc/naive_cytotoxic","NaiveCyto")]
    ds = load_10x_populations(cd4 + cd8, normalize=True, n_per_class=1000, seed=0)
    cd8_names = {"Cyto","NaiveCyto"}
    is_cd8 = np.array([ds.label_names[c] in cd8_names for c in ds.y]).astype(int)
    X0 = np.asarray(ds.X); genes = np.asarray([str(g) for g in ds.var_names])
    # balance: 2000 CD8 vs 2000 CD4 (CD4 sampled evenly over its 4 subsets)
    rng = np.random.default_rng(0)
    cd8_idx = np.where(is_cd8 == 1)[0]
    cd4_classes = [i for i,n in enumerate(ds.label_names) if n not in cd8_names]
    per = len(cd8_idx)//len(cd4_classes) + 1
    cd4_idx = np.concatenate([rng.choice(np.where(ds.y==c)[0], min(per, (ds.y==c).sum()), replace=False) for c in cd4_classes])
    cd4_idx = rng.permutation(cd4_idx)[:len(cd8_idx)]
    sel = rng.permutation(np.concatenate([cd8_idx, cd4_idx]))
    X, y = X0[sel], is_cd8[sel]                       # y=1 CD8, y=0 CD4
    print(f"balanced {len(y)} cells x {ds.n_genes} genes; CD8={int(y.sum())} CD4={int((1-y).sum())}", flush=True)

    cfg = DeepMapperConfig(n_passes=3, epochs=25, top_k=ds.n_genes, seed=0, backbone=BackboneSpec(kind="cnn"))
    f = run(X, y, cfg, feature_names=ds.var_names)
    acc = sum(f.accuracies)/len(f.accuracies) if f.accuracies else 0.0
    full = f.ranking(ds.n_genes)
    dm_rank = {str(n): i+1 for i,(n,_s,_m) in enumerate(full)}
    dm_score = {str(n): float(s) for n,s,_m in full}
    print(f"DeepMapper balanced acc={acc:.3f} ({f.n_accepted} passes, {time.time()-t0:.0f}s)", flush=True)

    mA, mB, tstat, log2fc = marginal_de(X, y)
    abst = np.abs(tstat); uni_rank = (-abst).argsort().argsort()+1
    df = pd.DataFrame({"gene": genes, "dm_score":[dm_score[g] for g in genes], "dm_rank":[dm_rank[g] for g in genes],
                       "uni_abs_t": abst, "uni_rank": uni_rank, "log2fc_cd8_minus_cd4": log2fc,
                       "mean_cd8": mA, "mean_cd4": mB})
    df.to_csv(f"{OUT}/cd4_vs_cd8_all_genes.csv", index=False)
    spearman = float(pd.Series(df.dm_rank).corr(pd.Series(df.uni_rank), method="spearman"))

    # known markers recovery
    markers = ["CD8A","CD8B","CD4","CD40LG","IL7R","CCR7","GZMB","NKG7","CD3D","GNLY","CD3E","TRAC"]
    mrec = {m: {"dm_rank": int(df[df.gene==m]["dm_rank"].iloc[0]) if (df.gene==m).any() else None,
                "de_rank": int(df[df.gene==m]["uni_rank"].iloc[0]) if (df.gene==m).any() else None,
                "log2fc": round(float(df[df.gene==m]["log2fc_cd8_minus_cd4"].iloc[0]),2) if (df.gene==m).any() else None}
            for m in markers}

    top = df.sort_values("dm_rank").head(TOPK).copy()
    top["single_auc"] = [single_auc(X[:, list(genes).index(g)], y) for g in top["gene"]]
    top["class"] = np.where(top["uni_rank"] <= 200, "marginal-strong", "joint-pattern")
    jp = top[top["class"]=="joint-pattern"]
    gi = {g:i for i,g in enumerate(genes)}
    res = {"name":"cd4_vs_cd8","n_cells":int(len(y)),"n_genes":int(ds.n_genes),
           "dm_balanced_accuracy":round(float(acc),4), "spearman_dm_vs_de":round(spearman,3),
           "n_joint_pattern_in_top60":int(len(jp)),
           "best_single_gene_auc":round(float(top["single_auc"].max()),3),
           "linear_chord_auc_top60":round(cv_auc(X[:,[gi[g] for g in top["gene"]]], y),3),
           "known_marker_recovery":mrec,
           "top20_by_dm": top.head(20)[["gene","dm_rank","uni_rank","single_auc","log2fc_cd8_minus_cd4","class"]].round(3).to_dict("records")}
    json.dump(res, open(f"{OUT}/cd4_vs_cd8.json","w"), indent=2)
    print(f"acc={acc:.3f} spearman(DM,DE)={spearman:.3f} joint-pattern in top60={len(jp)}", flush=True)
    print("markers:", {k:(v["dm_rank"],v["de_rank"]) for k,v in mrec.items() if v["dm_rank"]}, flush=True)
    print(f"saved -> {OUT}/cd4_vs_cd8.json", flush=True)

if __name__ == "__main__":
    main()
