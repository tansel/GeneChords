"""CD4 vs CD8 differential expression by (1) DESeq2 pseudobulk and (2) scanpy Wilcoxon,
to sit alongside marginal-t and DeepMapper. Marker-recovery comparison across methods."""
from __future__ import annotations
import os, sys, json, time
sys.path.insert(0,"."); sys.path.insert(0,"bench")
import numpy as np, pandas as pd, scanpy as sc, anndata as ad
from pydeepmapper.io import load_10x_populations
OUT="results/attribution_de"; os.makedirs(OUT,exist_ok=True)
CD8={"Cyto","NaiveCyto"}; K=5; MARKERS=["CD8A","CD8B","CD4","CD40LG","IL7R","CCR7","GZMB","NKG7","CD3D","GNLY","CD3E","TRAC","CCL5"]

def rank_of(df_sorted_index, gene):
    m=np.where(np.asarray(df_sorted_index)==gene)[0]
    return int(m[0]+1) if len(m) else None

def main():
    t0=time.time()
    specs=[("data/cd4/cd4_t_helper","Helper"),("data/cd4/regulatory_t","Treg"),("data/cd4/naive_t","Naive"),
           ("data/cd4/memory_t","Memory"),("data/pbmc/cytotoxic_t","Cyto"),("data/pbmc/naive_cytotoxic","NaiveCyto")]
    ds=load_10x_populations(specs, normalize=False, n_per_class=1000, seed=0)   # RAW counts
    genes=np.asarray([str(g) for g in ds.var_names]); X=np.asarray(ds.X); y=ds.y
    grp=np.array(["CD8" if ds.label_names[c] in CD8 else "CD4" for c in y])
    print(f"{X.shape[0]} cells x {X.shape[1]} genes; CD8={int((grp=='CD8').sum())} CD4={int((grp=='CD4').sum())}", flush=True)

    # ---------- (1) DESeq2 pseudobulk (K reps per population) ----------
    rng=np.random.default_rng(0); rows=[]; meta=[]
    for c,name in enumerate(ds.label_names):
        cells=rng.permutation(np.where(y==c)[0])
        for k,ch in enumerate(np.array_split(cells,K)):
            rows.append(X[ch].sum(0)); meta.append({"grp":"CD8" if name in CD8 else "CD4","pop":name,"rep":f"{name}{k}"})
    pb=pd.DataFrame(np.array(rows).round().astype(int), columns=genes, index=[m["rep"] for m in meta])
    pb=pb.loc[:, pb.sum(0)>10]; md=pd.DataFrame(meta, index=pb.index)
    from pydeseq2.dds import DeseqDataSet; from pydeseq2.ds import DeseqStats
    dds=DeseqDataSet(counts=pb, metadata=md, design="~grp", quiet=True); dds.deseq2()
    d2=DeseqStats(dds, contrast=["grp","CD8","CD4"], quiet=True); d2.summary(); r2=d2.results_df.sort_values("padj")
    r2.to_csv(f"{OUT}/cd4_vs_cd8_deseq2_pseudobulk.csv")
    n2=int((r2["padj"]<0.05).sum())
    print(f"[DESeq2 pseudobulk] {pb.shape[0]} pb-samples x {pb.shape[1]} genes -> {n2} sig(padj<.05)", flush=True)

    # ---------- (2) scanpy Wilcoxon ----------
    a=ad.AnnData(X.astype(np.float32)); a.var_names=genes; a.obs["grp"]=grp
    sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a)
    sc.tl.rank_genes_groups(a, "grp", groups=["CD8"], reference="CD4", method="wilcoxon")
    rg=sc.get.rank_genes_groups_df(a, group="CD8").set_index("names")
    rg.to_csv(f"{OUT}/cd4_vs_cd8_scanpy_wilcoxon.csv")
    nsc=int((rg["pvals_adj"]<0.05).sum())
    print(f"[scanpy Wilcoxon]  {a.n_obs} cells -> {nsc} sig(padj<.05)", flush=True)

    # ---------- marker recovery across methods ----------
    d2_idx=[str(i).split(".")[0] for i in r2.index]      # rank by padj
    sc_idx=list(rg.index)                                # rank by wilcoxon score (default sort)
    dmb=json.load(open(f"{OUT}/cd4_vs_cd8_bestshot.json"))["known_marker_recovery"]
    print("\n=== marker rank by method (lower = stronger) ===", flush=True)
    print(f"{'gene':7s} {'DESeq2-pb':>10s} {'scanpy-Wilx':>12s} {'DeepMapper':>11s}", flush=True)
    table={}
    for m in MARKERS:
        d2r=rank_of(d2_idx,m); scr=rank_of(sc_idx,m); dmr=(dmb.get(m) or {}).get("dm_rank")
        table[m]={"deseq2_pb":d2r,"scanpy_wilcoxon":scr,"deepmapper_bestshot":dmr,
                  "deseq2_log2fc":round(float(r2.iloc[d2_idx.index(m)]["log2FoldChange"]),2) if m in d2_idx else None}
        print(f"{m:7s} {str(d2r):>10s} {str(scr):>12s} {str(dmr):>11s}", flush=True)
    json.dump({"deseq2_pb_sig":n2,"scanpy_sig":nsc,"K_pseudoreps":K,"marker_rank_by_method":table},
              open(f"{OUT}/cd4_vs_cd8_de_methods.json","w"), indent=2)
    print(f"\nDONE ({time.time()-t0:.0f}s) -> {OUT}/cd4_vs_cd8_de_methods.json", flush=True)

if __name__=="__main__": main()
