"""CD4+ vs CD8+ — DeepMapper's best-shot config: ribosomal-masked + HVG-2000 + longer
training. Fair rematch vs marginal DE after removing the ribosomal-attribution artifact."""
from __future__ import annotations
import os, sys, json, time, re
sys.path.insert(0,"."); sys.path.insert(0,"bench")
import numpy as np, pandas as pd, scanpy as sc, anndata as ad
from pydeepmapper.io import load_10x_populations
from pydeepmapper.config import DeepMapperConfig, BackboneSpec
from pydeepmapper.runner import run
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
OUT="results/attribution_de"; os.makedirs(OUT,exist_ok=True); TOPK=60; RIBO=re.compile(r"^(RPL|RPS|MRPL|MRPS|RPLP|FAU)",re.I)
def marginal_de(X,y):
    A,B=X[y==1],X[y==0]; mA,mB=A.mean(0),B.mean(0); vA,vB=A.var(0,ddof=1),B.var(0,ddof=1)
    se=np.sqrt(vA/len(A)+vB/len(B)); se[se==0]=np.inf; return mA,mB,(mA-mB)/se,np.log2((mA+1e-6)/(mB+1e-6))
def single_auc(x,y): a=roc_auc_score(y,x); return max(a,1-a)
def cv_auc(X,y): return float(cross_val_score(make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,C=0.5)),X,y,cv=StratifiedKFold(5,shuffle=True,random_state=0),scoring="roc_auc").mean())

def main():
    t0=time.time()
    cd4=[("data/cd4/cd4_t_helper","Helper"),("data/cd4/regulatory_t","Treg"),("data/cd4/naive_t","Naive"),("data/cd4/memory_t","Memory")]
    cd8=[("data/pbmc/cytotoxic_t","Cyto"),("data/pbmc/naive_cytotoxic","NaiveCyto")]
    ds=load_10x_populations(cd4+cd8, normalize=True, n_per_class=1000, seed=0)
    genes=np.asarray([str(g) for g in ds.var_names]); X0=np.asarray(ds.X)
    is_cd8=np.array([ds.label_names[c] in {"Cyto","NaiveCyto"} for c in ds.y]).astype(int)
    # 1) mask ribosomal
    ribo=np.array([bool(RIBO.match(g)) for g in genes]); keep_g=~ribo
    Xg=X0[:,keep_g]; g2=genes[keep_g]
    # 2) HVG top-2000 (scanpy on the ribo-masked matrix)
    a=ad.AnnData(Xg.astype(np.float32)); a.var_names=g2
    sc.pp.highly_variable_genes(a, n_top_genes=2000)
    hv=a.var["highly_variable"].to_numpy(); Xh=Xg[:,hv]; gh=g2[hv]
    print(f"genes: {len(genes)} -> mask ribo ({ribo.sum()}) -> {len(g2)} -> HVG-2000 -> {Xh.shape[1]}", flush=True)
    # 3) balance 2000 CD8 vs 2000 CD4
    rng=np.random.default_rng(0); c8=np.where(is_cd8==1)[0]
    c4cls=[i for i,n in enumerate(ds.label_names) if n not in {"Cyto","NaiveCyto"}]; per=len(c8)//len(c4cls)+1
    c4=np.concatenate([rng.choice(np.where(ds.y==c)[0],min(per,(ds.y==c).sum()),replace=False) for c in c4cls]); c4=rng.permutation(c4)[:len(c8)]
    sel=rng.permutation(np.concatenate([c8,c4])); X,y=Xh[sel],is_cd8[sel]
    print(f"balanced {len(y)} cells x {X.shape[1]} HVG genes; CD8={int(y.sum())} CD4={int((1-y).sum())}", flush=True)
    # 4) DeepMapper best-shot: more passes + epochs
    cfg=DeepMapperConfig(n_passes=5, epochs=80, top_k=X.shape[1], seed=0, backbone=BackboneSpec(kind="cnn"))
    f=run(X,y,cfg,feature_names=list(gh)); acc=sum(f.accuracies)/len(f.accuracies) if f.accuracies else 0.0
    full=f.ranking(X.shape[1]); dm_rank={str(n):i+1 for i,(n,_s,_m) in enumerate(full)}
    print(f"DeepMapper best-shot acc={acc:.3f} ({f.n_accepted} passes, {time.time()-t0:.0f}s)", flush=True)
    mA,mB,tstat,log2fc=marginal_de(X,y); uni_rank=(-np.abs(tstat)).argsort().argsort()+1
    df=pd.DataFrame({"gene":gh,"dm_rank":[dm_rank[g] for g in gh],"uni_rank":uni_rank,"log2fc_cd8_minus_cd4":log2fc})
    df.to_csv(f"{OUT}/cd4_vs_cd8_bestshot_all_genes.csv",index=False)
    spearman=float(pd.Series(df.dm_rank).corr(pd.Series(df.uni_rank),method="spearman"))
    markers=["CD8A","CD8B","CD4","CD40LG","IL7R","CCR7","GZMB","NKG7","CD3D","GNLY","CD3E"]
    mrec={m:(int(df[df.gene==m]["dm_rank"].iloc[0]) if (df.gene==m).any() else None,
             int(df[df.gene==m]["uni_rank"].iloc[0]) if (df.gene==m).any() else None) for m in markers}
    top=df.sort_values("dm_rank").head(TOPK).copy()
    gi={g:i for i,g in enumerate(gh)}
    ribo_top=float(np.mean([bool(RIBO.match(g)) for g in top["gene"]]))
    res={"name":"cd4_vs_cd8_bestshot","config":"ribo-masked + HVG2000 + 5passes/80ep",
         "n_cells":int(len(y)),"n_genes":int(X.shape[1]),"dm_balanced_accuracy":round(float(acc),4),
         "spearman_dm_vs_de":round(spearman,3),"ribo_frac_in_top60":round(ribo_top,3),
         "linear_chord_auc_top60":round(cv_auc(X[:,[gi[g] for g in top["gene"]]],y),3),
         "known_marker_recovery":{m:{"dm_rank":v[0],"de_rank":v[1]} for m,v in mrec.items()},
         "top15_by_dm":top.head(15)[["gene","dm_rank","uni_rank","log2fc_cd8_minus_cd4"]].round(3).to_dict("records")}
    json.dump(res,open(f"{OUT}/cd4_vs_cd8_bestshot.json","w"),indent=2)
    print(f"acc={acc:.3f} spearman={spearman:.3f} ribo_frac_top60={ribo_top:.2f}", flush=True)
    print("markers dm#/de#:", {k:v for k,v in mrec.items() if v[0]}, flush=True)
    print("saved ->", f"{OUT}/cd4_vs_cd8_bestshot.json", flush=True)
if __name__=="__main__": main()
