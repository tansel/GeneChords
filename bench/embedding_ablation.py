"""What in DeepInsight does the work: the embedding, or the canvas?

DeepInsight's t-SNE layout beat an arbitrary arrangement by 0.022 accuracy across
four seeds. That leaves open whether the gain comes from t-SNE specifically, from
any 2D embedding of the genes, or from the grid assignment itself.

Four layouts, identical grid assignment (nearest free cell, densest first),
identical architecture, four training seeds each:

  random      arbitrary permutation, the DeepMapper arrangement
  pca2        the first two principal components of the gene profiles
  umap        a UMAP embedding
  tsne        the t-SNE embedding, DeepInsight's own choice

If pca2 matches tsne, the embedding choice is incidental and the canvas is doing
the work. If tsne leads, its neighbourhood-preserving property is the active
ingredient and DeepInsight's specific choice is load-bearing.
"""
from __future__ import annotations
import json, os, sys, time, warnings
sys.path.insert(0,"/Users/tansel/Dev/deepmapper"); sys.path.insert(0,"bench")
warnings.filterwarnings("ignore")
import numpy as np, torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from attribution_sanity import accuracy, device_of, train, SEED
from pydeepmapper.transform import permutation, square_dim
from deepinsight_layout import assign_grid

OUT="results/attribution_de"; os.makedirs(OUT,exist_ok=True)
dev,_=device_of()
z=np.load("cache/cd4_sanity_input.npz",allow_pickle=True)
X,y=z["X"],z["y"].astype(np.int64); nf=X.shape[1]; dim=square_dim(nf,0)
print(f"device {dev}; {X.shape[0]} cells, {nf} genes, grid {dim}x{dim}",flush=True)

t0=time.time()
P=PCA(n_components=50,random_state=0).fit_transform(X.T)
print(f"  PCA(50) {time.time()-t0:.0f}s",flush=True)
emb={}
emb["pca2"]=P[:,:2]
t0=time.time(); emb["tsne"]=TSNE(n_components=2,init="pca",perplexity=30,
                                 random_state=0,max_iter=500).fit_transform(P)
print(f"  t-SNE {time.time()-t0:.0f}s",flush=True)
try:
    import umap
    t0=time.time(); emb["umap"]=umap.UMAP(n_components=2,random_state=0).fit_transform(P)
    print(f"  UMAP {time.time()-t0:.0f}s",flush=True)
except Exception as e:
    print(f"  UMAP unavailable: {type(e).__name__}",flush=True)

layouts={"random":np.asarray(permutation(SEED,nf))}
for k,v in emb.items(): layouts[k]=assign_grid(v,dim)

yt=torch.tensor(y,dtype=torch.int64)
g=torch.Generator().manual_seed(SEED); order=torch.randperm(len(y),generator=g)
te,tr=order[:500],order[500:]
res={}
print(f"\n{'layout':10s} " + " ".join(f"seed{s}" for s in range(4)) + "    mean      sd")
for name,pm in layouts.items():
    pm=np.asarray(pm); pf=pm[:nf] if len(pm)>=nf else pm
    pf=np.where((pf>=0)&(pf<nf),pf,0)
    Xi=np.transpose(np.pad(X[:,pf],((0,0),(0,dim*dim-nf))).reshape(len(X),dim,dim,1),(0,3,1,2))
    Xt=torch.tensor(Xi,dtype=torch.float32)
    a=[accuracy(train(Xt,yt,tr,2,nf,SEED+7*s,dev),Xt,yt,te,dev) for s in range(4)]
    res[name]={"accs":[round(v,4) for v in a],"mean":round(float(np.mean(a)),4),
               "sd":round(float(np.std(a)),4)}
    print(f"{name:10s} " + " ".join(f"{v:.3f}" for v in a) +
          f"   {np.mean(a):.4f}  {np.std(a):.4f}",flush=True)
    del Xt
json.dump(res,open(f"{OUT}/embedding_ablation.json","w"),indent=2)
print(f"\nwrote {OUT}/embedding_ablation.json")
