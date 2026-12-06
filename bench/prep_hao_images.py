"""Cache a balanced Hao CITE-seq subset in the same form as the Zheng cache.

Sections 4 and 5 of the attribution findings ran on the sorted Zheng data. This
prepares the second dataset for the replication: different donors, different
tissue context, and labels from surface protein rather than from sorting.
"""
import gzip, re, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, scanpy as sc
from anndata import AnnData
from scipy.sparse import coo_matrix
from pathlib import Path

D = Path("data/hao2021"); H = Path("zappia")
N_PER_CLASS = 1000
lab = pd.read_csv(H / "hao_labels.csv")
genes = np.array([l.split("\t")[1] for l in
                  gzip.open(D / "GSM5008737_RNA_3P-features.tsv.gz", "rt").read().splitlines()])
r, c, v = [], [], []
for line in open(D / "rna_subset.coo"):
    a, b, x = line.split(); r.append(int(a)-1); c.append(int(b)-1); v.append(float(x))
X = coo_matrix((v, (c, r)), shape=(len(lab), len(genes))).tocsr()
ad = AnnData(X=X); sc.pp.normalize_total(ad, target_sum=1e4); sc.pp.log1p(ad)

rng = np.random.default_rng(0)
y_all = (lab["label"] == "memory").values.astype(int)
keep = np.concatenate([rng.choice(np.where(y_all == k)[0], N_PER_CLASS, replace=False)
                       for k in (0, 1)])
keep.sort()
Xs = np.asarray(ad.X[keep].todense(), dtype=np.float32)
np.savez_compressed("cache/hao_sanity_input.npz", X=Xs, y=y_all[keep],
                    genes=genes, donor=lab["donor"].values[keep],
                    labels=np.array(["naive", "memory"]))
print(f"cached {Xs.shape}, memory {int(y_all[keep].sum())}, "
      f"naive {int((1-y_all[keep]).sum())}, donors {len(set(lab['donor'].values[keep]))}")
