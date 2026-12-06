"""Rebuild the bortezomib DeepViewer payload from the matrix.

The previous payload was built ad hoc and no script survived, which is how it
came to predate the exact-value arrays: rebuilding it meant guessing. This is
that script, so the next rebuild is one command.

The arrangement is READ FROM THE OLD PAYLOAD rather than regenerated. The seed
that produced it was not recorded, and a fresh permutation would move every
gene to a different pixel, so anyone comparing against the old viewer would be
looking at a different picture for no reason.

Cells are the full plate-matched selection (15,990) rather than the 1,600 the
old payload used, so the class means here agree with every other measurement
in this series instead of being a separate subsample.
"""
import numpy as np
from scipy import sparse

from bioask import genes as bg
from pydeepmapper.viewer import build

OUTD = "/media/tansel/PHEAVEN2/GeneChords"
V2 = f"{OUTD}/cache/CVCL_0546_bortezomib_v2"

rng = np.random.default_rng(0)
z = np.load(f"{V2}_meta.npz", allow_pickle=True)
genes = z["genes"].astype(str)
X = sparse.load_npz(f"{V2}_X.npz")

pos = np.where(z["y"] == 1)[0]
keep = [pos]
for p in np.unique(z["plates"][pos]):
    c = np.where((z["y"] == 0) & (z["plates"] == p))[0]
    if len(c):
        keep.append(rng.choice(c, min(int((z["plates"][pos] == p).sum()), len(c)),
                               replace=False))
sel = rng.permutation(np.concatenate(keep))
Xs = X[sel]
y = z["y"][sel]

tot = np.asarray(Xs.sum(axis=1)).ravel()
tot[tot == 0] = 1
Xn = sparse.diags(1e4 / tot) @ Xs
Xn.data = np.log1p(Xn.data)

perm = np.load(f"{OUTD}/bortezomib_perm.npy")
assert perm.shape[0] == len(genes), f"perm {perm.shape[0]} vs {len(genes)} genes"

c = bg.classify(list(genes))
print(f"{Xs.shape[0]:,} cells, {(y==0).sum():,} control, {(y==1).sum():,} treated")
print(f"{len(genes):,} genes: " + ", ".join(f"{k} {len(v):,}" for k, v in c.items()))

out = build(Xn, y, feature_names=list(genes), perm=perm,
            out_html=f"{OUTD}/viewer/deepviewer_bortezomib.html",
            payload_json=f"{OUTD}/viewer/bortezomib_payload.json",
            class_names=("DMSO control", "bortezomib"),
            n_frames=24, pair_by="similarity",
            title="DeepViewer: bortezomib vs DMSO, SW480")
print("wrote", out)
