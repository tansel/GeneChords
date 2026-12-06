"""Are the down-regulated genes actually down, or is it compositional?

Counts are scaled per cell before comparison. If bortezomib induces chaperones
strongly, those transcripts take a larger share of each library and every other
gene's share falls WITHOUT any biological decrease. The whole down block of the
chord could be that artefact.

Test: compare each gene's treated-vs-control difference computed two ways,
on CP10K-normalised values (what we report) and on RAW counts (immune to
composition). A gene down in one and flat in the other is compositional.
"""
import json
import numpy as np
from scipy import sparse

OUTD = "/media/tansel/PHEAVEN2/GeneChords"
V2 = f"{OUTD}/cache/CVCL_0546_bortezomib_v2"
UP = ["HSPA8","HSP90AA1","HSP90AB1","HSPH1","HSPD1","DNAJB1","UBC","NEAT1","MALAT1"]
DOWN = ["MT-RNR1","MT-ATP6","MT-CO3","CDK6","PTMA","NKD1","MAML2","ROBO2","RAD51B"]

z = np.load(f"{V2}_meta.npz", allow_pickle=True)
genes = z["genes"].astype(str); X = sparse.load_npz(f"{V2}_X.npz")
rng = np.random.default_rng(0); pos = np.where(z["y"] == 1)[0]; keep = [pos]
for p in np.unique(z["plates"][pos]):
    c = np.where((z["y"] == 0) & (z["plates"] == p))[0]
    if len(c): keep.append(rng.choice(c, min(int((z["plates"][pos]==p).sum()), len(c)), replace=False))
sel = rng.permutation(np.concatenate(keep))
Xs = X[sel]; y = z["y"][sel]
gi = {g: i for i, g in enumerate(genes)}

tot = np.asarray(Xs.sum(axis=1)).ravel()
print(f"library size: control median {np.median(tot[y==0]):.0f}, "
      f"treated median {np.median(tot[y==1]):.0f} "
      f"(ratio {np.median(tot[y==1])/np.median(tot[y==0]):.3f})")

# share of the library taken by the chaperone block, per class
hsp = [gi[g] for g in ["HSPA8","HSP90AA1","HSP90AB1","HSPH1","HSPD1","DNAJB1","HSPA1A","HSPA1B"] if g in gi]
share = np.asarray(Xs[:, hsp].sum(axis=1)).ravel() / np.maximum(tot, 1)
print(f"chaperone share of library: control {100*share[y==0].mean():.2f}%, "
      f"treated {100*share[y==1].mean():.2f}%")

c = tot.copy(); c[c == 0] = 1
Xn = sparse.diags(1e4/c) @ Xs; Xn.data = np.log1p(Xn.data)
Xr = Xs.copy(); Xr.data = np.log1p(Xr.data)          # raw counts, log only

res = {"library_ratio": float(np.median(tot[y==1])/np.median(tot[y==0])),
       "chaperone_share_pct": [round(100*float(share[y==0].mean()),3),
                               round(100*float(share[y==1].mean()),3)],
       "genes": {}}
print(f"\n{'gene':12s} {'CP10K delta':>12s} {'raw delta':>11s}   verdict")
for g in UP + DOWN:
    if g not in gi: continue
    i = gi[g]
    dn = float(np.asarray(Xn[y==1, i].todense()).mean() - np.asarray(Xn[y==0, i].todense()).mean())
    dr = float(np.asarray(Xr[y==1, i].todense()).mean() - np.asarray(Xr[y==0, i].todense()).mean())
    if dn < -0.1 and dr > -0.05: v = "COMPOSITIONAL (down only after scaling)"
    elif dn < -0.1 and dr < -0.1: v = "really down"
    elif dn > 0.1 and dr > 0.1:   v = "really up"
    else: v = "weak/ambiguous"
    res["genes"][g] = {"cp10k_delta": round(dn,4), "raw_delta": round(dr,4), "verdict": v}
    print(f"{g:12s} {dn:12.3f} {dr:11.3f}   {v}")
json.dump(res, open(f"{OUTD}/results/tahoe_compositional_check.json","w"), indent=2)
print("\nDONE")
