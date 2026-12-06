"""Does the chord survive dropping the highly expressed suspects?

The LLM answer flagged MALAT1, NEAT1, FTL, RACK1 and EEF2 as possibly selected
for abundance rather than mechanism. That is a testable claim: refit without
them and see what the chord loses, and what takes their place.

Three arms, all same split, same protocol, selection on TRAIN only:
  full        the chord as reported
  minus5      the five named genes removed from the candidate pool
  minus_abundant  a principled version: every gene in the top 1% by mean
                  expression removed, which catches the same class without
                  hand-picking names
"""
import json, sys, time
import numpy as np
from scipy import sparse
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

OUTD = "/media/tansel/PHEAVEN2/GeneChords"
V2 = f"{OUTD}/cache/CVCL_0546_bortezomib_v2"
FLAGGED = ["MALAT1", "NEAT1", "FTL", "RACK1", "EEF2"]
TOPK, SEEDS = 60, [0, 1, 2]

def norm(X):
    c = np.asarray(X.sum(axis=1)).ravel(); c[c == 0] = 1
    Xn = sparse.diags(1e4 / c) @ X; Xn.data = np.log1p(Xn.data); return Xn.tocsr()

def mass_auc(Xtr, ytr):
    n1 = int(ytr.sum()); n0 = len(ytr) - n1; a = np.zeros(Xtr.shape[1])
    for lo in range(0, Xtr.shape[1], 4000):
        b = np.asarray(Xtr[:, lo:lo+4000].todense())
        r = np.apply_along_axis(rankdata, 0, b)
        u = r[ytr == 1].sum(axis=0) - n1*(n1+1)/2
        a[lo:lo+4000] = np.maximum(u/(n1*n0), 1-u/(n1*n0))
    return a

z = np.load(f"{V2}_meta.npz", allow_pickle=True)
genes = z["genes"].astype(str); Xall = sparse.load_npz(f"{V2}_X.npz")
rng = np.random.default_rng(0); pos = np.where(z["y"] == 1)[0]; keep = [pos]
for p in np.unique(z["plates"][pos]):
    c = np.where((z["y"] == 0) & (z["plates"] == p))[0]
    if len(c): keep.append(rng.choice(c, min(int((z["plates"][pos]==p).sum()), len(c)), replace=False))
sel = rng.permutation(np.concatenate(keep))
X = norm(Xall[sel]); y = z["y"][sel]
gi = {g: i for i, g in enumerate(genes)}
flag_idx = np.array([gi[g] for g in FLAGGED if g in gi])
mean_expr = np.asarray(X.mean(axis=0)).ravel()
abundant = np.argsort(-mean_expr)[:int(0.01*X.shape[1])]      # top 1%
print(f"flagged {len(flag_idx)} genes; top-1% abundant = {len(abundant)} genes; "
      f"flagged inside it: {len(set(flag_idx) & set(abundant))}/{len(flag_idx)}")

res = {"arms": {}, "flagged": FLAGGED}
for name, drop in (("full", np.array([], int)), ("minus5", flag_idx),
                   ("minus_abundant_top1pct", abundant)):
    aucs, members = [], None
    for s in SEEDS:
        itr, ite = train_test_split(np.arange(len(y)), test_size=0.4, stratify=y, random_state=s)
        Xtr, Xte, ytr, yte = X[itr], X[ite], y[itr], y[ite]
        au = mass_auc(Xtr, ytr)
        au[drop] = -1                                  # remove from the pool
        top = np.argsort(au)[::-1][:TOPK]
        a = np.asarray(Xtr[:, top].todense()); b = np.asarray(Xte[:, top].todense())
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(a, ytr)
        aucs.append(float(roc_auc_score(yte, m.decision_function(b))))
        if s == 0: members = [str(g) for g in genes[top]]
    res["arms"][name] = {"auc_mean": round(float(np.mean(aucs)), 4),
                         "auc_sd": round(float(np.std(aucs)), 4),
                         "per_seed": [round(v, 4) for v in aucs],
                         "top12": members[:12], "members_seed0": members}
    print(f"  {name:24s} {np.mean(aucs):.4f} +- {np.std(aucs):.4f}   top: {members[:6]}")

full = set(res["arms"]["full"]["members_seed0"])
for k in ("minus5", "minus_abundant_top1pct"):
    new = [g for g in res["arms"][k]["members_seed0"] if g not in full]
    res["arms"][k]["genes_that_replaced_the_dropped"] = new
    print(f"  {k}: {len(new)} new members, e.g. {new[:8]}")
json.dump(res, open(f"{OUTD}/results/tahoe_exclude_abundant.json", "w"), indent=2)
print("DONE")
