"""Replication of the group-permutation results on the CITE-seq data.

Sections 4 and 5 of the attribution findings ran on the sorted Zheng CD4
populations. This repeats them on Hao et al. 2021: different donors, protein
labels rather than sorting, memory against naive CD4, balanced at 1,000 per
class. Same method, same controls, same abundance matching.
"""
from __future__ import annotations
import json, os, re, sys, warnings
sys.path.insert(0, "/Users/tansel/Dev/deepmapper"); sys.path.insert(0, "bench")
warnings.filterwarnings("ignore")
import numpy as np, torch, scanpy as sc
from anndata import AnnData
from attribution_sanity import accuracy, build_images, compare, device_of, train, SEED
from group_permutation import drop
from group_permutation_matched import matched

OUT = "results/attribution_de"; os.makedirs(OUT, exist_ok=True)
RIBO = re.compile(r"^(RPL|RPS|MRPL|MRPS|RPLP|FAU)", re.I)
N_CELLS, N_SEEDS = 400, 5

dev, _ = device_of()
z = np.load("cache/hao_sanity_input.npz", allow_pickle=True)
X, y, genes = z["X"], z["y"].astype(np.int64), z["genes"]
nf = X.shape[1]
print(f"device {dev}; {X.shape[0]} cells, {nf} genes", flush=True)
Xt, perm = build_images(X, SEED, nf)
yt = torch.tensor(y, dtype=torch.int64)
g = torch.Generator().manual_seed(SEED)
order = torch.randperm(len(y), generator=g); te, tr = order[:500], order[500:]
ref = train(Xt, yt, tr, 2, nf, SEED, dev)
print(f"reference accuracy {accuracy(ref, Xt, yt, te, dev):.3f} (baseline 0.500)", flush=True)
randm = train(Xt, yt, tr, 2, nf, SEED, dev)
with torch.no_grad():
    for n, p in randm.named_parameters():
        if p.dim() > 1: torch.nn.init.kaiming_uniform_(p, a=5**0.5)

inv = np.empty(nf, dtype=np.int64); inv[np.asarray(perm)] = np.arange(nf)
is_rp = np.array([bool(RIBO.match(x)) for x in genes]); n_rp = int(is_rp.sum())
ad = AnnData(X=X.copy()); ad.var_names = genes
sc.pp.highly_variable_genes(ad, n_top_genes=2000)
hvg = ad.var["highly_variable"].to_numpy()
me = X.mean(axis=0); det = me > 0
disc_idx = np.array([i for i in np.argsort(-me) if not hvg[i]][:2000])
disc = np.zeros(nf, bool); disc[disc_idx] = True
print(f"{n_rp} ribosomal; {int((is_rp & ~hvg).sum())} of them outside HVG-2000", flush=True)

idx = te[:N_CELLS]; yv = yt[idx].numpy()
Xf = Xt[idx].reshape(len(idx), -1).clone().to(dev)
shape = (len(idx), 1, int(np.sqrt(Xf.shape[1])), int(np.sqrt(Xf.shape[1])))
rng = np.random.default_rng(SEED)
out = {"data": "Hao CITE-seq, protein-gated memory vs naive CD4", "sets": {}}

print(f"\n{'set':28s} {'n':>6s} {'AUC drop':>10s} {'randomised':>12s}")
for name, gi in [("ribosomal", np.where(is_rp)[0]), ("hvg_2000", np.where(hvg)[0]),
                 ("abundant_excluded_2000", disc_idx),
                 ("random_%d" % n_rp, rng.choice(nf, n_rp, replace=False)),
                 ("random_2000", rng.choice(nf, 2000, replace=False))]:
    cols = torch.tensor(inv[gi], dtype=torch.long)
    d, sd, base = drop(ref, Xf, shape, yv, cols, rng)
    dr, _, _ = drop(randm, Xf, shape, yv, cols, rng)
    out["sets"][name] = {"n": int(len(gi)), "auc_drop": round(d, 4),
                         "sd": round(sd, 4), "randomised_model": round(dr, 4),
                         "base_auc": round(base, 4)}
    print(f"{name:28s} {len(gi):6d} {d:10.4f} {dr:12.4f}", flush=True)

print("\nabundance-matched, size-matched")
for tname, tmask in [("ribosomal", is_rp), ("abundant_excluded_2000", disc)]:
    gi0 = np.where(tmask)[0]
    nulls, tgts = [], []
    for s in range(N_SEEDS):
        gi = matched(tmask, me, det, np.random.default_rng(SEED + 400 + s))
        dn, _, _ = drop(ref, Xf, shape, yv, torch.tensor(inv[gi]), rng); nulls.append(dn)
        sub = np.random.default_rng(SEED + 500 + s).choice(gi0, min(len(gi), len(gi0)), replace=False)
        dt, _, _ = drop(ref, Xf, shape, yv, torch.tensor(inv[sub]), rng); tgts.append(dt)
    out["sets"][tname + "_matched"] = {
        "n": int(len(gi)), "target_at_matched_size": round(float(np.mean(tgts)), 4),
        "matched_null": round(float(np.mean(nulls)), 4),
        "ratio": round(float(np.mean(tgts) / max(np.mean(nulls), 1e-9)), 2)}
    print(f"  {tname:24s} n={len(gi):5d}  target {np.mean(tgts):.4f}  "
          f"null {np.mean(nulls):.4f}  ratio {np.mean(tgts)/max(np.mean(nulls),1e-9):.1f}x", flush=True)

json.dump(out, open(f"{OUT}/group_permutation_hao.json", "w"), indent=2)
print(f"\nwrote {OUT}/group_permutation_hao.json")
