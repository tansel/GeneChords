"""Group permutation on OneK1K, with the split taken on donor.

Third dataset for sections 4 and 5 of the attribution findings. Zheng was sorted,
so its label and its batch coincided. Hao gave protein-gated labels over 8 donors.
OneK1K gives 981 donors on one assay, so the model can be fitted on one set of
donors and scored on cells from donors it never saw, which is the design the
earlier two could not support.

Reports the same five sets and the same abundance-matched nulls, so the numbers
line up with results/attribution_de/group_permutation{,_matched}.json.

Run: SANITY_DEVICE=mps PYTORCH_ENABLE_MPS_FALLBACK=1 python bench/group_permutation_onek1k.py
Out: results/attribution_de/group_permutation_onek1k.json
"""
from __future__ import annotations
import json, os, re, sys, warnings
sys.path.insert(0, "/Users/tansel/Dev/deepmapper"); sys.path.insert(0, "bench")
warnings.filterwarnings("ignore")
import numpy as np, torch, scanpy as sc
from anndata import AnnData
from attribution_sanity import accuracy, build_images, device_of, train, SEED
from group_permutation import auc, drop
from group_permutation_matched import matched

OUT = "results/attribution_de"; os.makedirs(OUT, exist_ok=True)
RIBO = re.compile(r"^(RPL|RPS|MRPL|MRPS|RPLP|FAU)", re.I)
N_CELLS, N_SEEDS, TEST_FRAC = 400, 5, 0.2


def main():
    dev, _ = device_of()
    z = np.load("cache/onek1k_sanity_input.npz", allow_pickle=True)
    X, y, genes, donor = z["X"], z["y"].astype(np.int64), z["genes"], z["donor"]
    nf = X.shape[1]
    print(f"device {dev}; {X.shape[0]} cells, {nf} genes, "
          f"{len(set(donor))} donors", flush=True)

    # split on donor: no cell from a test donor is ever fitted on
    rng0 = np.random.default_rng(SEED)
    uds = np.array(sorted(set(donor)))
    rng0.shuffle(uds)
    n_te = int(round(TEST_FRAC * len(uds)))
    te_d = set(uds[:n_te].tolist())
    is_te = np.array([d in te_d for d in donor])
    te = np.where(is_te)[0]; tr = np.where(~is_te)[0]
    rng0.shuffle(te); rng0.shuffle(tr)
    print(f"donors: {len(uds)-n_te} fitted on, {n_te} scored on; "
          f"cells {len(tr)} / {len(te)}", flush=True)
    print(f"donor overlap between splits: "
          f"{len(set(donor[tr]) & set(donor[te]))}", flush=True)

    Xt, perm = build_images(X, SEED, nf)
    yt = torch.tensor(y, dtype=torch.int64)
    ref = train(Xt, yt, torch.tensor(tr), 2, nf, SEED, dev)
    acc = accuracy(ref, Xt, yt, torch.tensor(te), dev)
    print(f"reference accuracy on unseen donors {acc:.3f} (baseline 0.500)", flush=True)

    inv = np.empty(nf, dtype=np.int64); inv[np.asarray(perm)] = np.arange(nf)
    is_rp = np.array([bool(RIBO.match(x)) for x in genes]); n_rp = int(is_rp.sum())
    ad = AnnData(X=X.copy()); ad.var_names = genes
    sc.pp.highly_variable_genes(ad, n_top_genes=2000)
    hvg = ad.var["highly_variable"].to_numpy()
    me = X.mean(axis=0); det = me > 0
    disc_idx = np.array([i for i in np.argsort(-me) if not hvg[i]][:2000])
    disc = np.zeros(nf, bool); disc[disc_idx] = True
    print(f"{n_rp} ribosomal; {int((is_rp & ~hvg).sum())} of them outside HVG-2000",
          flush=True)

    idx = torch.tensor(te[:N_CELLS]); yv = yt[idx].numpy()
    Xf = Xt[idx].reshape(len(idx), -1).clone().to(dev)
    shape = (len(idx), 1, int(np.sqrt(Xf.shape[1])), int(np.sqrt(Xf.shape[1])))
    rng = np.random.default_rng(SEED)
    out = {"data": "OneK1K, donor-disjoint split, memory vs naive CD4",
           "n_donors_total": len(uds), "n_donors_scored": n_te,
           "reference_accuracy": round(acc, 4), "n_cells_scored": N_CELLS,
           "sets": {}, "matched": {}}

    print(f"\n{'set':28s} {'n':>6s} {'AUC drop':>10s}")
    for name, gi in [("ribosomal", np.where(is_rp)[0]), ("hvg_2000", np.where(hvg)[0]),
                     ("abundant_excluded_2000", disc_idx),
                     ("random_%d" % n_rp, rng.choice(nf, n_rp, replace=False)),
                     ("random_2000", rng.choice(nf, 2000, replace=False))]:
        d, sd, base = drop(ref, Xf, shape, yv, torch.tensor(inv[gi], dtype=torch.long), rng)
        out["sets"][name] = {"n": int(len(gi)), "drop": round(d, 4),
                             "sd": round(sd, 4), "base_auc": round(base, 4)}
        print(f"{name:28s} {len(gi):6d} {d:10.4f}", flush=True)

    print()
    for tname, tmask in [("abundant_excluded_2000", disc), ("ribosomal_%d" % n_rp, is_rp)]:
        d0, sd0, _ = drop(ref, Xf, shape, yv,
                          torch.tensor(inv[np.where(tmask)[0]], dtype=torch.long), rng)
        ms = []
        for s in range(N_SEEDS):
            gi = matched(tmask, me, det, np.random.default_rng(SEED + 200 + s))
            d, _, _ = drop(ref, Xf, shape, yv, torch.tensor(inv[gi], dtype=torch.long), rng)
            ms.append(d)
            print(f"  {tname} matched seed {s+1}: {d:.4f} (n={len(gi)})", flush=True)
        adv = d0 - float(np.mean(ms))
        out["matched"][tname] = {"target_drop": round(d0, 4), "sd": round(sd0, 4),
                                 "matched_null_mean": round(float(np.mean(ms)), 4),
                                 "matched_null_values": [round(v, 4) for v in ms],
                                 "advantage": round(adv, 4),
                                 "ratio": round(d0 / max(float(np.mean(ms)), 1e-9), 2)}
        print(f"{tname}: target {d0:.4f}  matched null {np.mean(ms):.4f}  "
              f"advantage {adv:+.4f}\n", flush=True)

    with open(f"{OUT}/group_permutation_onek1k.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"wrote {OUT}/group_permutation_onek1k.json")


if __name__ == "__main__":
    main()
