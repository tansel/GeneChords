"""Is the archived Hao ribosomal ratio of 4.0x robust to the seed, or an artefact of one?

The archived run reproduces exactly on repeat, so it is deterministic. That says
nothing about whether it is stable: the crossdata run, which differs only in its RNG
streams, gives about zero on the same data with the same method. This varies the seed
that drives the train/test split, the model init and the null draws, and reports the
spread of the ratio and of the two drops it is built from.

Run: SANITY_DEVICE=mps PYTORCH_ENABLE_MPS_FALLBACK=1 python bench/hao_ribosomal_seedsweep.py
Out: results/attribution_de/hao_ribosomal_seedsweep.json
"""
from __future__ import annotations
import gc, json, os, re, sys, warnings
sys.path.insert(0, "/Users/tansel/Dev/deepmapper"); sys.path.insert(0, "bench")
warnings.filterwarnings("ignore")
import numpy as np, torch
from attribution_sanity import accuracy, build_images, device_of
from attribution_methods_dense import fit
from group_permutation import drop
from group_permutation_matched import matched

OUT = "results/attribution_de"; os.makedirs(OUT, exist_ok=True)
RIBO = re.compile(r"^(RPL|RPS|MRPL|MRPS|RPLP|FAU)", re.I)
SEEDS = [int(v) for v in os.environ.get("SW_SEEDS", "0,1,2,3,4").split(",")]
N_CELLS, N_NULL = 400, 5
KIND = os.environ.get("SW_KIND", "cnn")
DATA = os.environ.get("SW_DATA", "cache/hao_sanity_input.npz")
CAP = int(os.environ.get("SW_CAP", "0"))          # 0 = use every cell in the cache
TAG = os.environ.get("SW_TAG", "hao")
SPLIT = os.environ.get("SW_SPLIT", "cell")   # cell (original) or donor: 25% of donors scored, none of their cells fitted
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from ribo_sets import ribo_mask, ribo_report


def main():
    dev, _ = device_of()
    z = np.load(DATA, allow_pickle=True)
    X, y, genes = z["X"], z["y"].astype(np.int64), z["genes"]
    dn_all = np.asarray(z["donor"]).astype(str) if "donor" in z.files else None
    if SPLIT == "donor" and dn_all is None: raise SystemExit("no donor array in " + DATA)
    if CAP and CAP < len(y):
        r = np.random.default_rng(0)
        keep = np.concatenate([r.choice(np.where(y == k)[0], CAP // len(np.unique(y)),
                                        replace=False) for k in np.unique(y)])
        keep.sort(); X, y = X[keep], y[keep]
        if dn_all is not None: dn_all = dn_all[keep]
    nf = X.shape[1]
    is_rp = ribo_mask(genes); gi0 = np.where(is_rp)[0]
    me = X.mean(axis=0); det = me > 0
    yt = torch.tensor(y, dtype=torch.int64)
    print(f"device {dev}; {DATA.split('/')[-1]}; backbone {KIND}; {len(y)} cells, "
          f"{nf} genes, {len(gi0)} ribosomal", flush=True)

    out = {"data": DATA, "backbone": KIND, "seeds": SEEDS, "split": SPLIT, "ribo": ribo_report(genes), "runs": []}
    print(f"\n{'seed':>4s} {'acc':>7s} {'ribo':>9s} {'null':>9s} {'ratio':>8s}")
    for s in SEEDS:
        Xt, perm = build_images(X, s, nf)
        inv = np.empty(nf, dtype=np.int64); inv[np.asarray(perm)] = np.arange(nf)
        g = torch.Generator().manual_seed(s)
        if SPLIT == "donor":
            donors = np.unique(dn_all); rd = np.random.default_rng(s)
            test_d = set(rd.choice(donors, max(1, int(round(0.25 * len(donors)))), replace=False))
            mte = np.array([d in test_d for d in dn_all])
            te = torch.tensor(np.where(mte)[0][rd.permutation(int(mte.sum()))])
            tr = torch.tensor(np.where(~mte)[0])
            assert not (set(dn_all[te.numpy()]) & set(dn_all[tr.numpy()]))
        else:
            order = torch.randperm(len(y), generator=g)
            ntest = max(200, int(0.25 * len(y)))
            te, tr = order[:ntest], order[ntest:]
        ref = fit(KIND, Xt, yt, tr, nf, dev, seed=s)
        acc = accuracy(ref, Xt, yt, te, dev)
        idx = te[:N_CELLS]; yv = yt[idx].numpy()
        Xf = Xt[idx].reshape(len(idx), -1).contiguous().clone().to(dev)
        side = int(np.sqrt(Xf.shape[1])); shape = (len(idx), 1, side, side)
        rng = np.random.default_rng(s)
        nulls, tgts = [], []
        for k in range(N_NULL):
            gi = matched(is_rp, me, det, np.random.default_rng(s * 1000 + 400 + k))
            dn, _, _ = drop(ref, Xf, shape, yv, torch.tensor(inv[gi], dtype=torch.long), rng)
            sub = np.random.default_rng(s * 1000 + 500 + k).choice(
                gi0, min(len(gi), len(gi0)), replace=False)
            dt, _, _ = drop(ref, Xf, shape, yv, torch.tensor(inv[sub], dtype=torch.long), rng)
            nulls.append(dn); tgts.append(dt)
        mt, mn = float(np.mean(tgts)), float(np.mean(nulls))
        ratio = mt / mn if abs(mn) > 1e-6 else None
        out["runs"].append({"seed": s, "n_fit": int(len(tr)), "n_scored": int(len(te)), "accuracy": round(acc, 4),
                            "ribosomal": round(mt, 5), "null": round(mn, 5),
                            "ratio": round(ratio, 2) if ratio else None})
        print(f"{s:4d} {acc:7.4f} {mt:9.5f} {mn:9.5f} "
              f"{('%8.2f' % ratio) if ratio else '     n/a'}", flush=True)
        del ref, Xf, Xt; gc.collect()
        if dev == "mps": torch.mps.empty_cache()

    rs = [r["ratio"] for r in out["runs"] if r["ratio"] is not None]
    ts = [r["ribosomal"] for r in out["runs"]]; ns = [r["null"] for r in out["runs"]]
    out["summary"] = {"ratio_values": rs,
                      "ratio_mean": round(float(np.mean(rs)), 2) if rs else None,
                      "ratio_min": round(float(np.min(rs)), 2) if rs else None,
                      "ratio_max": round(float(np.max(rs)), 2) if rs else None,
                      "ribosomal_mean": round(float(np.mean(ts)), 5),
                      "ribosomal_sd": round(float(np.std(ts)), 5),
                      "null_mean": round(float(np.mean(ns)), 5),
                      "null_sd": round(float(np.std(ns)), 5)}
    print(f"\nratio across seeds: {rs}")
    print(f"ribosomal {np.mean(ts):.5f} sd {np.std(ts):.5f} | "
          f"null {np.mean(ns):.5f} sd {np.std(ns):.5f}")
    with open(f"{OUT}/seedsweep_{TAG}.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"wrote {OUT}/hao_ribosomal_seedsweep.json")


if __name__ == "__main__":
    main()
