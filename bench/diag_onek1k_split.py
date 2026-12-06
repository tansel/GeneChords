"""Why did the CNN sit at chance on OneK1K when logistic regression reached 0.96?

Isolates one variable at a time, at the cell count the earlier two datasets used,
so the only thing that changes between arms is the split rule.
"""
from __future__ import annotations
import sys, warnings
sys.path.insert(0, "/Users/tansel/Dev/deepmapper"); sys.path.insert(0, "bench")
warnings.filterwarnings("ignore")
import numpy as np, torch
from attribution_sanity import accuracy, build_images, device_of, train, SEED

N = 2000  # what Zheng and Hao used
dev, _ = device_of()
z = np.load("cache/onek1k_sanity_input.npz", allow_pickle=True)
X, y, donor = z["X"], z["y"].astype(np.int64), z["donor"]

rng = np.random.default_rng(SEED)
sub = np.concatenate([rng.choice(np.where(y == k)[0], N // 2, replace=False) for k in (0, 1)])
sub.sort()
Xs, ys, ds = X[sub], y[sub], donor[sub]
nf = Xs.shape[1]
Xt, _ = build_images(Xs, SEED, nf)
yt = torch.tensor(ys, dtype=torch.int64)
print(f"device {dev}; {N} cells, {nf} genes, {len(set(ds))} donors", flush=True)

# arm A: random cell split, exactly as the Zheng and Hao runs did it
g = torch.Generator().manual_seed(SEED)
order = torch.randperm(len(ys), generator=g)
teA, trA = order[:500], order[500:]
print("\n[A] random cell split (cells from a donor can sit on both sides)", flush=True)
mA = train(Xt, yt, trA, 2, nf, SEED, dev)
accA = accuracy(mA, Xt, yt, teA, dev)
sh = len(set(ds[trA.numpy()]) & set(ds[teA.numpy()]))
print(f"    accuracy {accA:.4f}   donors on both sides: {sh}", flush=True)

# arm B: donor-disjoint split, same cells, same size
rng2 = np.random.default_rng(SEED)
uds = np.array(sorted(set(ds))); rng2.shuffle(uds)
te_d = set(uds[:int(round(0.25 * len(uds)))].tolist())
iste = np.array([d in te_d for d in ds])
teB = torch.tensor(np.where(iste)[0]); trB = torch.tensor(np.where(~iste)[0])
print(f"\n[B] donor-disjoint split (train {len(trB)}, test {len(teB)})", flush=True)
mB = train(Xt, yt, trB, 2, nf, SEED, dev)
accB = accuracy(mB, Xt, yt, teB, dev)
sh2 = len(set(ds[trB.numpy()]) & set(ds[teB.numpy()]))
print(f"    accuracy {accB:.4f}   donors on both sides: {sh2}", flush=True)

print(f"\nA random-split {accA:.4f} | B donor-disjoint {accB:.4f}", flush=True)
