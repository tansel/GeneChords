"""Direction agreement across transfer, by gene family.

For every ordered pair of the three datasets and every rank band of chord_transfer.py, each member
present in the target is placed in one family (cytoplasmic ribosomal protein, mitochondrial ribosomal
protein, mitochondrially encoded, Tirosh S or G2/M cell-cycle marker, other), and per family the script
reports how many members the band holds, how many agree in direction between source and target, the share
rising in the source, and the signed mean of the family alone read on the target with source directions.
This answers whether any functional group keeps its direction across a change of design beyond the first
band.

Run: /opt/anaconda3/envs/deepmapper/bin/python bench/chord_transfer_groups.py
Out: results/attribution_de/chord_transfer_groups.json
"""
from __future__ import annotations
import json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chord_transfer import Source, DATASETS, BANDS, zscore_within, _auc  # noqa: E402
from review_controls import S_GENES, G2M_GENES  # noqa: E402

OUT = "results/attribution_de/chord_transfer_groups.json"
CYTO = set(open("data/rev1201/cyto_ribo_hgnc.txt").read().split())
MITO = set(open("data/rev1201/mito_ribo_hgnc.txt").read().split())
CC = set(S_GENES) | set(G2M_GENES)
FAMILIES = ("cytoplasmic ribosomal", "mitoribosomal", "mitochondrially encoded", "cell cycle", "other")


def family(g):
    if g in CYTO:
        return "cytoplasmic ribosomal"
    if g in MITO:
        return "mitoribosomal"
    if g.startswith("MT-"):
        return "mitochondrially encoded"
    if g in CC:
        return "cell cycle"
    return "other"


def main():
    t0 = time.time()
    src = {n: Source(n) for n in DATASETS}
    res = {"families": FAMILIES, "bands": BANDS, "pairs": {}}
    for a in DATASETS:
        for b in DATASETS:
            if a == b:
                continue
            s, t = src[a], src[b]
            index = {g: i for i, g in enumerate(t.genes)}
            pair = {}
            for lo, hi in BANDS:
                cols = s.order[lo - 1:hi]
                d = s.signs(cols)
                rows = {}
                for fam in FAMILIES:
                    keep = [(c, index[g], sg) for c, g, sg in zip(cols, s.genes[cols], d)
                            if g in index and family(g) == fam]
                    n_pub = int(sum(family(g) == fam for g in s.genes[cols]))
                    row = {"n_published": n_pub, "n_present": len(keep)}
                    if keep:
                        ct = np.array([k[1] for k in keep]); ds = np.array([k[2] for k in keep])
                        tt = np.sign(t.t[ct]); tt[tt == 0] = 1
                        row["agree"] = int((tt == ds).sum())
                        row["rising_in_source"] = int((ds > 0).sum())
                        row["genes"] = [str(g) for g in t.genes[ct]]
                        if len(keep) >= 2:
                            Zt = zscore_within(t.X, ct)
                            row["signed_on_target"] = _auc(t.y, (Zt * ds).mean(1))
                    rows[fam] = row
                pair[f"{lo}-{hi}"] = rows
                print(f"{a} -> {b} {lo}-{hi}: " + "; ".join(
                    f"{f} {r['n_present']}" + (f" agree {r['agree']}" if r.get("agree") is not None else "")
                    + (f" auc {r['signed_on_target']:.2f}" if "signed_on_target" in r else "")
                    for f, r in rows.items()))
            res["pairs"][f"{a} -> {b}"] = pair
    res["seconds"] = round(time.time() - t0, 1)
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=2)
    print("wrote", OUT, res["seconds"], "s")


if __name__ == "__main__":
    main()
