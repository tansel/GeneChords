"""The mechanism triangle on the eleven adagrasib panel lines: adagrasib, trametinib, RMC-6236.

Adagrasib engages KRAS G12C only; RMC-6236 inhibits every RAS mutant in its active state;
trametinib inhibits MEK below RAS. If the adagrasib chord reads MAPK shutdown that only the
G12C lines undergo, then (1) the RMC-6236 chord and the trametinib chord should transfer to
every line with no G12C split, and (2) the adagrasib chord applied to trametinib and RMC-6236
contrasts should score in every line, allele or not. Per drug: within-line AUC per line,
HOP62 reference chord over three fits with signed transfer to the other ten lines, G12C minus
other gap with exact p; then every chord applied to every other drug's contrasts.

Run: ~/miniconda3/envs/tahoe/bin/python tahoe_triangle.py
Out: results/tahoe_mechanism_triangle.json
"""
from __future__ import annotations
import json, sys
import numpy as np
from scipy import sparse
from sklearn.model_selection import train_test_split

sys.path.insert(0, "/media/tansel/PHEAVEN2/GeneChords")
from tahoe_common import OUTD, SEEDS, Chord, exact_perm, load_panel_contrast, log, normalize, balance_platewise  # noqa: E402
from tahoe_adagrasib_wide import build_panel, CDIR as ADIR  # noqa: E402

CDIR = f"{OUTD}/cache/panel_triangle"
OUT = f"{OUTD}/results/tahoe_mechanism_triangle.json"
DRUGS = ["Adagrasib", "Trametinib", "RMC-6236"]
MIN_DRUG = 300
panel, hop62 = build_panel()
genes = np.load(f"{ADIR}/genes.npy", allow_pickle=True).astype(str)
data = {d: {} for d in DRUGS}
for cl, (name, allele) in panel.items():
    X = sparse.load_npz(f"{ADIR}/{cl}_X.npz")
    if X.shape[0] < 100:
        continue
    z = np.load(f"{ADIR}/{cl}_meta.npz", allow_pickle=True); y = z["y"]; plates = z["plates"].astype(str)
    Xb, yb, _ = balance_platewise(normalize(X), y, plates); data["Adagrasib"][name] = (Xb.tocsc(), yb)
    veh = np.where(y == 0)[0]
    for d in DRUGS[1:]:
        try:
            Xb, yb = load_panel_contrast(CDIR, cl, d, veh_X=X[veh], veh_plates=plates[veh])
        except FileNotFoundError:
            log(f"{d} {name}: not cached"); continue
        if yb.sum() < MIN_DRUG:
            log(f"{d} {name}: {int(yb.sum())} drug cells, skipped"); continue
        data[d][name] = (Xb, yb)
    log(f"{name} ({allele}): " + ", ".join(f"{d} {len(data[d][name][1])}" for d in DRUGS if name in data[d]))
g12c = {panel[cl][0]: panel[cl][1] == "G12C" for cl in panel}
ref = panel[hop62][0]
res = {"reference_line": ref, "drugs": DRUGS, "seeds": SEEDS,
       "panel": {panel[cl][0]: panel[cl][1] for cl in panel if panel[cl][0] in data["Adagrasib"]}, "by_drug": {}, "cross": {}}
fits = {}
for d in DRUGS:
    out = {"within_line": {}, "transfer_from_hop62": {}}
    for n, (Xb, yb) in data[d].items():
        ct = []
        for s in SEEDS:
            itr, ite = train_test_split(np.arange(len(yb)), test_size=0.4, stratify=yb, random_state=s)
            ct.append(Chord(Xb[itr], yb[itr]).auc(Xb[ite], yb[ite]))
        out["within_line"][n] = {"g12c": g12c[n], "n_cells": int(len(yb)), "chord_auc_mean": round(float(np.mean(ct)), 4)}
    if ref not in data[d]:
        log(f"{d}: no HOP62 contrast, transfer skipped"); res["by_drug"][d] = out; continue
    Xr, yr = data[d][ref]; others = [n for n in data[d] if n != ref]
    per = {n: [] for n in others}; within = []; fits[d] = []
    for s in SEEDS:
        itr, ite = train_test_split(np.arange(len(yr)), test_size=0.4, stratify=yr, random_state=s)
        ch = Chord(Xr[itr], yr[itr]); fits[d].append(ch); within.append(ch.auc(Xr[ite], yr[ite]))
        for n in others:
            per[n].append(ch.auc(*data[d][n]))
    t = [float(np.mean(per[n])) for n in others]; lab = [g12c[n] for n in others]
    gap, p, nperm = exact_perm(t, lab)
    out["transfer_from_hop62"] = {"within_auc_per_seed": [round(w, 4) for w in within], "members_seed0": [str(genes[c]) for c in fits[d][0].top],
                                  "per_line_signed_mean": {n: round(v, 4) for n, v in zip(others, t)},
                                  "g12c_mean": round(float(np.mean([v for v, l in zip(t, lab) if l])), 4),
                                  "other_mean": round(float(np.mean([v for v, l in zip(t, lab) if not l])), 4),
                                  "gap_g12c_minus_other": gap, "p_one_sided": p, "n_permutations": nperm}
    log(f"{d}: HOP62 within {np.mean(within):.3f}; transfer G12C mean {out['transfer_from_hop62']['g12c_mean']} other "
        f"{out['transfer_from_hop62']['other_mean']} gap {gap} p {p}")
    res["by_drug"][d] = out; json.dump(res, open(OUT, "w"), indent=2)
for d1, chs in fits.items():
    for d2 in DRUGS:
        if d2 == d1:
            continue
        per = {n: round(float(np.mean([ch.auc(*data[d2][n]) for ch in chs])), 4) for n in data[d2]}
        lab = [g12c[n] for n in per]
        gap, p, nperm = exact_perm(list(per.values()), lab)
        res["cross"][f"{d1}_chord_on_{d2}"] = {"per_line_signed_mean": per,
                                              "g12c_mean": round(float(np.mean([v for v, l in zip(per.values(), lab) if l])), 4),
                                              "other_mean": round(float(np.mean([v for v, l in zip(per.values(), lab) if not l])), 4),
                                              "gap_g12c_minus_other": gap, "p_one_sided": p, "n_permutations": nperm}
        r = res["cross"][f"{d1}_chord_on_{d2}"]
        log(f"{d1} chord on {d2}: G12C {r['g12c_mean']} other {r['other_mean']} gap {gap} p {p}")
json.dump(res, open(OUT, "w"), indent=2); log("TRIANGLE COMPLETE")
