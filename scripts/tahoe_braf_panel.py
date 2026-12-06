"""A second binding-gated genotype: BRAF V600E under vemurafenib, dabrafenib and encorafenib.

The first-generation RAF inhibitors bind the V600E monomer and, in BRAF wild-type cells with
active RAS, drive paradoxical MAPK activation. So a chord fitted on a V600E line should
transfer to the other V600E lines and read backwards (below 0.5) or at chance in the wild-type
lines, a sharper prediction than the adagrasib case. Per drug: within-line AUC for every line
(three splits), then every V600E line in turn as the reference with signed transfer to all
other lines over three fits, the V600E minus wild-type gap with its exact permutation p, and
the count of wild-type lines below 0.5. From the primary reference (the V600E line with most
cells) the chord is also applied to the other two drugs' contrasts.

Run: ~/miniconda3/envs/tahoe/bin/python tahoe_braf_panel.py
Out: results/tahoe_braf_v600e_panel.json
"""
from __future__ import annotations
import json, sys
import numpy as np
from sklearn.model_selection import train_test_split

sys.path.insert(0, "/media/tansel/PHEAVEN2/GeneChords")
from tahoe_common import OUTD, SEEDS, Chord, exact_perm, load_panel_contrast, log  # noqa: E402

CDIR = f"{OUTD}/cache/panel_braf"
OUT = f"{OUTD}/results/tahoe_braf_v600e_panel.json"
MIN_DRUG = 300
spec = json.load(open(f"{CDIR}/panel.json"))
ids = spec["ids"]; group = {n: g for g, ns in spec["groups"].items() for n in ns}
drugs = [d for d in spec["drugs"] if d != "DMSO_TF"]
genes = np.load(f"{CDIR}/genes.npy", allow_pickle=True).astype(str)

res = {"panel": {n: {"cellosaurus": ids[n], "braf": group[n]} for n in ids}, "drugs": drugs, "seeds": SEEDS,
       "protocol": "per line, drug against vehicle, plate-balanced; within-line AUC on 60/40 splits; transfer AUC "
                   "signed (drug = 1) from each V600E reference over three reference fits", "by_drug": {}}
data = {}
for d in drugs:
    data[d] = {}
    for n, cl in ids.items():
        try:
            Xb, yb = load_panel_contrast(CDIR, cl, d)
        except FileNotFoundError:
            log(f"{d} {n}: not cached"); continue
        if yb.sum() < MIN_DRUG:
            log(f"{d} {n}: only {int(yb.sum())} drug cells, skipped"); continue
        data[d][n] = (Xb, yb)
        log(f"{d} {n} ({group[n]}): balanced {len(yb)} cells")

for d in drugs:
    lines = list(data[d]); out = {"within_line": {}, "references": {}, "cross_drug": {}}
    for n in lines:
        Xb, yb = data[d][n]; ct, st = [], []
        for s in SEEDS:
            itr, ite = train_test_split(np.arange(len(yb)), test_size=0.4, stratify=yb, random_state=s)
            ch = Chord(Xb[itr], yb[itr]); ct.append(ch.auc(Xb[ite], yb[ite])); st.append(ch.single_auc_on(Xb[ite], yb[ite]))
        out["within_line"][n] = {"braf": group[n], "n_cells": int(len(yb)), "chord_auc_mean": round(float(np.mean(ct)), 4),
                                 "chord_auc_sd": round(float(np.std(ct)), 4), "best_single_auc_mean": round(float(np.mean(st)), 4)}
        log(f"{d} within {n} ({group[n]}): chord {np.mean(ct):.3f} single {np.mean(st):.3f}")
    v600 = [n for n in lines if group[n] == "V600E"]
    primary = max(v600, key=lambda n: data[d][n][1].sum()) if v600 else None
    fits_primary = []
    for ref in v600:
        Xr, yr = data[d][ref]; others = [n for n in lines if n != ref]
        per = {n: [] for n in others}; within = []; members = []
        for s in SEEDS:
            itr, ite = train_test_split(np.arange(len(yr)), test_size=0.4, stratify=yr, random_state=s)
            ch = Chord(Xr[itr], yr[itr]); within.append(ch.auc(Xr[ite], yr[ite]))
            members.append([str(genes[c]) for c in ch.top])
            for n in others:
                per[n].append(ch.auc(*data[d][n]))
            if ref == primary:
                fits_primary.append(ch)
        t = [float(np.mean(per[n])) for n in others]; lab = [group[n] == "V600E" for n in others]
        gap, p, nperm = exact_perm(t, lab)
        wt = [v for v, l in zip(t, lab) if not l]
        out["references"][ref] = {"within_auc_per_seed": [round(w, 4) for w in within],
                                  "transfer_signed_mean": {n: round(v, 4) for n, v in zip(others, t)},
                                  "transfer_signed_per_seed": {n: [round(v, 4) for v in per[n]] for n in others},
                                  "gap_v600e_minus_wt": gap, "p_one_sided": p, "n_permutations": nperm,
                                  "wt_lines_below_half": int(sum(v < 0.5 for v in wt)), "n_wt": len(wt),
                                  "members_seed0": members[0] if members else []}
        log(f"{d} REF {ref}: within {np.mean(within):.3f}; V600E {[round(v,3) for v,l in zip(t,lab) if l]} "
            f"wt {[round(v,3) for v in wt]} gap {gap} p {p}/{nperm}; wt below 0.5: {sum(v < 0.5 for v in wt)}/{len(wt)}")
        res["by_drug"][d] = out; json.dump(res, open(OUT, "w"), indent=2)
    if primary:
        out["primary_reference"] = primary
        for d2 in drugs:
            if d2 == d:
                continue
            per = {}
            for n in data[d2]:
                per[n] = round(float(np.mean([ch.auc(*data[d2][n]) for ch in fits_primary])), 4)
            lab = [group[n] == "V600E" for n in per]
            gap, p, nperm = exact_perm(list(per.values()), lab)
            out["cross_drug"][d2] = {"per_line_signed_mean": per, "gap_v600e_minus_wt": gap, "p_one_sided": p, "n_permutations": nperm}
            log(f"{d} chord ({primary}) on {d2} contrasts: gap {gap} p {p}")
    res["by_drug"][d] = out; json.dump(res, open(OUT, "w"), indent=2)
log("BRAF PANEL COMPLETE")
