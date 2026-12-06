"""C-C1: the allele controls for the adagrasib G12C transfer (Section 2.5).

Table 4 rests on one reference line (HOP62, G12C, lung) and one drug. Two readings fit it: the
chord reads KRAS G12C engagement, or it reads similarity to HOP62, and the within-line AUC
tracks the transfer at r = 0.94 so the two are one observation. The controls that separate them:

Stage A, from the cached adagrasib cells (minutes): every panel line in turn as the reference.
  For each of the 11 lines, three 60/40 splits, top-60 chord fitted on the training 60%, applied
  with its sign kept to every other line's balanced adagrasib-against-vehicle contrast. Per
  reference: the G12C minus non-G12C gap of the seed-averaged signed transfer AUC with its exact
  permutation p over the scored lines, and the same test inside the lung lines only (HOP62,
  NCI-H2030, NCI-H1792, NCI-H23 against NCI-H460 and A549), which is the MIA PaCa-2 within-lung
  test of the run list when the reference is pancreatic. A non-G12C reference that still
  separates the G12C lines would say the split is not the reference's own allele; a G12C
  reference that separates them inside lung says tissue does not carry it.

Stage B, one scan of the atlas (hours): a chord for an unrelated drug fitted on HOP62.
  CONTROL_DRUG cells of HOP62 are extracted (default Dexamethasone, 7,541 cells; glucocorticoid
  receptor agonist, nothing to do with MAPK), contrasted against HOP62's vehicle cells already
  in the adagrasib cache, fitted on three splits, and applied with its sign kept to every panel
  line's adagrasib contrast. If this chord also puts the G12C lines above the others, the
  Table 4 split tracks HOP62 similarity, not the allele. The per-line values are also
  correlated with the adagrasib chord's own transfer means from tahoe_adagrasib_signed.json.

Run: ~/miniconda3/envs/tahoe/bin/python tahoe_allele_controls.py [CONTROL_DRUG]
Out: results/tahoe_allele_controls.json (written after every reference, so a failure in
     stage B leaves stage A on disk); cache/allele_controls/
"""
from __future__ import annotations
import itertools, json, os, sys, time
import numpy as np
import pandas as pd
import pyarrow.dataset as pds
import pyarrow.compute as pc
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/media/tansel/PHEAVEN2/GeneChords")
from tahoe_adagrasib_wide import (build_panel, normalize, balance_platewise, mass_auc,  # noqa: E402
                                  CDIR, OUTD, ROOT, TOPK, SEEDS, CTRL)

CONTROL_DRUG = sys.argv[1] if len(sys.argv) > 1 else "Dexamethasone"
ACDIR = f"{OUTD}/cache/allele_controls"
OUT = f"{OUTD}/results/tahoe_allele_controls.json"
CAP = 10000
os.makedirs(ACDIR, exist_ok=True)
t0 = time.time()


def log(m):
    print(f"[{time.time()-t0:7.0f}s] {m}", flush=True)


def fit_chord(Xtr, ytr):
    top = np.argsort(mass_auc(Xtr, ytr))[::-1][:TOPK]
    Xtr_d = np.asarray(Xtr[:, top].todense())
    sc = StandardScaler().fit(Xtr_d)
    clf = LogisticRegression(max_iter=3000, C=1.0).fit(sc.transform(Xtr_d), ytr)
    return top, sc, clf


def apply_signed(top, sc, clf, Xo, yo):
    return float(roc_auc_score(yo, clf.decision_function(sc.transform(np.asarray(Xo[:, top].todense())))))


def exact_perm(values, is_g12c):
    """gap = mean(G12C) - mean(other); one-sided exact p over every relabelling of the same size."""
    v = np.asarray(values, float); lab = np.asarray(is_g12c, bool)
    k, n = int(lab.sum()), len(lab)
    if k == 0 or k == n:
        return None, None, 0
    obs = float(v[lab].mean() - v[~lab].mean())
    stats = [v[list(c)].mean() - np.delete(v, list(c)).mean() for c in itertools.combinations(range(n), k)]
    return round(obs, 4), round(float(np.mean([s >= obs - 1e-12 for s in stats])), 4), len(stats)


def allele_tests(names, t, panel_by_name, organ_by_name):
    lab = [panel_by_name[n] == "G12C" for n in names]
    gap, p, nperm = exact_perm(t, lab)
    lung = [i for i, n in enumerate(names) if organ_by_name.get(n) == "Lung"]
    lgap, lp, lnperm = exact_perm([t[i] for i in lung], [lab[i] for i in lung]) if lung else (None, None, 0)
    return {"scored_lines": names, "g12c": lab, "transfer_signed_mean_over_seeds": [round(float(x), 4) for x in t],
            "gap_g12c_minus_non": gap, "p_one_sided": p, "n_permutations": nperm,
            "within_lung": {"scored_lines": [names[i] for i in lung], "gap_g12c_minus_non": lgap,
                            "p_one_sided": lp, "n_permutations": lnperm}}


def extract_control_drug(cl, drug):
    """One scan: CONTROL_DRUG cells of one line, reservoir-capped, same column space as the adagrasib cache."""
    xp, mp = f"{ACDIR}/{cl}_{drug}_X.npz", f"{ACDIR}/{cl}_{drug}_meta.npz"
    if os.path.exists(mp):
        return xp, mp
    gm = pd.read_parquet(f"{ROOT}/metadata/gene_metadata.parquet")
    tok2col = {int(t): i for i, t in enumerate(gm.token_id)}
    assert len(tok2col) == len(np.load(f"{CDIR}/genes.npy", allow_pickle=True)), "gene space differs from the adagrasib cache"
    d = pds.dataset(f"{ROOT}/data", format="parquet")
    filt = (pc.field("cell_line_id") == cl) & (pc.field("drug") == drug)
    rng = np.random.default_rng(0)
    rows, seen = [], 0
    for bi, batch in enumerate(d.to_batches(columns=["genes", "expressions", "plate"], filter=filt)):
        if batch.num_rows == 0:
            continue
        for g, e, p in zip(batch.column("genes").to_pylist(), batch.column("expressions").to_pylist(),
                           batch.column("plate").to_pylist()):
            seen += 1
            cc = np.array([tok2col[t] for t in g if t in tok2col], dtype=np.int32)
            vv = np.array([v for t, v in zip(g, e) if t in tok2col], dtype=np.float32)
            if len(rows) < CAP:
                rows.append((cc, vv, p))
            else:
                j = rng.integers(0, seen)
                if j < CAP:
                    rows[j] = (cc, vv, p)
        if bi % 4000 == 0:
            log(f"scan batch {bi}: {seen} {drug} cells of {cl} seen")
    if not rows:
        raise SystemExit(f"no {drug} cells for {cl}: check the drug spelling against candidate_contrasts.csv")
    ri, rj, rv, plates = [], [], [], []
    for n, (cc, vv, p) in enumerate(rows):
        ri.extend([n] * len(cc)); rj.extend(cc.tolist()); rv.extend(vv.tolist()); plates.append(p)
    X = sparse.csr_matrix((rv, (ri, rj)), shape=(len(rows), len(tok2col)), dtype=np.float32)
    sparse.save_npz(xp, X)
    np.savez(mp, plates=np.array(plates), seen=seen)
    log(f"cached {len(rows)} of {seen} {drug} cells of {cl}")
    return xp, mp


def main():
    panel, hop62 = build_panel()
    organ = pd.read_csv(f"{OUTD}/candidate_contrasts.csv").drop_duplicates("cell_line").set_index("cell_line").Organ.to_dict()
    organ_by_name = {panel[cl][0]: organ.get(cl) for cl in panel}
    panel_by_name = {panel[cl][0]: panel[cl][1] for cl in panel}
    genes = np.load(f"{CDIR}/genes.npy", allow_pickle=True).astype(str)
    data = {}
    for cl in panel:
        z = np.load(f"{CDIR}/{cl}_meta.npz", allow_pickle=True)
        X = sparse.load_npz(f"{CDIR}/{cl}_X.npz")
        if X.shape[0] < 100:
            log(f"skip {panel[cl][0]}: {X.shape[0]} cells cached"); continue
        Xb, yb = balance_platewise(normalize(X), z["y"], z["plates"])
        data[cl] = (Xb.tocsc(), yb)
        log(f"{panel[cl][0]} ({panel[cl][1]}, {organ_by_name[panel[cl][0]]}): balanced {len(yb)} cells")
    res = {"drug": "Adagrasib", "control": CTRL, "topK": TOPK, "seeds": SEEDS,
           "panel": {panel[cl][0]: {"cellosaurus": cl, "kras": panel[cl][1], "organ": organ_by_name[panel[cl][0]],
                                    "n_balanced": int(len(data[cl][1]))} for cl in data},
           "protocol": "as tahoe_adagrasib_signed.py: reference balanced plate-wise (seed 0), 60/40 stratified "
                       "split per seed, top-60 by folded train AUC, L2 logistic regression on standardised members, "
                       "transfer AUC signed (drug = 1) on the whole balanced target line",
           "stage_a_reference_rotation": {}, "stage_b_unrelated_drug_chord": None}

    # Stage A: every line as the reference
    for ref in data:
        Xr, yr = data[ref]
        others = [cl for cl in data if cl != ref]
        per_seed, within = {panel[cl][0]: [] for cl in others}, []
        for s in SEEDS:
            itr, ite = train_test_split(np.arange(len(yr)), test_size=0.4, stratify=yr, random_state=s)
            top, sc, clf = fit_chord(Xr[itr], yr[itr])
            within.append(apply_signed(top, sc, clf, Xr[ite], yr[ite]))
            for cl in others:
                per_seed[panel[cl][0]].append(apply_signed(top, sc, clf, *data[cl]))
        names = [panel[cl][0] for cl in others]
        t = [np.mean(per_seed[n]) for n in names]
        entry = {"kras": panel[ref][1], "organ": organ_by_name[panel[ref][0]],
                 "reference_within_auc_per_seed": [round(w, 4) for w in within],
                 "per_line_signed_per_seed": {n: [round(v, 4) for v in per_seed[n]] for n in names},
                 "allele_test": allele_tests(names, t, panel_by_name, organ_by_name)}
        res["stage_a_reference_rotation"][panel[ref][0]] = entry
        a = entry["allele_test"]
        log(f"REF {panel[ref][0]} ({panel[ref][1]}, {entry['organ']}): within {np.mean(within):.3f}; gap {a['gap_g12c_minus_non']} "
            f"p {a['p_one_sided']} /{a['n_permutations']}; lung gap {a['within_lung']['gap_g12c_minus_non']} p {a['within_lung']['p_one_sided']}")
        json.dump(res, open(OUT, "w"), indent=2)
    g12c_refs = [n for n, e in res["stage_a_reference_rotation"].items() if e["kras"] == "G12C"]
    non_refs = [n for n, e in res["stage_a_reference_rotation"].items() if e["kras"] != "G12C"]
    res["stage_a_summary"] = {
        "g12c_references": {n: (res["stage_a_reference_rotation"][n]["allele_test"]["gap_g12c_minus_non"],
                                res["stage_a_reference_rotation"][n]["allele_test"]["p_one_sided"]) for n in g12c_refs},
        "non_g12c_references": {n: (res["stage_a_reference_rotation"][n]["allele_test"]["gap_g12c_minus_non"],
                                    res["stage_a_reference_rotation"][n]["allele_test"]["p_one_sided"]) for n in non_refs},
        "reading": "G12C references should all separate the G12C lines (gap > 0, small p) and non-G12C references "
                   "should not; the within-lung entries test the split with tissue held fixed"}
    json.dump(res, open(OUT, "w"), indent=2)
    log("STAGE A COMPLETE")

    # Stage B: an unrelated drug's chord fitted on HOP62
    xp, mp = extract_control_drug(hop62, CONTROL_DRUG)
    Xd = sparse.load_npz(xp); pd_ = np.load(mp, allow_pickle=True)["plates"].astype(str)
    za = np.load(f"{CDIR}/{hop62}_meta.npz", allow_pickle=True)
    Xa = sparse.load_npz(f"{CDIR}/{hop62}_X.npz")
    veh = np.where(za["y"] == 0)[0]
    X = sparse.vstack([Xa[veh], Xd]).tocsr()
    y = np.r_[np.zeros(len(veh), np.int8), np.ones(Xd.shape[0], np.int8)]
    plates = np.concatenate([za["plates"].astype(str)[veh], pd_])
    Xb, yb = balance_platewise(normalize(X), y, plates); Xb = Xb.tocsc()
    log(f"HOP62 {CONTROL_DRUG} against vehicle: balanced {len(yb)} cells, {int(yb.sum())} drug")
    others = [cl for cl in data if cl != hop62]
    per_seed, within, members = {panel[cl][0]: [] for cl in data}, [], {}
    for s in SEEDS:
        itr, ite = train_test_split(np.arange(len(yb)), test_size=0.4, stratify=yb, random_state=s)
        top, sc, clf = fit_chord(Xb[itr], yb[itr])
        within.append(apply_signed(top, sc, clf, Xb[ite], yb[ite]))
        members[f"seed_{s}"] = [str(genes[c]) for c in top]
        for cl in data:  # HOP62's own adagrasib contrast included, scored separately below
            per_seed[panel[cl][0]].append(apply_signed(top, sc, clf, *data[cl]))
        log(f"{CONTROL_DRUG} chord seed {s}: within {within[-1]:.3f}; on adagrasib contrasts "
            + ", ".join(f"{panel[cl][0]} {per_seed[panel[cl][0]][-1]:.3f}" for cl in data))
    names = [panel[cl][0] for cl in others]
    t = [np.mean(per_seed[n]) for n in names]
    stage_b = {"control_drug": CONTROL_DRUG, "reference_line": panel[hop62][0],
               "n_control_drug_cells_cached": int(Xd.shape[0]), "n_balanced": int(len(yb)),
               "reference_within_auc_per_seed": [round(w, 4) for w in within], "members": members,
               "on_hop62_adagrasib_contrast_per_seed": [round(v, 4) for v in per_seed[panel[hop62][0]]],
               "per_line_signed_per_seed": {n: [round(v, 4) for v in per_seed[n]] for n in names},
               "allele_test": allele_tests(names, t, panel_by_name, organ_by_name)}
    sig = f"{OUTD}/results/tahoe_adagrasib_signed.json"
    if os.path.exists(sig):
        at = json.load(open(sig))["allele_test"]
        ada = dict(zip(at["scored_lines"], at["transfer_mean_over_seeds"]))
        common = [n for n in names if n in ada]
        r = float(np.corrcoef([ada[n] for n in common], [t[names.index(n)] for n in common])[0, 1])
        stage_b["pearson_r_against_adagrasib_chord_transfer"] = round(r, 4)
    res["stage_b_unrelated_drug_chord"] = stage_b
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(OUT, "w"), indent=2)
    a = stage_b["allele_test"]
    log(f"STAGE B: {CONTROL_DRUG} chord from HOP62 on the adagrasib contrasts: gap {a['gap_g12c_minus_non']} p {a['p_one_sided']}; "
        f"r against the adagrasib chord {stage_b.get('pearson_r_against_adagrasib_chord_transfer')}")
    log("ALLELE CONTROLS COMPLETE")


if __name__ == "__main__":
    main()
