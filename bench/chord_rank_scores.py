"""singscore and UCell beside the signed mean, on the ten splits of chord_splits.py (RUN T-B15).

For each dataset, seed and rank band the split, ranking, band membership and directions are
rebuilt exactly as GeneChordDetector builds them (Welch |t| on the training split, genes
detected in at least 5% of training cells), and the scored cells are read six ways: the mean of
signed z-scores with training-split statistics (which must reproduce chord_splits.json), the
unweighted mean of z-scores, singscore with up and down sets given by the training directions,
singscore with every member treated as up, UCell with positive and negative sets, and UCell with
every member positive. The two one-directional readings are what a user gets who passes the set
to those tools without directions. The rank-based scores rank every gene of the matrix within
each cell; singscore follows Foroutan et al. 2018 (mean rank normalised to [-0.5, 0.5], up plus
down), UCell follows Andreatta and Carmona 2021 (Mann-Whitney U with maxRank 1500, positive
minus negative). AUC on the scored cells; the unweighted and one-directional scores take the
better orientation, as in Table 4.

Run: /opt/anaconda3/envs/deepmapper/bin/python bench/chord_rank_scores.py
Out: results/attribution_de/chord_rank_scores.json
"""
from __future__ import annotations
import json, os, sys, time, warnings
import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, os.path.expanduser("~/Dev/deepmapper"))
from pydeepmapper.chords import welch_t, split_by_group, _auc, _auc_oriented  # noqa: E402
import pydeepmapper  # noqa: E402

OUT = "results/attribution_de/chord_rank_scores.json"
SEEDS = list(range(10))
BANDS = ((201, 400), (401, 600), (601, 800))
DETECT, MAXRANK, CHUNK = 0.05, 1500, 400
DATASETS = [("Zheng sorted", "cache/cd4_sanity_input.npz", None),
            ("Hao CITE-seq", "cache/hao_sanity_input.npz", "donor"),
            ("OneK1K", "cache/onek1k_sanity_input.npz", "donor")]


def singscore_part(mean_rank, n, N):
    lo, hi = (n + 1) / 2.0, (2 * N - n + 1) / 2.0
    return (mean_rank - lo) / (hi - lo) - 0.5


def ucell_part(rank_desc_sum, n):
    u = rank_desc_sum - n * (n + 1) / 2.0
    return 1.0 - u / (n * MAXRANK)


def score_sets(X, te, sets, N):
    """Per-cell scores for every set on the cells te. sets: list of (cols, signs, mu, sd)."""
    out = [{"signed": [], "unweighted": [], "singscore": [], "singscore_undirected": [],
            "ucell": [], "ucell_undirected": []} for _ in sets]
    for start in range(0, len(te), CHUNK):
        idx = te[start:start + CHUNK]
        Xc = np.asarray(X[idx], dtype=np.float64)
        r_inc = rankdata(Xc, axis=1)                 # 1 = lowest, ties averaged
        r_desc = np.minimum(N + 1 - r_inc, MAXRANK + 1)
        for k, (cols, d, mu, sd) in enumerate(sets):
            Z = (Xc[:, cols] - mu) / sd
            out[k]["signed"].append((Z * d).mean(1))
            out[k]["unweighted"].append(Z.mean(1))
            up, dn = cols[d > 0], cols[d < 0]
            n_up, n_dn, n = len(up), len(dn), len(cols)
            ss = singscore_part(r_inc[:, up].mean(1), n_up, N) if n_up else 0.0
            if n_dn:
                ss = ss + singscore_part((N + 1 - r_inc[:, dn]).mean(1), n_dn, N)
            out[k]["singscore"].append(ss)
            out[k]["singscore_undirected"].append(singscore_part(r_inc[:, cols].mean(1), n, N))
            uc = ucell_part(r_desc[:, up].sum(1), n_up) if n_up else 0.0
            if n_dn:
                uc = uc - ucell_part(r_desc[:, dn].sum(1), n_dn)
            out[k]["ucell"].append(uc)
            out[k]["ucell_undirected"].append(ucell_part(r_desc[:, cols].sum(1), n))
    return [{m: np.concatenate(v) for m, v in o.items()} for o in out]


def main():
    t0 = time.time()
    cyto = [l.strip() for l in open("data/rev1201/cyto_ribo_hgnc.txt") if l.strip() and not l.startswith("#")]
    occl = [str(g) for g in np.load("results/attribution_de/fig5_dense_panels.npz",
                                    allow_pickle=True)["occlusion__member_genes"]]
    ref = json.load(open("results/attribution_de/chord_splits.json"))
    res = {"pydeepmapper": pydeepmapper.__version__, "seeds": SEEDS, "maxrank_ucell": MAXRANK,
           "reading": __doc__.strip().split("\n\n")[1], "datasets": []}
    for di, (name, path, dk) in enumerate(DATASETS):
        z = np.load(path, allow_pickle=True)
        X, y, genes = z["X"], z["y"].astype(int), np.array([str(g) for g in z["genes"]])
        groups = z[dk] if dk else None
        N = X.shape[1]
        index = {g: i for i, g in enumerate(genes)}
        entry = {"dataset": name, "n_cells": int(len(y)), "n_genes": int(N), "splits": []}
        for s in SEEDS:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                tr, te, how = split_by_group(y, groups, 0.4, s)
            Xtr, ytr, yte = X[tr], y[tr], y[te]
            eligible = np.where((Xtr > 0).mean(0) >= DETECT)[0]
            t = welch_t(Xtr, ytr)
            order = eligible[np.argsort(-np.abs(t[eligible]), kind="stable")]
            sets, names = [], []
            for lo, hi in BANDS:
                cols = order[lo - 1:hi]
                names.append(f"{lo}-{hi}"); sets.append(cols)
            names.append("cytoplasmic_ribosomal_89"); sets.append(np.array([index[g] for g in cyto if g in index]))
            if name.startswith("Zheng"):
                names.append("occlusion_60"); sets.append(np.array([index[g] for g in occl if g in index]))
            prepared = []
            for cols in sets:
                d = np.sign(t[cols]); d[d == 0] = 1
                sub = np.asarray(Xtr[:, cols], dtype=np.float64)
                sd = sub.std(0); sd[sd == 0] = 1.0
                prepared.append((cols, d, sub.mean(0), sd))
            scores = score_sets(X, te, prepared, N)
            rec = {"seed": s, "split_on": how, "n_test": int(len(te)), "sets": []}
            refrec = ref["datasets"][di]["splits"][s]
            for nm, (cols, d, _, _), sc in zip(names, prepared, scores):
                row = {"set": nm, "n": int(len(cols)), "minority_fraction": round(float(min((d > 0).mean(), (d < 0).mean())), 4),
                       "signed": _auc(yte, sc["signed"]), "unweighted": _auc_oriented(yte, sc["unweighted"]),
                       "singscore": _auc(yte, sc["singscore"]), "singscore_undirected": _auc_oriented(yte, sc["singscore_undirected"]),
                       "ucell": _auc(yte, sc["ucell"]), "ucell_undirected": _auc_oriented(yte, sc["ucell_undirected"])}
                if "-" in nm:
                    ref_signed = [b for b in refrec["bands_null_all"] if b["rank_band"] == nm][0]["signed"]
                else:
                    ref_signed = refrec["named_sets"][nm]["signed"]
                row["signed_in_chord_splits"] = ref_signed
                assert abs(row["signed"] - ref_signed) < 5e-4, (name, s, nm, row["signed"], ref_signed)
                row = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}
                rec["sets"].append(row)
            entry["splits"].append(rec)
            print(f"{name} seed {s}: " + " | ".join(
                f"{r['set']} signed {r['signed']:.3f} ss {r['singscore']:.3f}/{r['singscore_undirected']:.3f} "
                f"uc {r['ucell']:.3f}/{r['ucell_undirected']:.3f}" for r in rec["sets"]), flush=True)
        res["datasets"].append(entry)
    res["seconds"] = round(time.time() - t0, 1)
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=2)
    print("wrote", OUT, res["seconds"], "s")


if __name__ == "__main__":
    main()
