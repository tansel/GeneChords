"""Lineage-matched patient-tissue test of a MAPK-output chord.

The glucocorticoid test failed across a lineage gap we could not avoid
(Tahoe has no haematopoietic lines). This is the fair version:

  FIT    Tahoe BRAF-V600E melanoma lines (C32, RPMI-7951) treated with
         dabrafenib and trametinib vs plate-matched DMSO
  TEST   GSE61992 - melanoma patients on dabrafenib + trametinib, with
         Pre / EDT (early during treatment) / Prog biopsies
  TEST2  GSE50509 - melanoma patients on BRAF inhibitors, Pre / Prog only

Same lineage, same drugs, same pathway. Two-sided prediction, declared
before looking:

  A  Pre -> EDT   the chord score FALLS (target engaged, MAPK output down)
  B  Pre -> Prog  the score does NOT fall, or recovers, because early
                  resistance is dominated by MAPK reactivation - which is
                  the finding GSE61992 was published for. A chord that
                  falls at EDT and recovers at Prog is reading pathway
                  activity, not "time on drug".

  POSITIVE   DUSP6 and SPRY4 must show the same pattern; they are the
             field's own MAPK-output markers.
  NEGATIVE   random chord and the bortezomib proteostasis chord: flat.

Caveat to carry into any write-up: GSE61992 has only 3 EDT samples. This is
a directional test, not a powered one.

Run: ~/miniconda3/envs/dmcmp/bin/python tahoe_melanoma_validation.py
Out: results/tahoe_melanoma_validation.json
"""
from __future__ import annotations
import gzip, json, os, time, urllib.request
import numpy as np
import pandas as pd
import pyarrow.dataset as pds
import pyarrow.compute as pc
from scipy import sparse, stats
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

ROOT = "/media/tansel/PHEAVEN2/Tahoe-100M"
OUTD = "/media/tansel/PHEAVEN2/GeneChords"
GEO = "/media/tansel/PHEAVEN2/GEO"
CDIR = f"{OUTD}/cache/melanoma_mapki"
LINES = ["C32", "RPMI-7951"]
DRUGS = ["Dabrafenib", "Trametinib"]
CTRL = "DMSO_TF"
CAP = 8000
TOPK = 60
SERIES = {"GSE61992": "GSE61nnn", "GSE50509": "GSE50nnn"}
PLATFORM = "GPL10558"
t0 = time.time()
os.makedirs(CDIR, exist_ok=True)


def log(m):
    print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)


def normalize(X):
    c = np.asarray(X.sum(axis=1)).ravel(); c[c == 0] = 1
    Xn = sparse.diags(1e4 / c) @ X
    Xn.data = np.log1p(Xn.data)
    return Xn.tocsr()


def mass_auc(Xtr, ytr):
    n1 = int(ytr.sum()); n0 = len(ytr) - n1
    a = np.zeros(Xtr.shape[1])
    for lo in range(0, Xtr.shape[1], 3000):
        b = np.asarray(Xtr[:, lo:lo + 3000].todense())
        r = np.apply_along_axis(rankdata, 0, b)
        u = r[ytr == 1].sum(axis=0) - n1 * (n1 + 1) / 2
        a[lo:lo + 3000] = np.maximum(u / (n1 * n0), 1 - u / (n1 * n0))
    return a


def extract():
    cl = pd.read_parquet(f"{ROOT}/metadata/cell_line_metadata.parquet").drop_duplicates("Cell_ID_Cellosaur")
    ids = cl[cl.cell_name.isin(LINES)].Cell_ID_Cellosaur.tolist()
    log(f"melanoma lines: {dict(zip(LINES, ids))}")
    gm = pd.read_parquet(f"{ROOT}/metadata/gene_metadata.parquet")
    tok2col = {int(t): i for i, t in enumerate(gm.token_id)}
    np.save(f"{CDIR}/genes.npy", gm.gene_symbol.to_numpy())
    d = pds.dataset(f"{ROOT}/data", format="parquet")
    filt = pc.field("cell_line_id").isin(ids) & pc.field("drug").isin(DRUGS + [CTRL])
    rng = np.random.default_rng(0)
    rows, seen = {}, {}
    for bi, b in enumerate(d.to_batches(columns=["genes", "expressions", "drug", "plate",
                                                 "cell_line_id"], filter=filt)):
        if b.num_rows == 0:
            continue
        for g, e, dr, p, c in zip(b.column("genes").to_pylist(), b.column("expressions").to_pylist(),
                                  b.column("drug").to_pylist(), b.column("plate").to_pylist(),
                                  b.column("cell_line_id").to_pylist()):
            key = (c, dr == CTRL)
            seen[key] = seen.get(key, 0) + 1
            lst = rows.setdefault(key, [])
            # reservoir sample: taking the first CAP cells in file order drew all
            # controls from plates 4-6 while treated cells sat on 1,2,10-12, which
            # left plate matching with no overlap at all.
            slot = None
            if len(lst) >= CAP:
                j = rng.integers(0, seen[key])
                if j >= CAP:
                    continue
                slot = int(j)
            cc = np.array([tok2col[t] for t in g if t in tok2col], dtype=np.int32)
            vv = np.array([v for t, v in zip(g, e) if t in tok2col], dtype=np.float32)
            if slot is None:
                lst.append((cc, vv, p))
            else:
                lst[slot] = (cc, vv, p)
        if bi % 4000 == 0:
            log(f"batch {bi}: {sum(len(v) for v in rows.values())} cells kept")
    ng = len(gm)
    ri, rj, rv, y, plates = [], [], [], [], []
    n = 0
    for (c, is_ctrl), lst in rows.items():
        for cc, vv, p in lst:
            ri.extend([n] * len(cc)); rj.extend(cc.tolist()); rv.extend(vv.tolist())
            y.append(0 if is_ctrl else 1); plates.append(p); n += 1
    X = sparse.csr_matrix((rv, (ri, rj)), shape=(n, ng), dtype=np.float32)
    sparse.save_npz(f"{CDIR}/X.npz", X)
    np.savez(f"{CDIR}/meta.npz", y=np.array(y, dtype=np.int8), plates=np.array(plates))
    log(f"cached {n} melanoma cells ({int(np.sum(y))} MAPKi-treated)")


def fit_chord(randomise=False):
    genes = np.load(f"{CDIR}/genes.npy", allow_pickle=True).astype(str)
    z = np.load(f"{CDIR}/meta.npz", allow_pickle=True)
    X = sparse.load_npz(f"{CDIR}/X.npz")
    y, plates = z["y"], z["plates"]
    rng = np.random.default_rng(0)
    pos = np.where(y == 1)[0]
    keep = [pos]
    for p in np.unique(plates[pos]):
        cand = np.where((y == 0) & (plates == p))[0]
        if len(cand):
            keep.append(rng.choice(cand, min(int((plates[pos] == p).sum()), len(cand)), replace=False))
    sel = rng.permutation(np.concatenate(keep))
    Xb, yb = normalize(X[sel]), y[sel]
    if len(np.unique(yb)) < 2:
        raise SystemExit("ABORT: plate-matched selection produced one class only. "
                         f"treated plates={sorted(set(plates[y==1]))} "
                         f"control plates={sorted(set(plates[y==0]))}")
    allowed = ~np.char.startswith(genes, "MT-")
    itr, _ = train_test_split(np.arange(len(yb)), test_size=0.4, stratify=yb, random_state=0)
    Xtr, ytr = Xb[itr], yb[itr]
    if randomise:
        det = np.asarray((Xb > 0).mean(axis=0)).ravel()
        cols = rng.choice(np.where((det >= 0.01) & allowed)[0], TOPK, replace=False)
    else:
        ok = np.where(allowed)[0]
        cols = ok[np.argsort(mass_auc(Xtr, ytr)[ok])[::-1][:TOPK]]
    a = np.asarray(Xtr[:, cols].todense())
    sc = StandardScaler().fit(a)
    clf = LogisticRegression(max_iter=3000, C=1.0).fit(sc.transform(a), ytr)
    return {str(genes[c]): float(w) for c, w in zip(cols, clf.coef_[0])}


def load_platform():
    path = f"{GEO}/{PLATFORM}.annot.gz"
    if not os.path.exists(path):
        num = PLATFORM[3:]
        urllib.request.urlretrieve(
            f"https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL{num[:-3]}nnn/{PLATFORM}/annot/{PLATFORM}.annot.gz",
            path)
    p2s, in_table, header, gi = {}, False, None, None
    with gzip.open(path, "rt", encoding="latin-1") as fh:
        for line in fh:
            s = line.rstrip("\n")
            if not in_table:
                if s.lower().startswith("!platform_table_begin"):
                    in_table = True
                continue
            if s.lower().startswith("!platform_table_end"):
                break
            parts = s.split("\t")
            if header is None:
                header = parts
                gi = next((i for i, h in enumerate(parts) if "symbol" in h.strip('"').lower()), None)
                if gi is None:
                    raise SystemExit(f"no symbol column: {parts[:6]}")
                continue
            if len(parts) > gi and parts[gi].strip():
                p2s[parts[0].strip()] = parts[gi].split("///")[0].strip()
    log(f"{PLATFORM}: {len(p2s)} probes mapped")
    return p2s


def load_series(gse, bucket):
    path = f"{GEO}/{gse}_series_matrix.txt.gz"
    if not os.path.exists(path):
        urllib.request.urlretrieve(
            f"https://ftp.ncbi.nlm.nih.gov/geo/series/{bucket}/{gse}/matrix/{gse}_series_matrix.txt.gz",
            path)
    titles, probes, rows, in_table = None, [], [], False
    with gzip.open(path, "rt", encoding="latin-1") as fh:
        for line in fh:
            if line.startswith("!Sample_title"):
                titles = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!series_matrix_table_begin"):
                in_table = True; continue
            elif line.startswith("!series_matrix_table_end"):
                break
            elif in_table:
                parts = line.rstrip("\n").split("\t")
                if parts[0] == '"ID_REF"':
                    continue
                probes.append(parts[0].strip('"'))
                rows.append([np.nan if v in ("", "null", "NA") else float(v) for v in parts[1:]])
    return titles, probes, np.array(rows, dtype=np.float32)


def main():
    if not os.path.exists(f"{CDIR}/meta.npz"):
        extract()
    chords = {"mapki_chord": fit_chord(), "random_chord": fit_chord(randomise=True)}
    bor = f"{OUTD}/cache/gse73578_chords.json"
    if os.path.exists(bor):
        chords["bortezomib_chord"] = json.load(open(bor))["bor"]
    log(f"chords ready: {[f'{k}:{len(v)}' for k, v in chords.items()]}")
    top = sorted(chords["mapki_chord"].items(), key=lambda kv: -abs(kv[1]))[:12]
    log(f"MAPKi chord top members: {[g for g, _ in top]}")

    p2s = load_platform()
    res = {"fit": "Tahoe C32 + RPMI-7951 (BRAF V600E melanoma), dabrafenib/trametinib vs DMSO",
           "predictions": {"A": "chord FALLS Pre -> EDT", "B": "chord recovers Pre -> Prog"},
           "cohorts": {}}
    for gse, bucket in SERIES.items():
        titles, probes, M = load_series(gse, bucket)
        if M.size == 0:
            log(f"{gse}: no matrix values, skipped"); continue
        Z = (M - np.nanmean(M, axis=1, keepdims=True)) / (np.nanstd(M, axis=1, keepdims=True) + 1e-9)
        order = np.argsort(-np.nanmean(M, axis=1))
        grow, seen = {}, set()
        for i in order:
            s = p2s.get(probes[i])
            if s and s not in seen:
                seen.add(s); grow[s] = i
        pat, stage = [], []
        for t in titles:
            low = t.lower()
            pid = low.split("pre")[0].split("prog")[0].split("edt")[0].strip(" -,")
            pat.append(pid)
            stage.append("EDT" if "edt" in low or "early" in low
                         else ("Prog" if "prog" in low or "dp" in low or "relapse" in low
                               else ("Pre" if "pre" in low or "baseline" in low or "untreated" in low
                                     else "other")))
        pat, stage = np.array(pat), np.array(stage)
        log(f"{gse}: {M.shape[1]} samples | stages {dict(zip(*np.unique(stage, return_counts=True)))}")
        entry = {"n_samples": int(M.shape[1]),
                 "stages": {k: int(v) for k, v in zip(*np.unique(stage, return_counts=True))},
                 "tests": {}}

        def delta(sc, a, b):
            ds = []
            for p in sorted(set(pat)):
                ia = np.where((pat == p) & (stage == a))[0]
                ib = np.where((pat == p) & (stage == b))[0]
                if len(ia) and len(ib):
                    ds.append(float(np.mean(sc[ib]) - np.mean(sc[ia])))
            if not ds:
                return None
            ds = np.array(ds)
            w = stats.wilcoxon(ds) if len(ds) > 5 else None
            return {"n_pairs": len(ds), "mean_delta": round(float(ds.mean()), 4),
                    "frac_falling": round(float((ds < 0).mean()), 3),
                    "wilcoxon_p": (round(float(w.pvalue), 5) if w else None)}

        def score(chord):
            s = np.zeros(M.shape[1]); found = 0
            for g, w in chord.items():
                i = grow.get(g) or grow.get(g.upper())
                if i is not None:
                    s += w * np.nan_to_num(Z[i]); found += 1
            return s, found

        for label, chord in chords.items():
            s, found = score(chord)
            if found < 0.3 * len(chord):
                entry["tests"][label] = {"ABORT": f"only {found}/{len(chord)} genes mapped"}
                log(f"{gse} {label}: ABORT {found}/{len(chord)} genes mapped"); continue
            entry["tests"][label] = {"genes_found": f"{found}/{len(chord)}",
                                     "Pre_to_EDT": delta(s, "Pre", "EDT"),
                                     "Pre_to_Prog": delta(s, "Pre", "Prog")}
            log(f"{gse} {label} ({found}/{len(chord)}): "
                f"Pre->EDT {entry['tests'][label]['Pre_to_EDT']} | "
                f"Pre->Prog {entry['tests'][label]['Pre_to_Prog']}")
        for g in ["DUSP6", "SPRY4", "SPRY2", "ETV4", "EGR1"]:
            i = grow.get(g)
            if i is None:
                continue
            entry["tests"][f"marker_{g}"] = {"Pre_to_EDT": delta(np.nan_to_num(Z[i]), "Pre", "EDT"),
                                             "Pre_to_Prog": delta(np.nan_to_num(Z[i]), "Pre", "Prog")}
            log(f"{gse} marker {g}: {entry['tests'][f'marker_{g}']}")
        res["cohorts"][gse] = entry
    json.dump(res, open(f"{OUTD}/results/tahoe_melanoma_validation.json", "w"), indent=2)
    log("MELANOMA VALIDATION COMPLETE")


if __name__ == "__main__":
    main()
