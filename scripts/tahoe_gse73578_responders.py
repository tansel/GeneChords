"""Does anything here predict CLINICAL response, not just drug exposure?

GSE73578 labels each patient 'prednisone poor responder' TRUE/FALSE, the
day-8 blast-count stratifier used to assign treatment risk. That allows a
harder question than the exposure test: does the size of the early
transcriptional response predict who benefits?

Three quantities per patient, each compared between responders and poor
responders:
  baseline    score at 0h            -> a PREDICTIVE biomarker question
  delta       0h to 6/24h            -> a PHARMACODYNAMIC question
  markers     FKBP5, TSC22D3, DDIT4  -> the established GR readouts

Prior from the literature, recorded before running: the original analysis of
this cohort reported that GC-regulated cell-cycle and apoptosis genes did
NOT correlate well with the reduction in peripheral blasts. So a null here
would REPLICATE the published result rather than contradict it, and a
positive would be the surprise.

Run: ~/miniconda3/envs/tahoe/bin/python tahoe_gse73578_responders.py
Out: results/tahoe_gse73578_responders.json
"""
from __future__ import annotations
import gzip, json, os, time
import numpy as np
from scipy import stats

OUTD = "/media/tansel/PHEAVEN2/GeneChords"
GEO = "/media/tansel/PHEAVEN2/GEO"
MATRIX = f"{GEO}/GSE73578_series_matrix.txt.gz"
ANNOT = f"{GEO}/GPL570.annot.gz"
CHORDS = f"{OUTD}/cache/gse73578_chords.json"
t0 = time.time()


def log(m):
    print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)


def main():
    chords = json.load(open(CHORDS))
    p2s, in_table, header, gi = {}, False, None, None
    with gzip.open(ANNOT, "rt", encoding="latin-1") as fh:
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
                gi = next(i for i, h in enumerate(parts) if "symbol" in h.strip('"').lower())
                continue
            if len(parts) > gi and parts[gi].strip():
                p2s[parts[0].strip()] = parts[gi].split("///")[0].strip()

    titles, probes, rows, in_tab = None, [], [], False
    chars = []
    with gzip.open(MATRIX, "rt", encoding="latin-1") as fh:
        for line in fh:
            if line.startswith("!Sample_title"):
                titles = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1"):
                chars.append([x.strip('"') for x in line.rstrip("\n").split("\t")[1:]])
            elif line.startswith("!series_matrix_table_begin"):
                in_tab = True; continue
            elif line.startswith("!series_matrix_table_end"):
                break
            elif in_tab:
                parts = line.rstrip("\n").split("\t")
                if parts[0] == '"ID_REF"':
                    continue
                probes.append(parts[0].strip('"'))
                rows.append([np.nan if v in ("", "null", "NA") else float(v) for v in parts[1:]])
    M = np.array(rows, dtype=np.float32)

    n = M.shape[1]
    poor = np.array([None] * n, dtype=object)
    for row in chars:                      # the field's row position varies per sample
        for j, v in enumerate(row):
            if v.lower().startswith("prednisone poor responder:"):
                poor[j] = v.split(":", 1)[1].strip().upper() == "TRUE"
    patient, hour = [], []
    for t in titles:
        pid, _, hh = t.partition(",")
        patient.append(pid.strip())
        try:
            hour.append(float(hh.strip().lower().replace("h", "")))
        except ValueError:
            hour.append(np.nan)
    patient, hour = np.array(patient), np.array(hour)

    pstatus = {}
    for p in set(patient):
        vals = [poor[j] for j in np.where(patient == p)[0] if poor[j] is not None]
        if vals:
            pstatus[p] = bool(vals[0])
    npoor = sum(pstatus.values()); ngood = len(pstatus) - npoor
    log(f"{len(pstatus)} patients labelled: {npoor} poor responders, {ngood} good responders")

    Z = (M - np.nanmean(M, axis=1, keepdims=True)) / (np.nanstd(M, axis=1, keepdims=True) + 1e-9)
    order = np.argsort(-np.nanmean(M, axis=1))
    grow, seen = {}, set()
    for i in order:
        s = p2s.get(probes[i])
        if s and s not in seen:
            seen.add(s); grow[s] = i

    def score_of(chord):
        s = np.zeros(n); found = 0
        for g, w in chord.items():
            i = grow.get(g)
            if i is not None:
                s += w * np.nan_to_num(Z[i]); found += 1
        return s, found

    def compare(sc, label):
        base_g, base_p, dlt_g, dlt_p = [], [], [], []
        for p, is_poor in pstatus.items():
            idx = np.where(patient == p)[0]
            b = [i for i in idx if hour[i] == 0]
            a = [i for i in idx if hour[i] > 0]
            if not b:
                continue
            (base_p if is_poor else base_g).append(float(np.mean(sc[b])))
            if a:
                (dlt_p if is_poor else dlt_g).append(float(np.mean(sc[a]) - np.mean(sc[b])))
        out = {}
        for key, g, p in (("baseline", base_g, base_p), ("delta", dlt_g, dlt_p)):
            if len(g) > 2 and len(p) > 2:
                u = stats.mannwhitneyu(g, p)
                out[key] = {"good_mean": round(float(np.mean(g)), 4),
                            "poor_mean": round(float(np.mean(p)), 4),
                            "n_good": len(g), "n_poor": len(p),
                            "mannwhitney_p": round(float(u.pvalue), 4)}
        log(f"{label}: {out}")
        return out

    res = {"cohort": "GSE73578", "label": "prednisone poor responder (day-8 stratifier)",
           "n_poor": npoor, "n_good": ngood,
           "prior": "the original analysis found GC-response genes did not correlate with "
                    "blast reduction, so a null replicates the published result",
           "tests": {}}
    for name, chord in chords.items():
        sc, found = score_of(chord)
        if found >= 0.3 * len(chord):
            res["tests"][f"{name}_chord"] = compare(sc, f"{name} chord ({found}/{len(chord)})")
    for g in ["FKBP5", "TSC22D3", "DDIT4", "PER1", "BCL2L11", "CDKN1A"]:
        i = grow.get(g)
        if i is not None:
            res["tests"][f"marker_{g}"] = compare(np.nan_to_num(Z[i]), f"marker {g}")
    json.dump(res, open(f"{OUTD}/results/tahoe_gse73578_responders.json", "w"), indent=2)
    log("RESPONDER ANALYSIS COMPLETE")


if __name__ == "__main__":
    main()
