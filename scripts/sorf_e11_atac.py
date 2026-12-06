"""E11 of the micropeptides plan: do antisense pairs share a promoter in T cells, and does
a shared promoter explain their co-expression? Design fixed in results/sorf/PREREG.md,
amendments 5, 5a and 5b, before any download, expression value or ATAC count was read.

Inputs (gpubox1, ~/Dev/GeneChords):
  data/e11/atac_counts.tsv                     read pairs per pooled MACS3 peak (merged within 200 bp) in
                                               the 104 matched T-cell ATAC runs, first 10 M pairs each,
                                               GRCh38 (gpucampus1, e11_atac.sh), columns are GEO titles
  data/e11/gene_tpm.tsv                        salmon gene TPM of the 115 T-cell RNA-seq runs
                                               (gpucampus1, e11_rna.sh), columns are GEO titles
  data/sorf/gencode_v45, gencode_v50           GRCh38 start sites and lengths, symbol to gene id bridge
  results/sorf/antisense_promoter_check.json   the universe pairs and their 5' distances
  results/sorf/tcell_lncrna_candidates.json    E2 primary set (35) and universe (230)

Standard library only. Run: python3 scripts/sorf_e11_atac.py
Out: results/sorf/sorf_e11_atac.json
"""
import bisect, gzip, json, math, os, random, re, statistics, time
from collections import defaultdict

GC = os.path.expanduser("~/Dev/GeneChords")
D, E, R = f"{GC}/data/sorf", f"{GC}/data/e11", f"{GC}/results/sorf"
SEED, N_PERM, N_DRAWS = 20261022, 10_000, 10_000
HALF_WIN, MIN_CPM, MIN_OPEN_FRAC, MIN_TPM, E11B_MIN_RHO = 150, 2.0, 0.10, 1.0, 0.2
DIST_BINS = [1_000, 5_000, 50_000]
TPM = os.environ.get("E11_TPM", f"{E}/gene_tpm.tsv")            # overrides only for the synthetic dry run
ATAC = os.environ.get("E11_ATAC", f"{E}/atac_counts.tsv")
OUT = os.environ.get("E11_OUT", f"{R}/sorf_e11_atac.json")
T_TYPES = {"CD8pos_T", "Central_memory_CD8pos_T", "Effector_memory_CD8pos_T", "Naive_CD8_T",
           "Effector_CD4pos_T", "Follicular_T_Helper", "Memory_Teffs", "Memory_Tregs", "Naive_Teffs",
           "Naive_Tregs", "Regulatory_T", "Th17_precursors", "Th1_precursors", "Th2_precursors",
           "Gamma_delta_T"}
CD8 = {t for t in T_TYPES if "CD8" in t}
CD4 = T_TYPES - CD8 - {"Gamma_delta_T"}
t0 = time.time()


def log(m):
    print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)


def bare(x):
    return x.split(".")[0]


def attr(s, key):
    m = re.search(f'{key} "([^"]+)"', s)
    return m.group(1) if m else None


# --- statistics ----------------------------------------------------------------
def ranks(v):
    o = sorted(range(len(v)), key=v.__getitem__)
    r = [0.0] * len(v)
    i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
            j += 1
        for k in range(i, j + 1):
            r[o[k]] = (i + j) / 2
        i = j + 1
    return r


def pearson(a, b):
    ma, mb = statistics.fmean(a), statistics.fmean(b)
    sa = math.sqrt(sum((x - ma) ** 2 for x in a))
    sb = math.sqrt(sum((y - mb) ** 2 for y in b))
    if sa == 0 or sb == 0:
        return None
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sa * sb)


def spearman(a, b):
    return pearson(ranks(a), ranks(b))


def partial(rab, rac, rbc):
    den = math.sqrt(max(0.0, (1 - rac ** 2) * (1 - rbc ** 2)))
    return None if den == 0 else (rab - rac * rbc) / den


# --- annotation: hg19 start sites, GRCh38 lengths, symbols ------------------------
def exon_lengths(path, keep=None):
    """transcript id (bare) -> exonic length."""
    out = defaultdict(int)
    with gzip.open(path, "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            p = line.split("\t", 9)
            if p[2] != "exon":
                continue
            t = bare(attr(p[8], "transcript_id"))
            if keep is None or t in keep:
                out[t] += int(p[4]) - int(p[3]) + 1
    return out


ann_tx = {}                       # gene -> (is_canonical, span, tx, chrom, strand, tss), GRCh38 v45
with gzip.open(f"{D}/gencode_v45/gencode.v45.annotation.gtf.gz", "rt") as fh:
    for line in fh:
        if line.startswith("#"):
            continue
        p = line.split("\t", 9)
        if p[2] != "transcript":
            continue
        g, t = bare(attr(p[8], "gene_id")), bare(attr(p[8], "transcript_id"))
        canon = 'tag "Ensembl_canonical"' in p[8]
        s, e = int(p[3]), int(p[4])
        tss = s if p[6] == "+" else e
        cur = ann_tx.get(g)
        if cur is None or (canon, e - s) > (cur[0], cur[1]):
            ann_tx[g] = (canon, e - s, t, p[0], p[6], tss)
log(f"v45: {len(ann_tx):,} genes, {sum(v[0] for v in ann_tx.values()):,} with a canonical transcript")

sym2id, v45_type = defaultdict(set), {}
for rel in ("v45", "v50"):
    with gzip.open(f"{D}/gencode_{rel}/gencode.{rel}.annotation.gtf.gz", "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            p = line.split("\t", 9)
            if p[2] != "gene":
                continue
            g = bare(attr(p[8], "gene_id"))
            sym2id[attr(p[8], "gene_name").upper()].add(g)
            if rel == "v45":
                v45_type[g] = attr(p[8], "gene_type")
v45_len = exon_lengths(f"{D}/gencode_v45/gencode.v45.annotation.gtf.gz", {v[2] for v in ann_tx.values()})


# --- samples ---------------------------------------------------------------------
def parse_title(t):
    m = re.match(r"^(\d+)-(.+)-([US])$", t)
    return (m.group(1), m.group(2), m.group(3)) if m else None


with open(TPM) as fh:
    rna_cols = fh.readline().rstrip("\n").split("\t")[1:]
with open(ATAC) as fh:
    atac_cols = fh.readline().rstrip("\n").split("\t")[1:]
samples = [s for s in atac_cols if s in set(rna_cols) and parse_title(s) and parse_title(s)[1] in T_TYPES]
ai = [atac_cols.index(s) for s in samples]
ri = [rna_cols.index(s) for s in samples]
log(f"matched T-cell samples: {len(samples)} (ATAC {len(atac_cols)}, RNA {len(rna_cols)})")

# --- RNA ---------------------------------------------------------------------------
tpm = {}
with open(TPM) as fh:
    fh.readline()
    for line in fh:
        p = line.rstrip("\n").split("\t")
        g = p[0]
        if g.startswith("NA:"):
            continue
        v = [float(p[1 + i]) for i in ri]
        tpm[g] = v
log(f"RNA: {len(tpm):,} genes")


def expressed(g):
    v = tpm.get(g)
    return v is not None and sum(x >= MIN_TPM for x in v) >= len(v) / 2


# --- ATAC: CPM, open peaks, start-site assignment ------------------------------------
win = defaultdict(list)          # chrom -> sorted (start, end, gene)
for g, v in ann_tx.items():
    win[v[3]].append((v[5] - HALF_WIN, v[5] + HALF_WIN, g))
for c in win:
    win[c].sort()
win_starts = {c: [w[0] for w in ws] for c, ws in win.items()}
maxw = 2 * HALF_WIN

col_tot = [0] * len(atac_cols)
near = {}                        # peak -> (chrom, start, end, counts over matched samples)
n_peaks = 0
with open(ATAC) as fh:
    fh.readline()
    for line in fh:
        pid, rest = line.rstrip("\n").split("\t", 1)
        vals = [int(x) for x in rest.split("\t")]
        for i, x in enumerate(vals):
            col_tot[i] += x
        n_peaks += 1
        c, s, e = pid.rsplit("_", 2)
        s, e = int(s), int(e)
        ws = win_starts.get(c)
        if not ws:
            continue
        j = bisect.bisect_right(ws, e)
        k = bisect.bisect_left(ws, s - maxw)
        if any(win[c][x][1] >= s for x in range(k, j)):
            near[pid] = (c, s, e, [vals[i] for i in ai])
tot = [col_tot[i] for i in ai]
cpm = {p: [1e6 * x / t for x, t in zip(v[3], tot)] for p, v in near.items()}
open_peaks = {p for p, v in cpm.items() if sum(x >= MIN_CPM for x in v) >= MIN_OPEN_FRAC * len(v)}
log(f"ATAC: {n_peaks:,} peaks, {len(near):,} near a start site, {len(open_peaks):,} of those open")

by_chrom = defaultdict(list)
for p in open_peaks:
    c, s, e, _ = near[p]
    by_chrom[c].append((s, e, p))
for c in by_chrom:
    by_chrom[c].sort()
peak_starts = {c: [x[0] for x in v] for c, v in by_chrom.items()}
maxpeak = max((e - s for c in by_chrom for s, e, _ in by_chrom[c]), default=0)
mean_cpm = {p: statistics.fmean(cpm[p]) for p in open_peaks}

assigned = {}
for g, v in ann_tx.items():
    c, lo, hi = v[3], v[5] - HALF_WIN, v[5] + HALF_WIN
    st = peak_starts.get(c)
    if not st:
        continue
    j = bisect.bisect_right(st, hi)
    k = bisect.bisect_left(st, lo - maxpeak)
    hits = [by_chrom[c][x][2] for x in range(k, j) if by_chrom[c][x][1] >= lo]
    if hits:
        assigned[g] = max(hits, key=mean_cpm.get)
peak_genes = defaultdict(list)
for g, p in assigned.items():
    peak_genes[p].append(g)
log(f"start sites in an open peak: {len(assigned):,} genes")


def shares_opposite(g):
    p = assigned.get(g)
    return bool(p) and any(ann_tx[x][4] != ann_tx[g][4] for x in peak_genes[p] if x != g)


# --- pairs -----------------------------------------------------------------------------
ap = json.load(open(f"{R}/antisense_promoter_check.json"))


def pair_class(a, s):
    pa, ps = assigned.get(a), assigned.get(s)
    if pa and ps:
        return "shared" if pa == ps else "separate"
    return "one_or_none"


def dbin(d):
    return bisect.bisect_right(DIST_BINS, d)


pairs, excluded = {}, defaultdict(list)
for name, v in ap["universe_pairs"].items():
    a, s = v.get("antisense_id"), v.get("sense_id")
    if not a or not s or v.get("five_prime_distance_bp") is None:
        excluded["no ids or distance"].append(name); continue
    a, s = bare(a), bare(s)
    if a not in ann_tx or s not in ann_tx:
        excluded["not in v45"].append(name); continue
    row = {"sense": v["sense"], "antisense_id": a, "sense_id": s, "distance_bp": v["five_prime_distance_bp"],
           "class": pair_class(a, s), "peak_antisense": assigned.get(a), "peak_sense": assigned.get(s),
           "expressed": expressed(a) and expressed(s)}
    if a in tpm and s in tpm:
        row["rho_rna"] = spearman(tpm[a], tpm[s])
    pairs[name] = row
for k, v in excluded.items():
    log(f"pairs excluded, {k}: {len(v)}")
cls_all = defaultdict(int)
for r in pairs.values():
    cls_all[r["class"]] += 1
log(f"pair classes, all {len(pairs)}: {dict(cls_all)}")


def e11a(sample_idx, label):
    use = {n: r for n, r in pairs.items() if r["expressed"]}
    rho = {}
    for n, r in use.items():
        x = spearman([tpm[r["antisense_id"]][i] for i in sample_idx], [tpm[r["sense_id"]][i] for i in sample_idx])
        if x is not None:
            rho[n] = x
    names = sorted(rho)
    shared = [pairs[n]["class"] == "shared" for n in names]
    bins = [dbin(pairs[n]["distance_bp"]) for n in names]

    def stat(lab):
        a = [rho[n] for n, l in zip(names, lab) if l]
        b = [rho[n] for n, l in zip(names, lab) if not l]
        return statistics.median(a) - statistics.median(b) if a and b else None

    obs = stat(shared)
    out = {"n_samples": len(sample_idx), "n_pairs": len(names), "n_shared": sum(shared),
           "median_rho_shared": round(statistics.median([rho[n] for n, l in zip(names, shared) if l]), 4) if any(shared) else None,
           "median_rho_other": round(statistics.median([rho[n] for n, l in zip(names, shared) if not l]), 4) if not all(shared) else None,
           "by_bin": {}}
    for b in range(len(DIST_BINS) + 1):
        idx = [i for i, x in enumerate(bins) if x == b]
        out["by_bin"][["under 1 kb", "1 to 5 kb", "5 to 50 kb", "over 50 kb"][b]] = {
            "n": len(idx), "n_shared": sum(shared[i] for i in idx),
            "median_rho_shared": round(statistics.median([rho[names[i]] for i in idx if shared[i]]), 4) if any(shared[i] for i in idx) else None,
            "median_rho_other": round(statistics.median([rho[names[i]] for i in idx if not shared[i]]), 4) if any(not shared[i] for i in idx) else None}
    if obs is None:
        out["statistic"] = None
        log(f"E11a {label}: no contrast possible")
        return out, rho
    rng = random.Random(SEED)
    groups = defaultdict(list)
    for i, b in enumerate(bins):
        groups[b].append(i)
    null = []
    for _ in range(N_PERM):
        lab = list(shared)
        for idx in groups.values():
            vals = [lab[i] for i in idx]
            rng.shuffle(vals)
            for i, v in zip(idx, vals):
                lab[i] = v
        s = stat(lab)
        if s is not None:
            null.append(s)
    null.sort()
    p975 = null[int(0.975 * len(null)) - 1]
    ge = (1 + sum(x >= obs for x in null)) / (1 + len(null))
    le = (1 + sum(x <= obs for x in null)) / (1 + len(null))
    out.update({"statistic": round(obs, 4), "null_mean": round(statistics.fmean(null), 4),
                "null_central95": [round(null[int(0.025 * len(null))], 4), round(p975, 4)],
                "p_two_sided": round(min(1.0, 2 * min(ge, le)), 4), "above_p975": obs > p975})
    log(f"E11a {label}: {len(names)} pairs ({sum(shared)} shared), {len(sample_idx)} samples, "
        f"difference {obs:.3f} vs null {out['null_mean']:.3f} [{out['null_central95'][0]:.3f}, {p975:.3f}], "
        f"p={out['p_two_sided']}")
    return out, rho


allidx = list(range(len(samples)))
cd8idx = [i for i, s in enumerate(samples) if parse_title(s)[1] in CD8]
cd4idx = [i for i, s in enumerate(samples) if parse_title(s)[1] in CD4]
res_a, rho_all = e11a(allidx, "all T cells")
res_a8, _ = e11a(cd8idx, "CD8 only (check)")
res_a4, _ = e11a(cd4idx, "CD4 only (check)")

# --- E11b -------------------------------------------------------------------------------
e11b_rows = {}
for n, r in pairs.items():
    if r["class"] != "shared" or n not in rho_all or rho_all[n] < E11B_MIN_RHO:
        continue
    a, s, pk = tpm[r["antisense_id"]], tpm[r["sense_id"]], cpm[r["peak_sense"]]
    rac, rbc = spearman(a, pk), spearman(s, pk)
    pr = partial(rho_all[n], rac, rbc) if rac is not None and rbc is not None else None
    if pr is not None:
        e11b_rows[n] = {"rho_rna": round(rho_all[n], 4), "rho_antisense_peak": round(rac, 4),
                        "rho_sense_peak": round(rbc, 4), "partial": round(pr, 4),
                        "fraction_left": round(pr / rho_all[n], 4)}
fr = [v["fraction_left"] for v in e11b_rows.values()]
res_b = {"n_pairs": len(fr), "min_rho_rna": E11B_MIN_RHO,
         "median_fraction_left": round(statistics.median(fr), 4) if fr else None,
         "reading": (None if not fr else "co-expression runs mostly through the shared promoter"
                     if statistics.median(fr) < 0.5 else "most co-expression remains beyond the shared peak"),
         "pairs": e11b_rows}
log(f"E11b: {len(fr)} shared pairs with rho >= {E11B_MIN_RHO}, median fraction left "
    f"{res_b['median_fraction_left']}")

# --- E11c: the E4 matched null on shared-promoter status -----------------------------------
cand = json.load(open(f"{R}/tcell_lncrna_candidates.json"))


def quantile_bins(vals, q):
    s = sorted(v for v in vals.values() if v is not None)
    cuts = [s[int(len(s) * i / q)] for i in range(1, q)]
    return {k: (None if v is None else sum(v > c for c in cuts)) for k, v in vals.items()}


genes, unmapped = {}, []
for sym in cand["universe"]:
    ids = sorted(i for i in sym2id.get(sym.upper(), set()) if i in ann_tx)
    if not ids:
        unmapped.append(sym); continue
    gid = next((i for i in ids if i in tpm), ids[0])
    canon_tx = ann_tx[gid][2]
    genes[sym] = {"id": gid, "endpoint": any(shares_opposite(i) for i in ids),
                  "expr": statistics.fmean(math.log1p(x) for x in tpm[gid]) if gid in tpm else None,
                  "length": v45_len.get(canon_tx), "btype": "lncRNA" if v45_type.get(gid) == "lncRNA" else "other"}
cset = [g for g in cand["primary_set_2of3"] if g in genes]
pool = [g for g in genes if g not in set(cand["primary_set_2of3"])]
eb = quantile_bins({g: genes[g]["expr"] for g in genes}, 5)
lb = quantile_bins({g: genes[g]["length"] for g in genes}, 3)
strata = defaultdict(lambda: defaultdict(list))
for g in pool:
    strata[0][(eb[g], lb[g], genes[g]["btype"])].append(g)
    strata[1][(eb[g], lb[g])].append(g)
    strata[2][(eb[g],)].append(g)
match_pool, widen = {}, [0, 0, 0, 0]
for g in cset:
    for lvl, k in enumerate([(eb[g], lb[g], genes[g]["btype"]), (eb[g], lb[g]), (eb[g],)]):
        if strata[lvl].get(k):
            match_pool[g] = strata[lvl][k]; widen[lvl] += 1
            break
    else:
        match_pool[g] = pool; widen[3] += 1
obs = sum(genes[g]["endpoint"] for g in cset) / len(cset)
rng = random.Random(SEED)
null = sorted(sum(genes[rng.choice(match_pool[g])]["endpoint"] for g in cset) / len(cset) for _ in range(N_DRAWS))
mu = statistics.fmean(null)
ge = (1 + sum(x >= obs for x in null)) / (1 + N_DRAWS)
le = (1 + sum(x <= obs for x in null)) / (1 + N_DRAWS)
lo95, hi95 = null[int(0.025 * N_DRAWS)], null[int(0.975 * N_DRAWS) - 1]
res_c = {"n_candidates_given": len(cand["primary_set_2of3"]), "n_candidates_mapped": len(cset),
         "n_pool": len(pool), "unmapped": sorted(unmapped),
         "match_level_counts": {"expr+length+biotype": widen[0], "expr+length": widen[1], "expr only": widen[2],
                                "whole pool": widen[3]},
         "observed": round(obs, 4), "n_observed": sum(genes[g]["endpoint"] for g in cset),
         "null_mean": round(mu, 4), "null_central95": [round(lo95, 4), round(hi95, 4)],
         "ratio": round(obs / mu, 3) if mu else None, "p_two_sided": round(min(1.0, 2 * min(ge, le)), 4),
         "inside_central95": lo95 <= obs <= hi95,
         "pool_rate": round(sum(genes[g]["endpoint"] for g in pool) / len(pool), 4),
         "candidates": {g: genes[g]["endpoint"] for g in cset}}
log(f"E11c: {res_c['n_observed']} of {len(cset)} candidates ({obs:.3f}) share a peak with an opposite-strand "
    f"start site, null {mu:.3f} [{lo95:.3f}, {hi95:.3f}], p={res_c['p_two_sided']}, widened {widen}")

# --- descriptive ---------------------------------------------------------------------------
def by_symbol(sym):
    ids = [i for i in sym2id.get(sym.upper(), set()) if i in ann_tx]
    return next((i for i in ids if i in tpm), ids[0] if ids else None)


desc = {}
for a_sym, s_sym in (("NFYC-AS1", "NFYC"), ("LEF1-AS1", "LEF1")):
    a, s = by_symbol(a_sym), by_symbol(s_sym)
    pa, ps = assigned.get(a), assigned.get(s)
    rows = {}
    keyed = {parse_title(x): i for i, x in enumerate(samples)}
    for (donor, ctype, state), i in keyed.items():
        if state != "U" or (donor, ctype, "S") not in keyed:
            continue
        j = keyed[(donor, ctype, "S")]
        row = {}
        for tag, g in (("antisense", a), ("sense", s)):
            if g in tpm:
                row[f"{tag}_log2tpm_change"] = round(math.log2(tpm[g][j] + 1) - math.log2(tpm[g][i] + 1), 3)
        for tag, p in (("peak_antisense", pa), ("peak_sense", ps)):
            if p:
                row[f"{tag}_log2cpm_change"] = round(math.log2(cpm[p][j] + 1) - math.log2(cpm[p][i] + 1), 3)
        rows[f"{donor} {ctype}"] = row
    desc[f"{a_sym} / {s_sym}"] = {"antisense_id": a, "sense_id": s, "class": pair_class(a, s) if a and s else None,
                                  "peak_antisense": pa, "peak_sense": ps,
                                  "rho_rna": round(spearman(tpm[a], tpm[s]), 4) if a in tpm and s in tpm else None,
                                  "stimulated_minus_resting": rows}
    log(f"descriptive {a_sym}/{s_sym}: class {desc[f'{a_sym} / {s_sym}']['class']}, peaks {pa} {ps}, "
        f"{len(rows)} donor-type pairs")

s24 = {}
for n, v in ap["table_s4_pairs"].items():
    r = pairs.get(n)
    s24[n] = {"class": r["class"] if r else "not in universe pairs or excluded",
              "rho_rna_calderon": round(r["rho_rna"], 4) if r and r.get("rho_rna") is not None else None,
              "rho_scrna_paper": v.get("rho"), "distance_bp": v.get("five_prime_distance_bp")}

out = {"task": "E11 micropeptides: shared promoters of antisense pairs in T-cell ATAC-seq",
       "prereg": "results/sorf/PREREG.md, amendments 5 and 5a", "seed": SEED, "n_perm": N_PERM,
       "data": {"atac": "pooled MACS3 peaks and featureCounts on PRJNA484801 T-cell runs (amendment 5b)",
                "rna": "salmon on PRJNA484735 T-cell runs (amendment 5a)", "annotation": "GENCODE v45, GRCh38"},
       "samples": samples, "n_samples": len(samples), "n_cd8": len(cd8idx), "n_cd4": len(cd4idx),
       "n_peaks": n_peaks, "n_peaks_near_start": len(near), "n_open_near_start": len(open_peaks),
       "n_genes_in_open_peak": len(assigned),
       "pairs_excluded": {k: sorted(v) for k, v in excluded.items()}, "pair_classes_all": dict(cls_all),
       "e11a": res_a, "e11a_cd8_check": res_a8, "e11a_cd4_check": res_a4, "e11b": res_b, "e11c": res_c,
       "descriptive_named": desc, "descriptive_section_2_4": s24,
       "pairs": {n: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for n, r in pairs.items()}}
json.dump(out, open(OUT, "w"), indent=1)
log(f"wrote {OUT}")
