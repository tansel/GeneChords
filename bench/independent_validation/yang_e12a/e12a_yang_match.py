"""E12a: match the T-cell microprotein peptides of Yang et al. 2025 to GENCODE v45 genes.

Registered in results/sorf/PREREG.md ("E12a") before this script ran. Each peptide is matched exactly, I and L
treated as one residue, against the three-frame translation of every GENCODE v45 transcript. A match inside the
annotated CDS of a protein-coding transcript, in the CDS frame, is canonical and set aside.

Run on gpucampus1 from /media/tansel/PHEAVEN2/GeneChords:
  ~/miniconda3/envs/riboseq/bin/python -I bench/independent_validation/yang_e12a/e12a_yang_match.py
Out: results/sorf/sorf_e12a_yang.json
"""
import gzip, json, sys
from collections import defaultdict

GC = "/media/tansel/PHEAVEN2/GeneChords"
R = f"{GC}/results/sorf"
FA = "/media/tansel/SSDExtea/riboseq/ref/gencode.v45.transcripts.fa.gz"
OUT = f"{R}/sorf_e12a_yang.json"

CODE = {}
bases = "TCAG"
aas = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
for i, a in enumerate(bases):
    for j, b in enumerate(bases):
        for k, c in enumerate(bases):
            CODE[a + b + c] = aas[16 * i + 4 * j + k]


def translate(s):
    return "".join(CODE.get(s[i:i + 3], "X") for i in range(0, len(s) - 2, 3))


def il(s):
    return s.replace("I", "L")


def transcripts():
    hdr, buf = None, []
    with gzip.open(FA, "rt") as f:
        for line in f:
            if line.startswith(">"):
                if hdr:
                    yield hdr, "".join(buf)
                hdr, buf = line[1:].strip(), []
            else:
                buf.append(line.strip().upper())
    if hdr:
        yield hdr, "".join(buf)


def main():
    peps = json.load(open(f"{R}/yang2025_microprotein_peptides.json"))["peptides"]
    uniq = sorted({il(p["peptide"]) for p in peps})
    hits = defaultdict(list)  # peptide -> [(gene_id, gene_name, tx_id, biotype, canonical)]
    meta, offs, parts, pos = [], [], [], 0
    for hdr, seq in transcripts():
        f = hdr.split("|")
        cds = next((x[4:] for x in f if x.startswith("CDS:")), None)
        cs, ce = (int(cds.split("-")[0]) - 1, int(cds.split("-")[1])) if cds else (None, None)
        for fr in range(3):
            prot = il(translate(seq[fr:])) + "#"
            meta.append((f[0], f[1].split(".")[0], f[5], f[7], cs, ce, fr))
            offs.append(pos)
            parts.append(prot)
            pos += len(prot)
        if len(meta) % 150000 == 0:
            print(f"{len(meta) // 3:,} transcripts", file=sys.stderr, flush=True)
    n_tx = len(meta) // 3
    big = "".join(parts)
    del parts
    from bisect import bisect_right
    for p in uniq:
        s = big.find(p)
        while s != -1:
            k = bisect_right(offs, s) - 1
            tx, gid, gname, btype, cs, ce, fr = meta[k]
            nt = fr + 3 * (s - offs[k])
            canon = cs is not None and cs <= nt < ce and (nt - cs) % 3 == 0
            hits[p].append((gid, gname, tx, btype, canon))
            s = big.find(p, s + 1)
    gene_peps = defaultdict(set)
    per_pep = {}
    for p in uniq:
        canon_genes = {h[0] for h in hits[p] if h[4]}
        nc = {(h[0], h[1]) for h in hits[p] if not h[4]}
        per_pep[p] = {"noncanonical_genes": sorted(n for _, n in nc), "canonical_genes": len(canon_genes),
                      "unmatched": not hits[p]}
        if not canon_genes:
            for gid, gname in nc:
                gene_peps[gid].add(p)
    names = {}
    for p in uniq:
        for h in hits[p]:
            names[h[0]] = h[1]

    sys.path.insert(0, f"{GC}/bench/independent_validation/riboseq_e8")
    import e8_tests as E  # same symbol-to-id mapping as E8
    to_ids = lambda g: {i.split(".")[0] for i in E.to_ids(g)}
    e2 = json.load(open(f"{R}/tcell_lncrna_candidates.json"))
    tri = json.load(open(f"{R}/sorf_e8_ribotricer.json"))["cohorts"]["cd8"]["per_candidate"]
    sys.path.insert(0, f"{GC}/bench/independent_validation/riboseq_e8")
    reclassified = json.load(open(f"{R}/sorf_e8_riboseq.json"))["cohorts"]["cd8"]["dropped_reclassified"]
    rec = set(reclassified if isinstance(reclassified, list) else reclassified.keys())
    uni = [g for g in e2["universe"] if g not in rec]
    cands = [g for g in e2["primary_set_2of3"] if g in uni]

    def has(g):
        return sorted({p for i in to_ids(g) for p in gene_peps.get(i, ())})

    rows = {g: has(g) for g in uni}
    mapped = [g for g in uni if to_ids(g)]
    c_m = [g for g in cands if g in mapped]
    r_m = [g for g in mapped if g not in set(cands)]
    a, b = sum(bool(rows[g]) for g in c_m), len(c_m)
    c, d = sum(bool(rows[g]) for g in r_m), len(r_m)
    try:
        from scipy.stats import fisher_exact
        p = fisher_exact([[a, b - a], [c, d - c]])[1]
    except Exception:
        p = None
    cd8_called = sorted(g for g, v in tri.items() if v["ribocode"] or v["ribotricer"])
    hosts = sorted(g for g, v in tri.items() if v["snorna_host"])
    res = {"task": "E12a: Yang et al. 2025 T-cell microprotein peptides matched to GENCODE v45 genes",
           "prereg": "results/sorf/PREREG.md, E12a", "n_transcripts": n_tx,
           "n_peptides": len(peps), "n_unique_IL": len(uniq),
           "n_unmatched": sum(v["unmatched"] for v in per_pep.values()),
           "n_canonical_only_or_shared": sum(1 for v in per_pep.values() if v["canonical_genes"]),
           "n_genes_with_noncanonical_peptide": len(gene_peps),
           "tcell_universe_mapped": len(mapped), "candidates_mapped": b,
           "candidates_with_peptide": a, "rest_with_peptide": c, "rest_n": d,
           "fisher_p_two_sided": p,
           "candidate_hits": {g: rows[g] for g in c_m if rows[g]},
           "universe_hits": {g: rows[g] for g in r_m if rows[g]},
           "cd8_called_genes": {g: has(g) for g in cd8_called},
           "snorna_hosts_in_candidates": {g: has(g) for g in hosts},
           "named": {g: has(g) for g in ["MALAT1", "NEAT1", "LEF1-AS1", "NFYC-AS1", "MT-RNR1", "MT-RNR2"]},
           "per_peptide": per_pep, "gene_names": {k: names[k] for k in gene_peps}}
    json.dump(res, open(OUT, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("per_peptide", "gene_names")}, indent=1))


if __name__ == "__main__":
    main()
