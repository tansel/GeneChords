"""Do the antisense-sense pairs of T-cell paper Section 2.4 share a promoter?

HGNC has renamed 19 of the 230 T-cell lncRNAs from antisense (-AS) to divergent
transcript (-DT): they start head to head with their partner gene, on the other
strand, and share its promoter region rather than overlapping it. Two genes
driven from one bidirectional promoter co-vary for that reason alone, so a
non-overlapping pair with high sense-antisense correlation could be a shared
promoter rather than antisense regulation.

For each pair in antisense_overlap_control.csv, and for every antisense-named
lncRNA in the E2 universe with a partner found by symbol, this classifies the
pair from Ensembl canonical transcripts (GENCODE v45, retired symbols bridged
through HGNC):
  overlapping   opposite strands, transcripts overlap
  divergent     opposite strands, no overlap, 5' ends within 1 kb (head to head)
  convergent    opposite strands, no overlap, 3' ends facing within 1 kb
  same_strand   both on one strand (a naming artefact)
  distal        anything else on the same chromosome
and records the 5' end distance. It then compares the published sense-antisense
correlation (rho) across classes.

Output: results/sorf/antisense_promoter_check.json
Run: python3 antisense_promoter_check.py   (on gpubox1, standard library only)
"""
import csv, gzip, json, os, re, statistics, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sorf_lookup as e4  # noqa: E402
import sorf_hgnc  # noqa: E402

GC, D, R = e4.GC, e4.D, e4.R
WINDOW = 1000
sorf_hgnc.extend(e4.sym2id)

tx = {}
with gzip.open(f"{D}/gencode_v45/gencode.v45.annotation.gtf.gz", "rt") as fh:
    for line in fh:
        if line.startswith("#"):
            continue
        p = line.split("\t", 9)
        if p[2] != "transcript" or 'tag "Ensembl_canonical"' not in p[8]:
            continue
        gid = e4.bare(re.search(r'gene_id "([^"]+)"', p[8]).group(1))
        tx[gid] = (p[0], p[6], int(p[3]), int(p[4]))
e4.log(f"canonical transcripts with coordinates: {len(tx):,}")


def locus(sym):
    ids = [i for i in sorted(e4.to_ids(sym)) if i in tx]
    return (ids[0], tx[ids[0]]) if ids else (None, None)


def classify(a, s):
    (ca, sa, a0, a1), (cs, ss, s0, s1) = a, s
    if ca != cs:
        return "other_chromosome", None
    five = lambda st, x0, x1: x0 if st == "+" else x1
    three = lambda st, x0, x1: x1 if st == "+" else x0
    d5 = abs(five(sa, a0, a1) - five(ss, s0, s1))
    if sa == ss:
        return "same_strand", d5
    if a0 <= s1 and s0 <= a1:
        return "overlapping", d5
    if d5 <= WINDOW:
        return "divergent", d5
    if abs(three(sa, a0, a1) - three(ss, s0, s1)) <= WINDOW:
        return "convergent", d5
    return "distal", d5


def run_pairs(rows):
    out = {}
    for r in rows:
        ga, la = locus(r["antisense"])
        gs, ls = locus(r["sense"])
        if not la or not ls:
            out[r["antisense"]] = {"sense": r["sense"], "class": "unmapped", "rho": r.get("rho")}
            continue
        cls, d5 = classify(la, ls)
        out[r["antisense"]] = {"sense": r["sense"], "class": cls, "five_prime_distance_bp": d5,
                               "rho": float(r["rho"]) if r.get("rho") not in (None, "") else None,
                               "overlap_frac": float(r["overlap_frac"]) if r.get("overlap_frac") else None,
                               "antisense_id": ga, "sense_id": gs,
                               "antisense_name_now": e4.id2name.get(ga, ""), "note": r.get("note") or ""}
    return out


def summary(pairs):
    out = {}
    for c in sorted({v["class"] for v in pairs.values()}):
        rows = {k: v for k, v in pairs.items() if v["class"] == c}
        rhos = [v["rho"] for v in rows.values() if v.get("rho") is not None]
        out[c] = {"n": len(rows), "median_rho": round(statistics.median(rhos), 3) if rhos else None,
                  "genes": sorted(rows)}
    return out


def main():
    ov = list(csv.DictReader(open(f"{GC}/bench/independent_validation/antisense_overlap_control.csv")))
    pairs = run_pairs(ov)
    e4.log("Table S4 pairs:")
    for k, v in pairs.items():
        e4.log(f"   {k:<14} {v['sense']:<9} {v['class']:<12} 5' distance {v.get('five_prime_distance_bp')} "
               f"rho {v.get('rho')} overlap {v.get('overlap_frac')} {v.get('note', '')}")
    e2 = json.load(open(f"{R}/tcell_lncrna_candidates.json"))
    AS = re.compile(r"^(.+?)-AS\d+$")
    uni = [{"antisense": g, "sense": AS.match(g).group(1)} for g in e2["universe"] if AS.match(g)]
    upairs = run_pairs(uni)
    res = {"task": "antisense promoter check: do the Section 2.4 pairs share a promoter?",
           "window_bp": WINDOW, "table_s4_pairs": pairs, "table_s4_summary": summary(pairs),
           "universe_antisense_named": len(uni), "universe_pairs": upairs,
           "universe_summary": {c: len([1 for v in upairs.values() if v["class"] == c])
                                for c in sorted({v["class"] for v in upairs.values()})},
           "primary_set_classes": {g: upairs[g]["class"] for g in e2["primary_set_2of3"] if g in upairs}}
    e4.log(f"universe ({len(uni)} antisense-named): {res['universe_summary']}")
    e4.log(f"T-cell primary set classes: {res['primary_set_classes']}")
    json.dump(res, open(f"{R}/antisense_promoter_check.json", "w"), indent=1)
    e4.log(f"wrote {R}/antisense_promoter_check.json")


if __name__ == "__main__":
    main()
