"""POST HOC, not pre-registered. E12b CD8 confident peptides: is each one a near-copy of a GENCODE protein?

PepQuery already removes peptides that match the reference proteome exactly or as a modified reference peptide.
A peptide one or two residues away from a reference peptide can still come from that reference protein, through a
coding variant, a mis-scored spectrum or an isobaric swap. This lists, for every confident peptide, the closest
GENCODE v45 protein-coding window (Hamming distance up to 2, I and L treated as one residue, equal length only).

Run on gpucampus1:  python3 -I e12b_parent_check.py <sorf_e12b_pepquery.json> <gencode.v45.pc_translations.fa> <out.json>
"""
import json, sys

def main(pq, fa, out):
    runs = json.load(open(pq))["cohorts"]["cd8"]["runs"]
    peps = {}
    for run, v in runs.items():
        for key, ps in v["confident_peptides"].items():
            cls, gene = key.split("|", 1)
            for p in ps:
                e = peps.setdefault(p, {"genes": set(), "runs": {}})
                e["genes"].add(f"{cls}|{gene}")
                e["runs"][run] = v["confident_psms"].get(key)  # PSMs for the whole gene in that run
    names, chunks = [], []
    for l in open(fa):
        if l[0] == ">":
            f = l[1:].split("|"); names.append(f[6] if len(f) > 6 else f[0]); chunks.append([])
        else:
            chunks[-1].append(l.strip())
    prot = ["".join(c).replace("I", "L") for c in chunks]
    big = "#".join(prot)
    starts, pos = [], 0
    for s in prot:
        starts.append(pos); pos += len(s) + 1
    import bisect
    rows = []
    for p, e in peps.items():
        q = p.replace("I", "L"); n = len(q)
        cut = [0, n // 3, 2 * n // 3, n]
        best = {}
        for a, b in zip(cut, cut[1:]):
            part = q[a:b]; i = big.find(part)
            while i != -1:
                s0 = i - a
                if s0 >= 0 and s0 + n <= len(big):
                    w = big[s0:s0 + n]
                    if "#" not in w:
                        diffs = [(k, q[k], w[k]) for k in range(n) if q[k] != w[k]]
                        if len(diffs) <= 2:
                            pi = bisect.bisect_right(starts, s0) - 1
                            g = names[pi]
                            if g not in best or len(diffs) < len(best[g][0]):
                                best[g] = (diffs, w)
                i = big.find(part, i + 1)
        d = min((len(v[0]) for v in best.values()), default=None)
        near = sorted({(g, v[1], ";".join(f"{x}{k+1}{y}" for k, x, y in v[0])) for g, v in best.items() if len(v[0]) == d})
        isobaric = d == 1 and any({x, y} == {"Q", "K"} for v in best.values() if len(v[0]) == 1 for _, x, y in v[0])
        rows.append({"peptide": p, "genes": sorted(e["genes"]), "gene_psms_by_run": e["runs"], "min_hamming": d,
                     "isobaric_QK": isobaric, "nearest_reference": [list(x) for x in near]})
    rows.sort(key=lambda r: (r["min_hamming"] if r["min_hamming"] is not None else 9, r["peptide"]))
    json.dump({"task": "E12b CD8 confident peptides, parent-protein check", "status": "POST HOC, not pre-registered",
               "reference": fa.split("/")[-1], "rule": "equal-length window, Hamming <= 2, I = L",
               "peptides": rows}, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:4])
