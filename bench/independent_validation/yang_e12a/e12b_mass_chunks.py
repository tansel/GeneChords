"""E12b SW480: split the query peptides into contiguous mass ranges, so that each PepQuery run downloads only the
PepQueryDB index files for its own range.

PepQueryDB cuts an address off after roughly 75 to 100 GB within an hour or two (6 November 2026), and a whole SW480
dataset needs 120 to 185 GB. PepQuery scores each peptide on its own, so a run on part of the peptide list gives the
same calls for those peptides as one run on the whole list.

Input: PepQuery's own digest of the registered protein query (pep2pro.txt from a protein-mode start, identical for
the four SW480 datasets), which keeps the peptide to query-protein map for the summary.
Masses are monoisotopic neutral masses with each dataset's fixed modifications (carbamidomethyl C; TMT 10-plex on K
and peptide N-terminus for the TMT sets), which is the order the index is split in.

Run on gpucampus1:  python3 -I e12b_mass_chunks.py
Out: /media/tansel/SSDExtea/e12/chunks/{dataset}/m{i}.txt, one peptide per line, and chunks.json
"""
import json, os

C = "/media/tansel/SSDExtea/e12/chunks"
N_CHUNKS = 6
MONO = {"G": 57.02146, "A": 71.03711, "S": 87.03203, "P": 97.05276, "V": 99.06841, "T": 101.04768, "C": 103.00919,
        "L": 113.08406, "I": 113.08406, "N": 114.04293, "D": 115.02694, "Q": 128.05858, "K": 128.09496,
        "E": 129.04259, "M": 131.04049, "H": 137.05891, "F": 147.06841, "R": 156.10111, "Y": 163.06333,
        "W": 186.07931, "U": 150.95364}
WATER, CAM, TMT = 18.01056, 57.02146, 229.162932
DATASETS = {"CCLE_proteome_MSV000085836": True, "CPTAC_Prospective_Colon_PNNL_Proteome_PDC000116": True,
            "CPTAC_Prospective_Colon_VU_Proteome_PDC000109": False, "CPTAC_TCGA_Colon_Cancer_Proteome_PDC000111": False}


def mass(p, tmt):
    m = WATER + sum(MONO[a] for a in p) + CAM * p.count("C")
    return m + TMT * (p.count("K") + 1) if tmt else m


def main():
    peps = [l.split("\t")[0] for l in open(f"{C}/pep2pro_sw480_digest.txt").read().splitlines()[1:] if l]
    rec = {"peptides": len(peps), "chunks": N_CHUNKS, "datasets": {}}
    for d, tmt in DATASETS.items():
        os.makedirs(f"{C}/{d}", exist_ok=True)
        srt = sorted(peps, key=lambda p: mass(p, tmt))
        size = -(-len(srt) // N_CHUNKS)
        rows = []
        for i in range(N_CHUNKS):
            part = srt[i * size:(i + 1) * size]
            open(f"{C}/{d}/m{i}.txt", "w").write("\n".join(part) + "\n")
            rows.append({"chunk": i, "peptides": len(part), "mass_from": round(mass(part[0], tmt), 3),
                         "mass_to": round(mass(part[-1], tmt), 3)})
        rec["datasets"][d] = {"tmt": tmt, "chunks": rows}
    json.dump(rec, open(f"{C}/chunks.json", "w"), indent=1)
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
