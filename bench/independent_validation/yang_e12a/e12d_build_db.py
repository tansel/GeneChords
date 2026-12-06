"""E12d: build the Sage search database for the SW480 raw-file search (PREREG E12d, 7 November 2026).

Database: GENCODE v45 protein-coding translations, the forward contaminant entries (112, decoys "##" dropped) of the FASTA deposited with CCLE
(MSV000085836), the E12b SW480 query ORFs, and one seeded shuffle of each query ORF as entrapment. In a shuffle the
residues between tryptic sites are permuted and every K and R keeps its position, so the shuffle digests into
peptides of the same lengths. Sage adds reversed decoys itself.

Run on gpucampus1:  python3 -I e12d_build_db.py
Out: /media/tansel/FastData/e12d/db/e12d_sw480.fasta and e12d_db.json
"""
import hashlib, json, os, random

E12 = "/media/tansel/SSDExtea/e12"
OUT = "/media/tansel/FastData/e12d/db"
CONTAM = "/media/tansel/FastData/e12d/db/ccle_deposited.fasta"
SEED = 20261107


def read_fasta(path):
    name, seq = None, []
    for line in open(path):
        line = line.rstrip()
        if line.startswith(">"):
            if name:
                yield name, "".join(seq)
            name, seq = line[1:], []
        elif line:
            seq.append(line)
    if name:
        yield name, "".join(seq)


def shuffle(seq, rng):
    out, block = [], []
    for a in seq:
        if a in "KR":
            rng.shuffle(block); out += block + [a]; block = []
        else:
            block.append(a)
    rng.shuffle(block)
    return "".join(out + block)


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = random.Random(SEED)
    ref = list(read_fasta(f"{E12}/ref/gencode.v45.pc_translations.fa"))
    contam = [(n, s) for n, s in read_fasta(CONTAM) if "contam" in n.lower() and not n.startswith("##")]
    query = list(read_fasta(f"{E12}/query/sw480_query.fa"))
    entrap = []
    for n, s in query:
        f = n.split("|")
        entrap.append(("|".join(["en" + f[0], f[1], "entrap"] + f[3:]), shuffle(s, rng)))
    path = f"{OUT}/e12d_sw480.fasta"
    with open(path, "w") as fh:
        for tag, rows in [("ref", ref), ("contam", contam), ("query", query), ("entrap", entrap)]:
            for n, s in rows:
                head = n.split()[0].replace("|", "_") if tag in ("ref", "contam") else n
                fh.write(f">{tag}|{head}\n{s.rstrip('*')}\n")
    rec = {"seed": SEED, "reference": len(ref), "contaminants": len(contam), "query": len(query),
           "entrapment": len(entrap), "fasta": path,
           "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest()}
    json.dump(rec, open(f"{OUT}/e12d_db.json", "w"), indent=1)
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
