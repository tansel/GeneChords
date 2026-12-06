"""Bridge retired gene symbols to Ensembl gene ids through HGNC.

The 2018 SMART-seq2 count tables use symbols that HGNC has since renamed
(BRE-AS1, FAS-AS1, HIF1A-AS2 ...), so they are absent from GENCODE v45 and v50.
extend() adds, for every symbol not already in the GENCODE bridge, the gene id of
the approved HGNC entry that lists it as a previous symbol. An alias is used only
when no previous symbol matches and the alias points at exactly one approved
gene. Each added symbol is recorded with how it was matched.

Input: data/sorf/hgnc/hgnc_complete_set.txt (HGNC complete set, TSV).
"""
import os
from collections import defaultdict

GC = os.path.expanduser("~/Dev/GeneChords")
HGNC = f"{GC}/data/sorf/hgnc/hgnc_complete_set.txt"


def _split(v):
    return [x.strip() for x in v.strip('"').split("|") if x.strip()]


def extend(sym2id):
    """Add retired symbols to sym2id in place.

    Returns {symbol: [how, approved symbols, gene ids, HGNC locus types]}.
    """
    prev, alias, approved, ltype = defaultdict(set), defaultdict(set), {}, {}
    with open(HGNC) as fh:
        cols = fh.readline().rstrip("\n").split("\t")
        for line in fh:
            r = dict(zip(cols, line.rstrip("\n").split("\t")))
            gid = r.get("ensembl_gene_id", "")
            if r.get("status") != "Approved" or not gid.startswith("ENSG"):
                continue
            approved[gid] = r["symbol"]
            ltype[gid] = r.get("locus_type", "")
            for s in _split(r.get("prev_symbol", "")):
                prev[s.upper()].add(gid)
            for s in _split(r.get("alias_symbol", "")):
                alias[s.upper()].add(gid)
    added = {}
    for s, ids in prev.items():
        if s not in sym2id:
            sym2id[s] |= ids
            added[s] = ["previous symbol", sorted(approved[i] for i in ids), sorted(ids),
                        sorted({ltype[i] for i in ids})]
    for s, ids in alias.items():
        if s not in sym2id and len(ids) == 1:
            sym2id[s] |= ids
            added[s] = ["unique alias", sorted(approved[i] for i in ids), sorted(ids),
                        sorted({ltype[i] for i in ids})]
    return added
