"""Which kinds of non-coding gene move, across five plate-matched drugs.

Supersedes the first version of this sweep, which compared one plate-matched
contrast (bortezomib) against three built as a flat draw, because the vehicle
cache carried no plate labels at the time. That mixture produced a
drug-specificity result that turned out to be the design: rebuilding
tofacitinib plate-matched moved its clean snoRNA-host fraction from 0.577 to
0.731 on the same genes. Every arm here is built by one construction, so a
difference between drugs is a difference between drugs.

The classes are unchanged, and so is the question. Chord membership says which
genes were selected, which selection guarantees; a class test against
non-members matched on abundance AND biotype asks whether the kind of gene
moved, over the whole vocabulary including the members no chord selected.

WHY EVERY CLASS IS A SUBSET OF ONE BIOTYPE. The null matches on biotype,
because the protein-coding snoRNA hosts are largely ribosomal proteins and an
abundance-only null measured ribosome biology instead. That makes a whole
biotype untestable: if the class is every lncRNA, every biotype-matched
non-member is also a lncRNA and nothing is left to compare against.

Bortezomib comes from the viewer payload, whose abundance array is a quantised
code; the other four come from the campus extraction as true means. Both are
fine and neither is converted, because the null matches within a tolerance
proportional to the value and both scales start at zero.
"""
import base64
import bisect
import json
import math
import os

import numpy as np

from bioask import genes as bg
from bioask import interpret, loci

V = os.path.expanduser("~/Dev/GeneChords/viewer")
OUT = os.path.expanduser("~/Dev/GeneChords/results/tahoe/tahoe_noncoding_class_sweep_platematched.json")
SUMM = os.path.expanduser("~/Dev/GeneChords/cache/ixazomib")
CONTRASTS = [("bortezomib", "payload", "proteasome inhibitor"),
             ("ixazomib", "summary", "proteasome inhibitor"),
             ("ixazomib citrate", "summary", "proteasome inhibitor"),
             ("dexamethasone", "summary", "glucocorticoid"),
             ("tofacitinib", "summary", "JAK inhibitor")]
MIN_N = 12          # below this a fraction is not worth printing


def load(tag, kind):
    if kind == "payload":
        P = json.load(open(f"{V}/bortezomib_payload.json"))
        return (list(P["names"]),
                np.frombuffer(base64.b64decode(P["delta_exact"]), dtype=np.float32),
                np.frombuffer(base64.b64decode(P["mean_a"]), dtype=np.uint8).astype(float))
    z = np.load(f"{SUMM}/{tag.replace(' ', '_')}_sw480_summary.npz", allow_pickle=True)
    return list(z["genes"].astype(str)), z["delta"], z["mean_a"]


def hosts_of(biotype):
    """Genes whose span contains a `biotype` gene on the same strand.

    The same positional definition loci.snorna_hosts uses, opened up so the
    miRNA hosts can be asked the same question the snoRNA hosts were. A name
    pattern would not do: GAS5 is SNHG2 renamed and MIR4435-2HG is a host that
    the SNHG prefix misses entirely.
    """
    loci._load()
    small = {}
    for g in loci._G:
        if g["biotype"] == biotype:
            small.setdefault((g["chr"], g["strand"]), []).append(g["start"])
    for k in small:
        small[k].sort()
    out = set()
    for g in loci._G:
        if g["biotype"] == biotype or not g["name"]:
            continue
        arr = small.get((g["chr"], g["strand"]))
        if not arr:
            continue
        i = bisect.bisect_left(arr, g["start"])
        if i < len(arr) and arr[i] <= g["end"]:
            out.add(g["name"])
    return out


def fisher(a, b, c, d):
    """Two-sided Fisher exact. Written out because scipy is not installed here."""
    C = math.comb
    tot = C(a + b + c + d, a + c)
    obs = C(a + b, a) * C(c + d, c) / tot
    p = 0.0
    for i in range(0, a + b + 1):
        j = a + c - i
        if 0 <= j <= c + d:
            pr = C(a + b, i) * C(c + d, j) / tot
            if pr <= obs + 1e-12:
                p += pr
    return min(p, 1.0)


names0, _, _ = load(*CONTRASTS[0][:2])
# Detected in EVERY contrast, so each class is the same gene list in every arm.
# With per-contrast detection the arms silently test different populations:
# the campus extractions are deeper than the payload and pick up ~70 lncRNA
# snoRNA hosts against the payload's 43, and comparing those is comparing
# detection as much as response.
_det = None
for _t, _k, _ in CONTRASTS:
    _n, _, _m = load(_t, _k)
    assert _n == names0, f"{_t} has a different arrangement"
    _det = (_m > 0) if _det is None else (_det & (_m > 0))
COMMON = set(np.array(names0)[_det])
print(f"{len(COMMON):,} features detected in all {len(CONTRASTS)} contrasts")
print(f"{len(names0):,} features, arrangement shared across all five contrasts")

sno_h, mir_h = hosts_of("snoRNA"), hosts_of("miRNA")
print(f"{len(sno_h):,} snoRNA hosts, {len(mir_h):,} miRNA hosts (positional)")

bt = {n: (loci.locus(n) or {}).get("biotype", "") for n in names0}
span = {n: (loci.locus(n) or {}).get("span", 0) for n in names0}
named = {n: bool(bg.lookup(n)["name"]) for n in names0}

# The promoter status of every lncRNA, computed once and reused for all five
# drugs. This is the expensive pass: a bisect scan over a megabase each side.
lnc = [n for n in names0 if bt[n] == "lncRNA"]
print(f"{len(lnc):,} lncRNAs in the vocabulary, resolving promoter status ...",
      flush=True)
prom = {}
for i, n in enumerate(lnc):
    p = loci.shares_promoter(n)
    prom[n] = p["risk"] if p else "none"
    if (i + 1) % 5000 == 0:
        print(f"  {i + 1:,}", flush=True)
n_hi = sum(1 for v in prom.values() if v == "high")
print(f"  {n_hi:,} lncRNAs share a promoter with a coding gene at high risk")

CLASSES = {
    "lncRNA hosting a snoRNA":
        lambda n: bt[n] == "lncRNA" and n in sno_h,
    "lncRNA hosting a snoRNA, no coding neighbour":
        lambda n: bt[n] == "lncRNA" and n in sno_h and prom.get(n) == "none",
    "lncRNA hosting a snoRNA, shares a coding promoter":
        lambda n: bt[n] == "lncRNA" and n in sno_h and prom.get(n) == "high",
    "lncRNA hosting a miRNA":
        lambda n: bt[n] == "lncRNA" and n in mir_h,
    "lncRNA hosting neither, no coding neighbour":
        lambda n: (bt[n] == "lncRNA" and n not in sno_h and n not in mir_h
                   and prom.get(n) == "none"),
    "lncRNA sharing a coding promoter":
        lambda n: bt[n] == "lncRNA" and prom.get(n) == "high",
    "lncRNA with no HGNC name":
        lambda n: bt[n] == "lncRNA" and not named[n],
    "lncRNA over 250 kb":
        lambda n: bt[n] == "lncRNA" and span[n] > 250_000,
    "protein-coding hosting a snoRNA, ribosomal proteins removed":
        lambda n: (bt[n] == "protein_coding" and n in sno_h
                   and not n.startswith(("RPL", "RPS"))),
    "ribosomal proteins":
        lambda n: n.startswith(("RPL", "RPS")) and bt[n] == "protein_coding",
}

res = {"definition": "each class is a subset of one biotype, so the "
                     "biotype-matched null has non-members to draw on",
       "min_n": MIN_N, "contrasts": {}}

for tag, kind, note in CONTRASTS:
    names, dx, ma = load(tag, kind)
    assert names == names0, f"{tag} has a different arrangement"
    bgd = {"genes": names, "delta": dx.tolist(), "mean": ma.tolist()}
    idx = {n: i for i, n in enumerate(names)}
    print(f"\n{'=' * 72}\n{tag}  ({note})\n{'=' * 72}")
    print(f"{'class':<58} {'n':>4} {'up':>6} {'null':>6}")
    res["contrasts"][tag] = {"note": note, "classes": {}}
    for label, fn_ok in CLASSES.items():
        members = [n for n in names if n in COMMON and fn_ok(n)]
        if len(members) < MIN_N:
            continue
        r = interpret.class_test(members, bgd)
        if not r:
            continue
        up = sum(1 for g in members if dx[idx[g]] > 0)
        r["n_up"] = int(up)
        res["contrasts"][tag]["classes"][label] = r
        flag = " *" if abs(r["frac_up"] - r["frac_up_null"]) > 0.25 else ""
        print(f"{label:<58} {r['n']:>4} {r['frac_up']:>6.3f} "
              f"{r['frac_up_null']:>6.3f}{flag}")

    # The split that made the bortezomib result, tested the same way here.
    a = [n for n in names if n in COMMON and bt[n] == "lncRNA" and n in sno_h
         and prom.get(n) != "high"]
    b = [n for n in names if n in COMMON and bt[n] == "lncRNA" and n in sno_h
         and prom.get(n) == "high"]
    if len(a) >= 5 and len(b) >= 5:
        ua = sum(1 for g in a if dx[idx[g]] > 0)
        ub = sum(1 for g in b if dx[idx[g]] > 0)
        p = fisher(ua, len(a) - ua, ub, len(b) - ub)
        res["contrasts"][tag]["clean_vs_shared"] = {
            "clean_up": ua, "clean_n": len(a),
            "shared_up": ub, "shared_n": len(b), "fisher_p": round(p, 4)}
        print(f"\n  snoRNA hosts, no coding neighbour {ua}/{len(a)} up "
              f"against sharing a promoter {ub}/{len(b)} up, Fisher p = {p:.4f}")

json.dump(res, open(OUT, "w"), indent=2)
print(f"\nwrote {OUT}")
