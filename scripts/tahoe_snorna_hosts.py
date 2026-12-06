"""Do snoRNA host genes rise under bortezomib more than matched genes do?

Reading the non-coding selection by eye, eight of the nine snoRNA host genes
present moved up, including ZFAS1 and GAS5 at the third and fourth largest
positive deltas in the whole class. That is the kind of pattern that is either
a real coordinated response or a consequence of what the eye was shown, and it
cannot be told apart without a background.

THE DEFINITION IS POSITIONAL, NOT BY NAME. "SNHG" is a naming convention. It
misses GAS5, which is SNHG2 by another name, and ZFAS1, which hosts SNORD12,
12B and 12C, and it would silently include anything renamed into the family. A
gene is called a host here if a snoRNA gene lies inside its span on the same
strand, taken from Ensembl. That also catches the protein-coding hosts such as
RPL13A and EIF4A2, which matters: if only the lncRNA hosts move, the effect is
about being a lncRNA rather than about hosting a snoRNA, and splitting the
class is the only way to see that.

THE NULL IS MATCHED, because hosts are well expressed and well detected, and
abundance alone predicts which genes surface in this data. Each host is
compared against non-hosts matched on detection rate and mean expression, the
same construction the antisense-neighbour test used. Two readouts, because
they can disagree: the fraction moving up, and the size of the move. Eight of
nine on direction alone is only about p = 0.02; the magnitudes are the
stronger claim if they hold.

Runs locally off the viewer payload, which already carries exact deltas, exact
AUCs and per-gene means for all 62,710 features. No matrix needed.
"""
import base64
import json
import os

import numpy as np

from bioask import interpret, loci

VIEW = os.path.expanduser("~/Dev/GeneChords/viewer/bortezomib_payload.json")
OUT = os.path.expanduser("~/Dev/GeneChords/results/tahoe/tahoe_snorna_hosts.json")

# The host definition and the matched null both come from bioask now, rather
# than being built here. They were built here first, and the two copies drifted:
# this file kept the LAST biotype for a symbol that appears twice in the
# annotation and bioask keeps the first, which put one gene in a different class
# and made the lncRNA host figure read 0.595 here and 0.605 there. One
# implementation cannot disagree with itself.
P = json.load(open(VIEW))
names = list(P["names"])
dx = np.frombuffer(base64.b64decode(P["delta_exact"]), dtype=np.float32)
ax = np.frombuffer(base64.b64decode(P["auc_exact"]), dtype=np.float32)
ma = np.frombuffer(base64.b64decode(P["mean_a"]), dtype=np.uint8).astype(float)
idx = {n: i for i, n in enumerate(names)}
bgd = {"genes": names, "delta": dx.tolist(), "mean": ma.tolist()}

hosts = loci.snorna_hosts()
bt = {n: (loci.locus(n) or {}).get("biotype", "") for n in names}
det = [n for n in names if ma[idx[n]] > 0]
host_det = [n for n in det if n in hosts]
print(f"{len(hosts):,} snoRNA host genes in the annotation, "
      f"{len(host_det):,} detected in this contrast")

GROUPS = {
    "all hosts": lambda n: n in hosts,
    "lncRNA hosts": lambda n: n in hosts and bt[n] == "lncRNA",
    "protein-coding hosts": lambda n: n in hosts and bt[n] == "protein_coding",
    "protein-coding hosts, no RP": lambda n: (n in hosts
                                              and bt[n] == "protein_coding"
                                              and not n.startswith(("RPL", "RPS"))),
}

res = {"definition": "a gene whose span contains a snoRNA on the same strand, "
                     "from GENCODE via bioask.loci.snorna_hosts; not the SNHG "
                     "name pattern",
       "null": "bioask.interpret.class_test, matched on abundance and biotype",
       "n_host_genes": len(hosts), "groups": {}, "per_gene": []}

for label, ok in GROUPS.items():
    members = [n for n in det if ok(n)]
    if len(members) < 5:
        print(f"skip {label}: only {len(members)} detected")
        continue
    r = interpret.class_test(members, bgd)
    if not r:
        print(f"skip {label}: no matched null available")
        continue
    r["median_delta"] = round(float(np.median([dx[idx[n]] for n in members])), 4)
    res["groups"][label] = r
    print(f"\n{label} (n={r['n']}):")
    print(f"   fraction up   {r['frac_up']:.3f}   matched null {r['frac_up_null']:.3f}")
    print(f"   mean delta   {r['mean_delta']:+.4f}   matched null "
          f"{r['mean_delta_null']:+.4f}")

top = sorted(host_det, key=lambda n: -abs(dx[idx[n]]))[:25]
res["per_gene"] = [{"gene": n, "biotype": bt[n],
                    "delta": round(float(dx[idx[n]]), 4),
                    "auc": round(float(ax[idx[n]]), 4)} for n in top]
print("\nstrongest hosts by |delta|:")
for r in res["per_gene"][:12]:
    print(f"   {r['gene']:16s} {r['biotype']:16s} {r['delta']:+.3f}  AUC {r['auc']:.3f}")

json.dump(res, open(OUT, "w"), indent=2)
print(f"\nwrote {OUT}")
