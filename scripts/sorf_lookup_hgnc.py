"""E4b: the E4 lookup rerun with retired T-cell symbols bridged through HGNC.

Amendment 1 in results/sorf/PREREG.md. E4 left 36 of the 230 T-cell lncRNAs
unmapped because their 2018 symbols are absent from GENCODE v45 and v50. This
imports sorf_lookup.py unchanged (its sha256 is logged with the
pre-registration), widens its symbol bridge with sorf_hgnc.extend(), and runs
the same main(). A retired symbol joins the bridge only if its current HGNC entry
is still a long non-coding RNA: a T-cell "lncRNA" that HGNC now lists as
protein-coding or as a pseudogene is left out of the universe and reported in
hgnc_reclassified_tcell instead, since the lookup compares lncRNAs with lncRNAs.
The E4 output is kept: the new run is written to sorf_lookup_hgnc.json and the
original sorf_lookup.json is restored.

Run: python3 sorf_lookup_hgnc.py
"""
import json, os, shutil, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sorf_lookup as e4  # noqa: E402
import sorf_hgnc  # noqa: E402

orig = f"{e4.R}/sorf_lookup.json"
keep = f"{e4.R}/sorf_lookup.e4.json"
shutil.copy2(orig, keep)
before = set(e4.sym2id)
added = sorf_hgnc.extend(e4.sym2id)
reclassified = {}
for s, v in list(added.items()):
    if v[3] != ["RNA, long non-coding"]:
        del e4.sym2id[s]
        reclassified[s] = added.pop(s)
e4.log(f"HGNC: {len(added):,} retired symbols added to the bridge")
e4.main()
out = f"{e4.R}/sorf_lookup_hgnc.json"
res = json.load(open(orig))
res["task"] += " (E4b: retired symbols bridged through HGNC, PREREG amendment 1)"
e2 = json.load(open(f"{e4.R}/tcell_lncrna_candidates.json"))
res["hgnc_bridged_tcell"] = {g: added[g.upper()] for g in e2["universe"]
                             if g.upper() not in before and g.upper() in added}
res["hgnc_reclassified_tcell"] = {g: reclassified[g.upper()] for g in e2["universe"]
                                  if g.upper() in reclassified}
json.dump(res, open(out, "w"), indent=1)
shutil.move(keep, orig)
e4.log(f"wrote {out}; E4 output restored; {len(res['hgnc_bridged_tcell'])} T-cell symbols bridged")
