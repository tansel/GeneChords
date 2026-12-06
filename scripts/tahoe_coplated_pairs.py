"""Which drug pairs on SW480 can actually be compared to each other?

A drug-versus-drug contrast only means something if both arms were processed
together. Fedratinib and tofacitinib are both JAK inhibitors and looked like
the ideal same-mechanism pair, but tofacitinib sits on plates 4, 5, 6 and 14
while fedratinib is on 10, 11 and 12, so drug is perfectly aliased with plate
and no analysis can separate the two. That pair is unusable and we only found
out after building it.

This enumerates every pair that is not unusable for that reason: same
mechanism by the atlas's own moa-fine label, at least one shared plate, and
enough SW480 cells on both sides.

The plate map is per drug rather than per drug and line, because the platform
pools all fifty lines into shared wells. So a drug's plates are the plates its
SW480 cells sit on, and two drugs sharing a plate were handled together.

Ranked by the smaller of the two cell counts, since that is what bounds the
contrast.
"""
import json
import sys

import pandas as pd

M = "/media/tansel/PHEAVEN2/Tahoe-100M/metadata"
G = "/media/tansel/PHEAVEN2/GeneChords"
LINE = "CVCL_0546"
MIN_CELLS = int(sys.argv[1]) if len(sys.argv) > 1 else 500

samples = pd.read_parquet(f"{M}/sample_metadata.parquet")
drugs = pd.read_parquet(f"{M}/drug_metadata.parquet")
cand = pd.read_csv(f"{G}/candidate_contrasts.csv")
sw = cand[cand["cell_line"] == LINE][["drug", "cells", "targets", "moa-fine"]]
sw = sw.groupby("drug", as_index=False).agg(
    {"cells": "max", "targets": "first", "moa-fine": "first"})

plates = (samples.groupby("drug")["plate"]
          .agg(lambda s: frozenset(s.unique())).to_dict())
moa = dict(zip(drugs["drug"], drugs["moa-fine"]))
tgt = dict(zip(drugs["drug"], drugs["targets"]))
cells = dict(zip(sw["drug"], sw["cells"]))

have = [d for d in cells if d in plates and cells[d] >= MIN_CELLS]
print(f"{len(cells)} drugs on SW480 in the candidate table, "
      f"{len(have)} with a plate map and at least {MIN_CELLS} cells")

# how many plates does each drug occupy, and how often do drugs share one
n_plates = pd.Series({d: len(plates[d]) for d in have})
print(f"plates per drug: median {n_plates.median():.0f}, "
      f"range {n_plates.min()} to {n_plates.max()}")

rows = []
for i, a in enumerate(have):
    for b in have[i + 1:]:
        shared = plates[a] & plates[b]
        if not shared:
            continue
        same_moa = (str(moa.get(a)) == str(moa.get(b))
                    and str(moa.get(a)) not in ("nan", "None", "unclear"))
        ta, tb = str(tgt.get(a, "")), str(tgt.get(b, ""))
        sa = {x.strip() for x in ta.split(",") if x.strip() and x != "nan"}
        sb = {x.strip() for x in tb.split(",") if x.strip() and x != "nan"}
        shared_t = sorted(sa & sb)
        if not (same_moa or shared_t):
            continue
        rows.append({"drug_a": a, "drug_b": b,
                     "moa": moa.get(a) if same_moa else "",
                     "shared_targets": ",".join(shared_t),
                     "shared_plates": len(shared),
                     "cells_a": int(cells[a]), "cells_b": int(cells[b]),
                     "min_cells": int(min(cells[a], cells[b]))})

df = pd.DataFrame(rows).sort_values(
    ["min_cells", "shared_plates"], ascending=False).reset_index(drop=True)
print(f"\n{len(df)} pairs share a plate AND a mechanism or a target\n")
if len(df):
    show = df.head(25).copy()
    show["moa"] = show["moa"].str.slice(0, 26)
    show["shared_targets"] = show["shared_targets"].str.slice(0, 20)
    print(show.to_string(index=False))
df.to_csv(f"{G}/results/tahoe_coplated_pairs.csv", index=False)
json.dump({"line": LINE, "min_cells": MIN_CELLS, "n_pairs": len(df),
           "note": "same moa-fine or a shared target, at least one shared plate, "
                   "both arms above the cell floor. A pair absent here cannot be "
                   "compared drug against drug without confounding batch.",
           "top": df.head(40).to_dict("records")},
          open(f"{G}/results/tahoe_coplated_pairs.json", "w"), indent=2)
print(f"\nwrote results/tahoe_coplated_pairs.csv and .json")
