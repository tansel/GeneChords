"""One scan of the atlas for a named panel. Writes cache/panel_<name>/<cvcl>__<drug>_X.npz.

braf:     seven BRAF V600E lines and six BRAF wild-type lines (the KRAS-mutant lines of the
          adagrasib panel) under vemurafenib, dabrafenib, encorafenib and vehicle.
triangle: the eleven adagrasib panel lines under trametinib and RMC-6236 (vehicle cells come
          from cache/adagrasib).

Run: ~/miniconda3/envs/tahoe/bin/python tahoe_panel_extract.py braf|triangle
"""
import json, sys
sys.path.insert(0, "/media/tansel/PHEAVEN2/GeneChords")
from tahoe_common import OUTD, cellosaurus_ids, extract_panel, log  # noqa: E402

PANELS = {
    "braf": {"groups": {"V600E": ["HT-29", "C32", "SW1417", "RKO", "LOX-IMVI", "RPMI-7951", "COLO 205"],
                        "BRAF-wt": ["NCI-H460", "SW480", "LoVo", "HOP62", "PANC-1", "NCI-H2030"]},
             "drugs": ["Vemurafenib", "Dabrafenib", "Encorafenib", "DMSO_TF"], "cap": 6000},
    "triangle": {"groups": {"G12C": ["HOP62", "MIA PaCa-2", "NCI-H2030", "NCI-H1792", "NCI-H23"],
                            "other": ["SW480", "NCI-H460", "PANC-1", "LoVo", "Hs 766T", "A549"]},
                 "drugs": ["Trametinib", "RMC-6236"], "cap": 10000},
}
name = sys.argv[1]
spec = PANELS[name]
names = [n for g in spec["groups"].values() for n in g]
ids = cellosaurus_ids(names)
cdir = f"{OUTD}/cache/panel_{name}"
extract_panel(cdir, [ids[n] for n in names], spec["drugs"], spec["cap"])
json.dump({"groups": spec["groups"], "ids": ids, "drugs": spec["drugs"], "cap": spec["cap"]},
          open(f"{cdir}/panel.json", "w"), indent=2)
log(f"PANEL {name} EXTRACT COMPLETE")
