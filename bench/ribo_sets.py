"""Ribosomal gene sets for the 1 December 2026 revision runs.

RIBO_SET picks the set (environment variable):
  prefix  the paper's original rule ^(RPL|RPS|MRPL|MRPS|RPLP|FAU), which also catches
          mitoribosomal genes, RPS6K kinases, antisense and readthrough loci, pseudogenes
  cyto    HGNC "L ribosomal proteins" and "S ribosomal proteins" groups (89 genes)
  mito    HGNC mitochondrial ribosomal protein groups (82 genes)
The HGNC lists are data/rev1201/{cyto,mito}_ribo_hgnc.txt, built from
data/sorf/hgnc/hgnc_complete_set.txt (downloaded 17 October 2026).
Matching is on the symbol, case-insensitive. Symbols in an older reference that HGNC
has renamed will not match; ribo_report() lists the HGNC genes the dataset lacks.
"""
from __future__ import annotations
import os, re
import numpy as np

PREFIX = re.compile(r"^(RPL|RPS|MRPL|MRPS|RPLP|FAU)", re.I)
_HERE = os.path.dirname(os.path.abspath(__file__))
_DATA = os.path.join(_HERE, "..", "data", "rev1201")


def ribo_set() -> str:
    s = os.environ.get("RIBO_SET", "prefix")
    if s not in ("prefix", "cyto", "mito"):
        raise SystemExit(f"RIBO_SET must be prefix, cyto or mito, got {s}")
    return s


def _hgnc(name):
    with open(os.path.join(_DATA, f"{name}_ribo_hgnc.txt")) as fh:
        return {l.strip().upper() for l in fh if l.strip()}


def ribo_mask(genes) -> np.ndarray:
    s = ribo_set()
    g = [str(x) for x in genes]
    if s == "prefix":
        return np.array([bool(PREFIX.match(x)) for x in g])
    want = _hgnc(s)
    return np.array([x.upper() in want for x in g])


def ribo_report(genes) -> dict:
    s = ribo_set()
    m = ribo_mask(genes)
    out = {"ribo_set": s, "n_matched": int(m.sum())}
    if s != "prefix":
        have = {str(x).upper() for x in genes}
        out["hgnc_missing_from_data"] = sorted(_hgnc(s) - have)
    return out


def suffix() -> str:
    s = ribo_set()
    return "" if s == "prefix" else f"_{s}"
