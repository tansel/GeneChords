# Gene chords

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24893577.svg)](https://doi.org/10.5281/zenodo.24893577)

Analysis code for the gene chords work: sets of individually weak genes that
separate a cell state when read as a mean of signed z-scores. Two manuscripts
draw on this code, one on resting CD4+ T-cell states and one on drug response
in cancer cell lines. Both are in preparation.

A chord is a property of a gene set rather than a scoring method. Its members
are weak on their own, they move in both directions in the state of interest,
and a signed mean recovers what an unsigned mean cancels. If a fraction f of
equally sized members move against the majority, an unsigned mean keeps a
fraction 1 - 2f of the signed mean's shift, so the gain from signing grows as f
approaches one half.

## What is here, and what follows

This release carries the code. The result records, the run logs and the
provenance file that maps every reported number to the script and data that
produced it are held until the manuscripts are submitted, and will be added to
this repository and to its archive then.

| Path | Holds |
|---|---|
| `bench/` | T-cell analyses: rank bands, transfer across cohorts, highly variable gene retention, attribution and randomisation checks, the interferon positive control |
| `scripts/` | Cancer analyses on the Tahoe-100M atlas: the drug-response survey, the replicate-well floor, the KRAS allele panel, CDK4/6 inhibitors, cis coupling |
| `zappia/` | Re-analysis of Zappia et al. (2025) |
| `docs/` | Data sources, with accessions, versions and download dates |
| `data/rev1201/` | Cytoplasmic and mitochondrial ribosomal gene lists from HGNC |

## Input data is not included

Every input is public and none is redistributed here. Accessions, versions and
download dates are in `docs/data-sources.md`. The main ones are Tahoe-100M
(`tahoebio/Tahoe-100M` on Hugging Face), the OneK1K cohort through CELLxGENE,
Hao et al. CITE-seq (GSE164378), the Zheng et al. bead-sorted CD4+ populations,
and TCGA expression through UCSC Xena.

Several scripts expect a local copy of an atlas at a path set near the top of
the file. Those paths are from the machine the work ran on and need changing.

## Software

The analyses use DeepMapper and its `chords` module.

- Source: https://github.com/tansel/deepmapper
- Release v1.1.1, archived at [10.5281/zenodo.24892394](https://doi.org/10.5281/zenodo.24892394)
- Concept DOI, always the latest release: [10.5281/zenodo.20967454](https://doi.org/10.5281/zenodo.20967454)

```
pip install "git+https://github.com/tansel/deepmapper@v1.1.1"
```

The PyPI release of `pydeepmapper` is still at 1.0.2 and does not carry the
`chords` module, so install v1.1.1 from the tag above until PyPI catches up.

Some scripts pre-date the packaged module and carry their own implementation of
the same reading.

## Licence

Apache-2.0. See `LICENSE`.

## Citing

Until the manuscripts appear, cite this repository and the DeepMapper release
it depends on.

- This repository, v0.1.0: [10.5281/zenodo.24893578](https://doi.org/10.5281/zenodo.24893578)
- This repository, concept DOI, always the latest release: [10.5281/zenodo.24893577](https://doi.org/10.5281/zenodo.24893577)
- DeepMapper v1.1.1: [10.5281/zenodo.24892394](https://doi.org/10.5281/zenodo.24892394)
