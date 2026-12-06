# RNA Bench: source overview

Source: `~/Dev/deepmapper/bench` (the DeepMapper benchmark suite). Captured 2026-07-17.

## What it is

RNA Bench is the set of analysis drivers that reproduce the figures and the
quantitative claims in the DeepMapper single-cell RNA-seq papers. Each script
consumes a public dataset (10x or SMART-seq2 T-cell data), runs the DeepMapper
attribution pipeline or a matched control, and writes a JSON or CSV result. A
`docs/REPRODUCIBILITY.md` in the upstream repo maps every figure and result to
the script that produces it.

The scripts are research drivers, not part of the importable `pydeepmapper`
package. The intended flow is: install the package, fetch the public data with
`scripts/download_data.sh`, then run a script from the repo root so the relative
data paths resolve.

## What it measures

The central claim under test is that cell identity is carried by a "gene chord",
a linear combination of many genes, rather than by a few marker genes. The
benchmark stresses that claim from several sides:

- Separability with statistics: cross-validated accuracy plus a permutation null
  (confidence interval and p-value) for each classification task, so headline
  accuracies rest on more than one split.
- The ribosomal "easy catch": whether ribosomal-protein genes alone (RPL/RPS/MRP
  families) separate cell states, which would make a coordinated ribosomal
  programme a general axis of cell identity.
- Architecture ablation: linear vs MLP vs the small CNN backbone, to test whether
  the convolution matters or the contribution is the no-filtering plus
  attribution pipeline.
- Selection-bias control: gene selection done inside the cross-validation loop,
  on the train split only, so held-out AUC carries no leakage from test into
  feature choice.
- Determinism and passes: whether the linear path is reproducible and whether
  multiple attribution passes change the recovered genes.
- Non-coding chords: whether a linear combination of lncRNAs alone separates a
  state above the best single lncRNA, including a GENCODE biotype-defined set.
- Antisense enrichment: whether the top state-discriminating lncRNAs are enriched
  for natural antisense transcripts, with a null model and a co-quantification
  control.
- Cross-species: a full CNN plus integrated-gradients run on mouse naive vs TEM
  CD4 cells, to see if the ribosomal module is recovered de novo.
- Disease relevance: tumour-infiltrating (TIL) vs blood CD8 T cells, evaluated
  with the patient held out, and whether a learned exhaustion chord beats a
  standard multi-marker exhaustion score.

## Structure

Top level (`bench/`):

- `README.md`, setup and run instructions.
- `ribosomal_validation.py`, Fig 1: statistical validation plus the
  ribosomal-only separability catch.
- `hvg_ribosomal_rank.py`, Fig 2: where the memory-defining ribosomal genes fall
  in highly-variable-gene selection.
- `review_controls.py`, CPU/sklearn controls: ribosomal gene count reconciled to
  the 186-gene definition, supervised-after-PCA, and the depth/library-size
  confound.
- `backbone_headtohead.py`, linear vs MLP vs CNN backbone comparison with
  cross-backbone Jaccard of the top attributed genes.
- `passes_and_determinism.py`, determinism of the linear path and the effect of
  1 vs 3 attribution passes on linear and CNN backbones.
- `gene_chord_honest.py`, selection-bias-free chord AUC with gene selection on
  the train split only.
- `ncrna_chord.py`, all-ncRNA chord on GSE99254 (SMART-seq2 T cells).
- `ncrna_chord_biotype.py`, the same test on a GENCODE biotype-defined lncRNA set.
- `mouse_dm_run.py`, full DeepMapper CNN plus integrated gradients on mouse naive
  vs TEM CD4 (SCP490).
- `mouse_phase2_dpt.py`, effectorness control for the mouse signal using scanpy
  diffusion pseudotime.

`c5_kang/`:

- `c5_kang_analysis.py`, stimulated vs unstimulated, shared-genes-only, on Kang
  2018 (GSE96583 batch 2), control vs IFN-beta.
- `c5_kang_donor_isg.py`, donor/batch control for the interferon signature.

`independent_validation/`:

- `lncrna_antisense.py`, whether state-discriminating lncRNAs are enriched for
  natural antisense transcripts of canonical T-cell genes and co-vary with the
  sense partner.
- `antisense_enrichment_null.py`, null model for the antisense-fraction claim.
- `antisense_overlap_control.py`, co-quantification control standing in for a
  strand-aware re-quant that is not feasible on unstranded SMART-seq2 data.
- `exhaustion_til_vs_blood.py`, TIL vs blood CD8, patient held out.
- `exhaustion_vs_score.py`, whether the learned exhaustion chord adds value over
  a standard multi-marker score.

## Datasets referenced

Public single-cell RNA-seq sets: 10x CD4 and PBMC T-cell subsets (helper, Treg,
naive, memory, cytotoxic), GSE99254 (full-length SMART-seq2 T cells), GSE96583
(Kang 2018 IFN-beta stimulation), and mouse SCP490 (Elyahu naive vs TEM CD4).
Raw data is fetched out of band and is not copied into this project.

## Environment

GPU steps (DeepMapper training and attribution) want torch with Apple MPS or
CUDA. The sklearn-only controls run on CPU in seconds. A typical MPS invocation:
`PYTORCH_ENABLE_MPS_FALLBACK=1 python bench/review_controls.py`.
