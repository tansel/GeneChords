# Independent replication, full-length SMART-seq2 T cells (lncRNA-retaining)

Independent test of two claims on data the original (Zheng 10x) cannot address, because 10x droplet
data is 3'-biased and barely captures lncRNAs:

1. **Ribosomal easy-catch replication**, does ribosomal-protein expression alone separate T-cell
   states on a *different platform and cohort*? (Independent of the Zheng 10x result.)
2. **lncRNA discrimination**, do long non-coding RNAs carry T-cell-state signal that 10x would miss?
   (Sets up the lncRNA / de-novo angle, tying to `pydeepmapper.hybrid_assembly`.)

## Datasets (full-length SMART-seq2, lncRNAs retained)
Re-used by Luo et al. 2021 (*Genomics Proteomics Bioinformatics*, doi:10.1016/j.gpb.2021.02.006;
PMC8864193) to build a de-novo catalogue of **9,433 novel lncRNAs** in human T cells:

| GEO | Cancer | Reference | Cells |
|---|---|---|---|
| **GSE99254** | NSCLC | Guo et al. 2018, Nat Med | ~12,346 |
| **GSE98638** | HCC | Zheng et al. 2017, Cell | ~5,063 |
| **GSE108989** | CRC | Zhang et al. 2018, Nature | ~11,138 |

All are **SMART-seq2 full-length**, CD4+ and CD8+ T cells, with published cluster/cell-type
annotations and a gene-level **TPM matrix that includes annotated lncRNAs** (MALAT1, NEAT1, lincRNAs,
etc.), unlike 10x.

## Data reality
- **Raw** SMART-seq2 reads are ~7.5 TB total, not feasible to re-quantify here, and not needed for
  this test.
- **Processed gene-level TPM matrices** (GEO supplementary, tens of MB each) are sufficient: they
  carry ribosomal genes and annotated lncRNAs with cell-type labels.
- Luo et al.'s **novel** 9,433-lncRNA catalogue (the de-novo part) needs their resource or a re-quant;
  that is the *next* step if the annotated-lncRNA signal is promising. It is the published analogue of
  our `hybrid_assembly` de-novo step.

## Run
```bash
python bench/independent_validation/fetch_gse99254.py        # download + parse processed TPM + labels
python bench/independent_validation/independent_lncrna_replication.py --dataset GSE99254
```
`independent_lncrna_replication.py` runs, per dataset: full-gene vs **ribosomal-only** vs
**lncRNA-only** classification of the published T-cell states, each with repeated-CV CI + permutation
null (same protocol as `bench/ribosomal_validation.py`).

## Expected read-outs
- Ribosomal-only **above chance** here too → the easy-catch replicates independently (platform-robust).
- lncRNA-only **above chance** → lncRNAs carry state signal that 10x discards; motivates the de-novo
  step on the raw data for the novel catalogue.
