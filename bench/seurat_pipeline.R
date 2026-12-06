#!/usr/bin/env Rscript
# Seurat parity pipeline — the R-side standard scRNA-seq comparator for DeepMapper.
#
# Mirrors bench/scanpy_baseline.py so the head-to-head is consistent across both
# ecosystems (docs/research/benchmarking-vs-scanpy-seurat.md). Reads a counts matrix +
# labels exported by pydeepmapper.io.export_for_seurat(), runs the canonical workflow
# (NormalizeData -> FindVariableFeatures -> ScaleData -> RunPCA -> FindNeighbors ->
# FindClusters -> FindAllMarkers), and writes clusters.csv + markers.csv. ARI/NMI vs the
# labels are computed Python-side (compare.py) for metric parity with the scanpy arm.
#
# Run with an env that has a WORKING Seurat install:
#   /opt/anaconda3/envs/SIngleCell/bin/Rscript bench/seurat_pipeline.R <indir> <outdir>
#
# NOTE (2026-06-20): the SIngleCell conda env currently FAILS to load SeuratObject — a
# Matrix/SeuratObject ABI mismatch (Matrix 1.7.3 + SeuratObject built for R 4.4.3, env R
# 4.4.0). Fix before use, e.g. in that env: install.packages("Matrix", type="source")
# and reinstall SeuratObject/Seurat against R 4.4.0, OR create a fresh R/Seurat env. The
# scanpy arm (bench/scanpy_baseline.py) is the validated primary comparator meanwhile.
# where <indir> holds counts.csv (rows = cells, cols = genes; header = gene names,
# first column = cell id) and labels.csv (cell,label).

suppressMessages({ library(Seurat); library(Matrix) })

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) stop("usage: seurat_pipeline.R <indir> <outdir>")
indir <- args[[1]]; outdir <- args[[2]]
dir.create(outdir, showWarnings = FALSE, recursive = TRUE)

# defaults matched to the methodology doc
n_var   <- if (length(args) >= 3) as.integer(args[[3]]) else 2000
n_pcs   <- if (length(args) >= 4) as.integer(args[[4]]) else 50
res     <- if (length(args) >= 5) as.numeric(args[[5]]) else 0.5
n_mark  <- if (length(args) >= 6) as.integer(args[[6]]) else 25

counts <- read.csv(file.path(indir, "counts.csv"), row.names = 1, check.names = FALSE)
labels <- read.csv(file.path(indir, "labels.csv"))                 # columns: cell,label

# Seurat wants genes x cells
mat <- t(as.matrix(counts))
obj <- CreateSeuratObject(counts = mat)

obj <- NormalizeData(obj, verbose = FALSE)
obj <- FindVariableFeatures(obj, selection.method = "vst",
                            nfeatures = min(n_var, nrow(obj)), verbose = FALSE)
obj <- ScaleData(obj, verbose = FALSE)
obj <- RunPCA(obj, npcs = min(n_pcs, ncol(obj) - 1), verbose = FALSE)
obj <- FindNeighbors(obj, dims = 1:min(10, n_pcs), verbose = FALSE)
obj <- FindClusters(obj, resolution = res, verbose = FALSE)

clusters <- data.frame(cell = colnames(obj),
                       cluster = as.integer(Idents(obj)) - 1L)
write.csv(clusters, file.path(outdir, "clusters.csv"), row.names = FALSE)

# DE markers per cluster (parity with scanpy rank_genes_groups)
markers <- FindAllMarkers(obj, only.pos = TRUE, min.pct = 0.1,
                          logfc.threshold = 0.25, verbose = FALSE)
if (nrow(markers) > 0) {
  markers <- do.call(rbind, lapply(split(markers, markers$cluster), function(d) {
    head(d[order(-d$avg_log2FC), ], n_mark)
  }))
}
write.csv(markers, file.path(outdir, "markers.csv"), row.names = FALSE)

# variable-feature list so Python can compute the "dropped_by_hvg" metric for Seurat too
write.csv(data.frame(gene = VariableFeatures(obj)),
          file.path(outdir, "variable_features.csv"), row.names = FALSE)

cat(sprintf("Seurat done: %d cells, %d clusters, %d variable features -> %s\n",
            ncol(obj), length(unique(Idents(obj))), length(VariableFeatures(obj)), outdir))
