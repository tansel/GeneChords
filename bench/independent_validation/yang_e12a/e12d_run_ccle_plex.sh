#!/bin/bash
# E12d: convert one CCLE plex to mzML and search it with Sage (PREREG E12d). Usage: e12d_run_ccle_plex.sh 10
set -e
P=$1; R=/media/tansel/FastData/e12d; RAW=$R/raw/ccle; MZ=$R/mzml/ccle_p$P; OUT=$R/runs/ccle_p$P
source ~/miniconda3/etc/profile.d/conda.sh; conda activate e12raw
mkdir -p $MZ $OUT
# four conversions at a time (7 November 2026, 22:30: conversion was the slow step at about 18 minutes a plex)
ls $RAW/*_Prot_${P}_*.raw | xargs -P 4 -I{} bash -c 'b=$(basename {} .raw); [ -s '$MZ'/$b.mzML ] || thermorawfileparser -i {} -o '$MZ' -f 1 -L 1-3 > '$MZ'/$b.trfp.log 2>&1'
[ $(ls $MZ/*.mzML | wc -l) -eq $(ls $RAW/*_Prot_${P}_*.raw | wc -l) ]
sage --version > $OUT/sage_version.txt
nice -n 10 sage --disable-telemetry-i-dont-want-to-improve-sage -o $OUT --write-pin $R/e12d_sage_ccle.json $MZ/*.mzML > $OUT/sage.log 2>&1
echo "$(date +%T) ccle_p$P done" >> $R/runs/e12d.log
