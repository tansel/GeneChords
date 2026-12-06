#!/bin/bash
# E12b: PepQuery 2.0.2 searches as registered in results/sorf/PREREG.md ("E12b").
# Novel-peptide mode (-s 1), protein input, GENCODE v45 proteins as reference, defaults otherwise
# (trypsin, 2 missed cleavages, 7 to 45 residues, HyperScore, 10,000 random peptides), fast mode.
# PepQueryDB datasets bring their own parameter set; ImmPRes is indexed locally and searched with
# MS1_H_MS2_H_LF. PepQuery writes each run's results to a subfolder named after the dataset and removes the
# downloaded spectral index itself, so nothing is deleted here.
# Runs on gpucampus1 in tmux "e12pq". The CD8 x Deep_29 run (runs/test_cd8_deep29) ran first, by hand.
set -u
export PATH=$HOME/miniconda3/envs/pepquery/bin:$PATH
E=/media/tansel/SSDExtea/e12
JAR=$E/pepquery-2.0.2/pepquery-2.0.2.jar
REF=$E/ref/gencode.v45.pc_translations.fa
cd $E/runs
run() {  # query outdir data-args...
  q=$1; o=$2; shift 2
  for try in $(seq 1 48); do
    [ -n "$(find "$o" -name psm_rank.txt -size +0 2>/dev/null)" ] && { echo "$(date +%T) done $o"; return; }
    echo "$(date +%T) start $o try $try"
    nice -n 10 java -Xmx24g -jar $JAR -i $E/query/${q}_query.fa -t protein -s 1 -db $REF -fast -cpu 8 -o "$o" "$@" > "$o.log" 2>&1
    echo "$(date +%T) end $o exit $? psm_rank $(find "$o" -name psm_rank.txt -exec cat {} + 2>/dev/null | wc -l) s3_403 $(grep -c '403 Forbidden' $o.log)"
    [ -n "$(find "$o" -name psm_rank.txt -size +0 2>/dev/null)" ] && return
    # The PepQueryDB bucket refused this box with S3 403 from 6 November 10:17, after the Deep_29 index came
    # down, so a failed run waits half an hour and tries again.
    mv "$o.log" "$o.try$try.log"; rm -rf "$o"; sleep 1800
  done
  echo "$(date +%T) gave up $o"
}
# ImmPRes is local, so it goes first.
# Its index is built in tmux e12idx by BuildMSlibrary, which touches immpres/index.done.
while [ ! -f $E/immpres/index.done ]; do sleep 120; done
run cd8 cd8_immpres -ms $E/immpres/index -p MS1_H_MS2_H_LF
run sw480 sw480_ccle -b CCLE_proteome_MSV000085836
run sw480 sw480_cptac_pnnl -b CPTAC_Prospective_Colon_PNNL_Proteome_PDC000116
run sw480 sw480_cptac_vu -b CPTAC_Prospective_Colon_VU_Proteome_PDC000109
run sw480 sw480_cptac_tcga -b CPTAC_TCGA_Colon_Cancer_Proteome_PDC000111
touch $E/runs/ALL_DONE
