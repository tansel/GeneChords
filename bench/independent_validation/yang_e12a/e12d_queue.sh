#!/bin/bash
# E12d queue on gpucampus1 (PREREG E12d and its 7 November note). Waits for plex 10, applies the technical gate,
# then fetches, converts and searches the other 41 CCLE plexes one at a time, fetching the next plex while the
# current one searches, and deletes each plex's raw and mzML files once its results exist. Ends with the summary.
R=/media/tansel/FastData/e12d; L=$R/runs/e12d.log; LIST=$R/e12d_ccle_raw_files.txt
URL=ftp://massive-ftp.ucsd.edu/v03/MSV000085836/raw/raw
PY=/home/tansel/miniconda3/envs/riboseq/bin/python
log() { echo "$(date '+%F %T') $*" >> $L; }
free_gb() { df --output=avail -B1G $R | tail -1 | tr -d ' '; }

fetch() {  # fetch plex $1 (two digits), check every size against the MassIVE listing
  local P=$1 n sz ok=1
  while [ "$(free_gb)" -lt 60 ]; do sleep 300; done
  for n in $(awk -v p="_Prot_${P}_" 'index($2,p){print $2}' $LIST); do
    sz=$(awk -v f=$n '$2==f{print $1}' $LIST)
    for t in 1 2 3 4 5 6; do
      [ "$(stat -c %s $R/raw/ccle/$n 2>/dev/null)" = "$sz" ] && break
      curl -s --ssl-reqd --retry 3 -C - -o $R/raw/ccle/$n $URL/$n || sleep 120
    done
    [ "$(stat -c %s $R/raw/ccle/$n 2>/dev/null)" = "$sz" ] || ok=0
  done
  [ $ok = 1 ] && touch $R/raw/ccle/p$P.fetched || touch $R/raw/ccle/p$P.fetchfail
}

clean() {  # delete a searched plex's raw and mzML files (MassIVE keeps the originals)
  local P=$1
  for n in $(awk -v p="_Prot_${P}_" 'index($2,p){print $2}' $LIST); do rm -f /media/tansel/FastData/e12d/raw/ccle/$n; done
  rm -rf /media/tansel/FastData/e12d/mzml/ccle_p$P
  log "ccle_p$P raw and mzML deleted, free_GB $(free_gb)"
}

search() {  # convert and search plex $1, one retry
  local P=$1
  for t in 1 2; do
    $R/e12d_run_ccle_plex.sh $P > $R/runs/ccle_p$P.out 2>&1
    [ -s $R/runs/ccle_p$P/results.sage.tsv ] && return 0
    log "ccle_p$P search try $t failed"
  done
  return 1
}

log "queue start"
until grep -q "ccle_p10 done" $L 2>/dev/null || ! tmux has-session -t e12d 2>/dev/null; do sleep 60; done
sleep 5
GATE=$($PY -I - <<'PYEOF'
import csv, glob
R = "/media/tansel/FastData/e12d/runs/ccle_p10"
try:
    n = sum(1 for r in csv.DictReader(open(f"{R}/results.sage.tsv"), delimiter="\t")
            if r["label"] == "1" and float(r["spectrum_q"]) <= 0.01)
except Exception as e:
    print(f"FAIL no results ({e})"); raise SystemExit
tmt = glob.glob(f"{R}/tmt.tsv")
nz = 0
if tmt:
    for r in csv.DictReader(open(tmt[0]), delimiter="\t"):
        if any(k.startswith("tmt") and float(v or 0) > 0 for k, v in r.items()):
            nz += 1
            if nz > 100: break
print(("PASS" if n >= 10000 and nz > 0 else "FAIL"), f"target_psms_q01 {n} tmt_rows_nonzero {nz}")
PYEOF
)
log "gate plex 10: $GATE"
case "$GATE" in PASS*) ;; *) touch $R/runs/GATE_FAIL; log "queue stopped at the gate"; exit 1;; esac
clean 10

PLEXES=$(seq -f %02g 1 42 | grep -v '^10$')
set -- $PLEXES
fetch $1
while [ $# -gt 0 ]; do
  P=$1; shift
  [ -n "$1" ] && { fetch $1 & FPID=$!; }
  if [ -e $R/raw/ccle/p$P.fetched ]; then
    if search $P; then log "ccle_p$P searched"; clean $P; else log "ccle_p$P FAILED, raw kept"; fi
  else
    log "ccle_p$P fetch failed, skipped"
  fi
  [ -n "$FPID" ] && wait $FPID; FPID=
done
cd /media/tansel/PHEAVEN2/GeneChords && $PY -I bench/independent_validation/yang_e12a/e12d_summarise.py > $R/runs/summary.out 2>&1
log "queue done, summary exit $?"
touch $R/runs/ALL_DONE
