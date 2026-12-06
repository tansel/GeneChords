#!/bin/bash
# Queue of 4 December 2026 for the cancer paper, unattended under tmux on gpucampus1:
#   lopo            grouped splits (C-C3): adagrasib by plate and well, vehicle across plates, survey by plate
#   braf-extract    one atlas scan: 13 lines, three RAF inhibitors and vehicle
#   braf-panel      BRAF V600E against wild type, signed transfer, reference rotation
#   triangle-extract one atlas scan: 11 lines, trametinib and RMC-6236
#   triangle        adagrasib, trametinib, RMC-6236 chords on one reference, crossed
#   survey-nulls    ten splits, permutation null and baselines for 379 drugs (C-C4, C-C5)
# Launch:  rsync -a scripts/tahoe_common.py scripts/tahoe_lopo.py scripts/tahoe_panel_extract.py \
#            scripts/tahoe_braf_panel.py scripts/tahoe_triangle.py scripts/tahoe_survey_nulls.py scripts/cc2_queue.sh \
#            gpucampus1:/media/tansel/PHEAVEN2/GeneChords/
#          ssh gpucampus1 'tmux new-session -d -s cc2 "bash /media/tansel/PHEAVEN2/GeneChords/cc2_queue.sh"'
# Fetch:   ./fetch_from_campus.sh
cd /media/tansel/PHEAVEN2/GeneChords || exit 1
PY=~/miniconda3/envs/tahoe/bin/python
ST=/media/tansel/PHEAVEN2/GeneChords/QUEUE_STATUS.txt
step () {
  local name="$1"; shift; local logf="$1"; shift
  echo "$(date -Is) START $name" >> "$ST"
  if "$@" >> "$logf" 2>&1; then echo "$(date -Is) OK    $name" >> "$ST"
  else echo "$(date -Is) FAIL  $name (see $logf)" >> "$ST"; fi
}
echo "$(date -Is) cc2 queue starting" >> "$ST"
step lopo              cc2_lopo.log              $PY -u tahoe_lopo.py
step braf-extract      cc2_braf_extract.log      $PY -u tahoe_panel_extract.py braf
step braf-panel        cc2_braf_panel.log        $PY -u tahoe_braf_panel.py
step triangle-extract  cc2_triangle_extract.log  $PY -u tahoe_panel_extract.py triangle
step triangle          cc2_triangle.log          $PY -u tahoe_triangle.py
step survey-nulls      cc2_survey_nulls.log      $PY -u tahoe_survey_nulls.py
echo "$(date -Is) cc2 queue finished" >> "$ST"
