#!/bin/bash
# Autonomous analysis queue for gpucampus1. Survives SSH loss: run under tmux.
# NOTE: tmux -t does PREFIX matching; always use -t=name for an exact match.
# A wait on "-t minpanel" once matched the waiting session itself ("minpanel2")
# and deadlocked for 8 hours.
# Each step logs separately, writes a STATUS line, and never blocks the next.
cd /media/tansel/PHEAVEN2/GeneChords || exit 1
PY=~/miniconda3/envs/tahoe/bin/python
ST=/media/tansel/PHEAVEN2/GeneChords/QUEUE_STATUS.txt
step () {                       # step <name> <logfile> <command...>
  local name="$1"; shift; local logf="$1"; shift
  echo "$(date -Is) START $name" >> "$ST"
  if "$@" >> "$logf" 2>&1; then echo "$(date -Is) OK    $name" >> "$ST"
  else echo "$(date -Is) FAIL  $name (see $logf)" >> "$ST"; fi
}
# wait for anything still running from the interactive session
while tmux has-session -t=minpanel2 2>/dev/null; do sleep 60; done
echo "$(date -Is) queue starting" >> "$ST"

step gse73578-fixed   gse73578_fixed.log   $PY -u tahoe_gse73578.py
step meaningful-set   meaningful_set.log   $PY -u tahoe_meaningful_set.py
step survey-NCI-H460  survey_h460.log      $PY -u tahoe_chord_survey_param.py CVCL_0459
step survey-PANC-1    survey_panc1.log     $PY -u tahoe_chord_survey_param.py CVCL_0480
step cdk-palbociclib  cdk_palbo.log        $PY -u tahoe_cdk_rb1_param.py palbociclib
step cdk-abemaciclib  cdk_abema.log        $PY -u tahoe_cdk_rb1_param.py Abemaciclib
echo "$(date -Is) queue finished" >> "$ST"
