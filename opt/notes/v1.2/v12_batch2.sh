#!/bin/bash
# v1.2 batch 2: does attitude6 keep improving beyond 6 iterations?
cd ~/SamsungPRISM_FiveBlindSeconds/opt
PY=../.venv/bin/python
H=harness/fbsopt.py
SRC=src/main_v12.py
for it in 10 20; do
  $PY $H new V12-01-attit$it --src $SRC --config "{\"set\": {\"CFG\": {\"att_iters\": $it}}}" --title "attitude6 iterations capped at $it" --hypothesis "accuracy: the spline bias has not converged after 6 passes (62/88 EuRoC missions hit the cap)" --parent RC-1.1.0c
  $PY $H run V12-01-attit$it --set DEV --procs 11 > /dev/null 2>&1
  $PY $H compare V12-01-attit$it --set DEV --ref RC-1.1.0c | head -9
done
$PY -c "
import json, collections
for c in ('V12-01-attit10','V12-01-attit20'):
    r = json.load(open('candidates/%s/results_DEV.json' % c))['missions']
    print(c, sorted(collections.Counter(x['info'].get('att_it') for x in r if x['dataset']=='EuRoC').items()))
"
