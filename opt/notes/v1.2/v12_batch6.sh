#!/bin/bash
# v1.2 batch 6: incremental correction inside the gyro-bias iterations (regressors and tilt drift with consistent heading)
cd ~/SamsungPRISM_FiveBlindSeconds/opt
PY=../.venv/bin/python
H=harness/fbsopt.py
SRC=src/main_v12.py
$PY $H new V12-00e-identity --src $SRC --config '{}' --title "v1.2 dev build e (incr in iterations, off)" --hypothesis "identity" --parent RC-1.1.0c
$PY $H run V12-00e-identity --set DEV --procs 11 > /dev/null 2>&1
$PY $H compare V12-00e-identity --set DEV --ref RC-1.1.0c | head -2
for cfg in "incrit6:{\"att_incr\": 1, \"att_incr_iter\": 1, \"att_incr_blk\": 2048}" \
           "incrit6v:{\"att_incr\": 1, \"att_incr_iter\": 1, \"att_incr_blk\": 2048, \"att_vridge\": 100}" \
           "incrit3:{\"att_incr\": 1, \"att_incr_iter\": 1, \"att_incr_blk\": 2048, \"att_iters\": 3}" \
           "incrit10:{\"att_incr\": 1, \"att_incr_iter\": 1, \"att_incr_blk\": 2048, \"att_iters\": 10}"; do
  nm=${cfg%%:*}; js=${cfg#*:}
  c=V12-05-$nm
  $PY $H new $c --src $SRC --config "{\"set\": {\"CFG\": $js}}" --title "incremental gravity correction in the bias iterations ($nm)" --hypothesis "consistent heading in the regressors improves the bias fit" --parent RC-1.1.0c
  $PY $H run $c --set DEV --procs 11 > /dev/null 2>&1
  $PY $H compare $c --set DEV --ref RC-1.1.0c > /tmp/cmp_$c.txt; sed -n 1,9p /tmp/cmp_$c.txt
  $PY harness/v12_diag.py $c --set DEV --procs 11 --out /tmp/dd_$c.json > /tmp/dd_$c.log 2>&1; grep "heading" /tmp/dd_$c.log | head -1; grep "order" /tmp/dd_$c.log | head -2
  $PY -c "
import json, collections
r = json.load(open('candidates/$c/results_DEV.json'))['missions']
print('  att_it EuRoC:', sorted(collections.Counter(x['info'].get('att_it') for x in r if x['dataset']=='EuRoC').items()))"
done
