#!/bin/bash
# v1.2 batch 9: weaker ridge on the bias increments (lets the weakly observed heading-axis bias follow the tilt-coupled evidence)
cd ~/SamsungPRISM_FiveBlindSeconds/opt
PY=../.venv/bin/python
H=harness/fbsopt.py
SRC=src/main_v12.py
BASE='"att_incr": 1, "att_incr_iter": 1, "att_incr_blk": 2048, "att_iters": 3, "rest_robust": 1'
$PY $H new V12-08-rr --src $SRC --config "{\"set\": {\"CFG\": {$BASE}}}" --title "incr3 + robust rest (reference for batch 9)" --hypothesis "reference" --parent V12-05-incrit3
$PY $H run V12-08-rr --set DEV --procs 11 > /dev/null 2>&1
for cfg in "l0a:{$BASE, \"lam0\": 0.005}" "l0b:{$BASE, \"lam0\": 0.0005}" "l0c:{$BASE, \"lam0\": 0.2}"; do
  nm=${cfg%%:*}; js=${cfg#*:}
  c=V12-08-$nm
  $PY $H new $c --src $SRC --config "{\"set\": {\"CFG\": $js}}" --title "incr3 + rr + $nm" --hypothesis "ridge on bias increments" --parent V12-08-rr
  $PY $H run $c --set DEV --procs 11 > /dev/null 2>&1
  $PY $H compare $c --set DEV --ref V12-08-rr > /tmp/cmp_$c.txt; sed -n 2,7p /tmp/cmp_$c.txt
  $PY harness/v12_diag.py $c --set DEV --procs 11 --out /tmp/dd_$c.json > /tmp/dd_$c.log 2>&1
  $PY -c "
import json, numpy as np
r = json.load(open('/tmp/dd_$c.json'))['missions']
for o in 'AB':
    rr = [x for x in r if x['dataset']=='EuRoC' and x['order']==o]
    print('   $nm', o, 'heading %.1f last %.1f rpe_r_pre %.2f | ate %.3f b_abs %.3f' % tuple(np.mean([x[k] for x in rr]) for k in ('yaw_rms','yaw_last','rpe_r_pre','sc_ate','sc_b_abs')))"
done
