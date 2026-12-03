#!/bin/bash
# v1.2 batch 7: on top of incremental correction (3 iterations): spline flexibility and the no-anchor heading bias
cd ~/SamsungPRISM_FiveBlindSeconds/opt
PY=../.venv/bin/python
H=harness/fbsopt.py
SRC=src/main_v12.py
BASE='"att_incr": 1, "att_incr_iter": 1, "att_incr_blk": 2048, "att_iters": 3'
for cfg in "k10:{$BASE, \"knot\": 10.0}" "k14:{$BASE, \"knot\": 14.0}" "k30:{$BASE, \"knot\": 30.0}" "l1:{$BASE, \"lam2\": 1.0}" "l10:{$BASE, \"lam2\": 10.0}" "b0m:{$BASE, \"bias0_mean\": 1}" "k10l1:{$BASE, \"knot\": 10.0, \"lam2\": 1.0}"; do
  nm=${cfg%%:*}; js=${cfg#*:}
  c=V12-06-$nm
  $PY $H new $c --src $SRC --config "{\"set\": {\"CFG\": $js}}" --title "incr3 + $nm" --hypothesis "bias-track flexibility / no-anchor heading bias on top of the incremental correction" --parent V12-05-incrit3
  $PY $H run $c --set DEV --procs 11 > /dev/null 2>&1
  $PY $H compare $c --set DEV --ref V12-05-incrit3 > /tmp/cmp_$c.txt; sed -n 2,7p /tmp/cmp_$c.txt
  $PY harness/v12_diag.py $c --set DEV --procs 11 --out /tmp/dd_$c.json > /tmp/dd_$c.log 2>&1
  $PY -c "
import json, numpy as np
r = json.load(open('/tmp/dd_$c.json'))['missions']
for o in 'AB':
    rr = [x for x in r if x['dataset']=='EuRoC' and x['order']==o]
    print('   $nm', o, 'heading %.1f last %.1f rpe_r_pre %.2f | ate %.3f b_abs %.3f' % tuple(np.mean([x[k] for x in rr]) for k in ('yaw_rms','yaw_last','rpe_r_pre','sc_ate','sc_b_abs')))"
done
