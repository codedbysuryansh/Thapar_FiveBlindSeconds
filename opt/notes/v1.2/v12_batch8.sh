#!/bin/bash
# v1.2 batch 8: robust rest clusters (MH_05: one take-off window vetoed a 3 s rest), heteroscedastic accelerometer noise
cd ~/SamsungPRISM_FiveBlindSeconds/opt
PY=../.venv/bin/python
H=harness/fbsopt.py
SRC=src/main_v12.py
BASE='"att_incr": 1, "att_incr_iter": 1, "att_incr_blk": 2048, "att_iters": 3'
$PY $H new V12-00f-identity --src $SRC --config '{}' --title "v1.2 dev build f (rest_robust + het code, off)" --hypothesis "identity" --parent RC-1.1.0c
$PY $H run V12-00f-identity --set DEV --procs 11 > /dev/null 2>&1
$PY $H compare V12-00f-identity --set DEV --ref RC-1.1.0c | head -2
for cfg in "rr:{$BASE, \"rest_robust\": 1}" "rrl10:{$BASE, \"rest_robust\": 1, \"lam2\": 10.0}" "rrb0m:{$BASE, \"rest_robust\": 1, \"bias0_mean\": 1}" \
           "het:{$BASE, \"het_r\": 1}" "het1:{$BASE, \"het_r\": 1, \"het_win\": 1.0}" "het4:{$BASE, \"het_r\": 1, \"het_win\": 4.0}" "hetrot:{$BASE, \"het_r_rotor\": 1}"; do
  nm=${cfg%%:*}; js=${cfg#*:}
  c=V12-07-$nm
  $PY $H new $c --src $SRC --config "{\"set\": {\"CFG\": $js}}" --title "incr3 + $nm" --hypothesis "robust rest anchors / heteroscedastic accel noise" --parent V12-05-incrit3
  $PY $H run $c --set DEV --procs 11 > /dev/null 2>&1
  $PY $H compare $c --set DEV --ref V12-05-incrit3 > /tmp/cmp_$c.txt; sed -n 2,7p /tmp/cmp_$c.txt; grep -A5 "TUM-VI\] comp" /tmp/cmp_$c.txt | head -6
  $PY harness/v12_diag.py $c --set DEV --procs 11 --out /tmp/dd_$c.json > /tmp/dd_$c.log 2>&1
  $PY -c "
import json, numpy as np, collections
r = json.load(open('/tmp/dd_$c.json'))['missions']
for o in 'AB':
    rr = [x for x in r if x['dataset']=='EuRoC' and x['order']==o]
    print('   $nm', o, 'heading %.1f last %.1f rpe_r_pre %.2f | ate %.3f b_abs %.3f' % tuple(np.mean([x[k] for x in rr]) for k in ('yaw_rms','yaw_last','rpe_r_pre','sc_ate','sc_b_abs')))
rr = [x for x in r if x['dataset']=='TUM-VI']; print('   $nm TUM ate %.3f wp %.3f b_abs %.3f drop %.3f' % tuple(np.mean([x[k] for x in rr]) for k in ('sc_ate','sc_wp','sc_b_abs','sc_drop')))
print('   anchors', sorted(collections.Counter((x['name'][:5], x['info'].get('n_anchor')) for x in r).items()))"
done
