#!/bin/bash
# v1.2 batch 4: heading-axis gyro bias from the mean gyro when no rest anchors exist (MH_05 A42: const fit gave x-bias +0.026 rad/s -> 1.7 deg/s heading drift)
cd ~/SamsungPRISM_FiveBlindSeconds/opt
PY=../.venv/bin/python
H=harness/fbsopt.py
SRC=src/main_v12.py
$PY $H new V12-00c-identity --src $SRC --config '{}' --title "v1.2 dev build c (bias0_mean code, off)" --hypothesis "identity" --parent RC-1.1.0c
$PY $H run V12-00c-identity --set DEV --procs 11 > /dev/null 2>&1
$PY $H compare V12-00c-identity --set DEV --ref RC-1.1.0c | head -2
$PY $H new V12-03-b0mean --src $SRC --config '{"set": {"CFG": {"bias0_mean": 1}}}' --title "rotor, no rest anchors: heading-axis gyro bias from the mean gyro" --hypothesis "the const fit cannot observe the heading-axis bias; the mean gyro over a returning flight can" --parent RC-1.1.0c
$PY $H new V12-03-b0mean-h --src $SRC --config '{"set": {"CFG": {"bias0_mean": 1, "bias0_mean_hand": 1}}}' --title "as V12-03 also on hand-held without anchors" --hypothesis "same for hand-held" --parent RC-1.1.0c
for c in V12-03-b0mean V12-03-b0mean-h; do
  $PY $H run $c --set DEV --procs 11 > /dev/null 2>&1
  $PY $H compare $c --set DEV --ref RC-1.1.0c | sed -n 1,9p
  $PY $H compare $c --set DEV --ref RC-1.1.0c | sed -n 14,22p | grep -i "TUM\|ate \|b_abs" | head -4
done
$PY -c "
import json, collections
r = json.load(open('candidates/V12-00c-identity/results_DEV.json'))['missions']
print('anchors per dataset/seq:', sorted(collections.Counter((x['name'], x['info'].get('n_anchor')) for x in r).items()))
"
