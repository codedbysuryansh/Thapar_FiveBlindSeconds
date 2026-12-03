#!/bin/bash
# v1.2 batch 3: heading-axis ridge on the rotor gyro-bias spline (our heading drifts 2-8 deg (A) / 25-76 deg (B) vs PathGuard ~1 / 7-38)
cd ~/SamsungPRISM_FiveBlindSeconds/opt
PY=../.venv/bin/python
H=harness/fbsopt.py
SRC=src/main_v12.py
$PY $H new V12-00b-identity --src $SRC --config '{}' --title "v1.2 dev build b (vridge code, off): must equal RC-1.1.0c" --hypothesis "identity" --parent RC-1.1.0c
$PY $H run V12-00b-identity --set DEV --procs 11 > /dev/null 2>&1
$PY $H compare V12-00b-identity --set DEV --ref RC-1.1.0c | head -3
for lv in 10 100 1000 10000; do
  c=V12-02-vridge$lv
  $PY $H new $c --src $SRC --config "{\"set\": {\"CFG\": {\"att_vridge\": $lv}}}" --title "rotor bias spline: ridge $lv on the heading-axis increments" --hypothesis "heading drift comes from noisy heading-axis bias increments that gravity cannot observe" --parent RC-1.1.0c
  $PY $H run $c --set DEV --procs 11 > /dev/null 2>&1
  $PY $H compare $c --set DEV --ref RC-1.1.0c | sed -n 1,9p
done
