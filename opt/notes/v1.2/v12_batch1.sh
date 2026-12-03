#!/bin/bash
# v1.2 batch 1: attitude6 iteration cap (speed) - identity check first
cd ~/SamsungPRISM_FiveBlindSeconds/opt
PY=../.venv/bin/python
H=harness/fbsopt.py
SRC=src/main_v12.py
$PY $H new V12-00-identity --src $SRC --config '{}' --title "v1.2 dev build, defaults (must equal RC-1.1.0c)" --hypothesis "identity" --parent RC-1.1.0c
for it in 1 2 3 4; do
  $PY $H new V12-01-attit$it --src $SRC --config "{\"set\": {\"CFG\": {\"att_iters\": $it}}}" --title "attitude6 iterations capped at $it" --hypothesis "speed: the spline bias converges in fewer than 6 Gauss-Newton passes" --parent RC-1.1.0c
done
for c in V12-00-identity V12-01-attit1 V12-01-attit2 V12-01-attit3 V12-01-attit4; do
  $PY $H run $c --set DEV --procs 11 > /dev/null 2>&1
  $PY $H compare $c --set DEV --ref RC-1.1.0c | head -9
done
