#!/bin/bash
# v1.2 batch 5: incremental (path-ordered) gravity correction of the final attitude: removes the heading holonomy of a pointwise
# shortest-arc correction of a tilted open-loop strapdown (MH_03_A1001: strapdown tilt 14 deg -> final heading +18 deg vs strapdown)
cd ~/SamsungPRISM_FiveBlindSeconds/opt
PY=../.venv/bin/python
H=harness/fbsopt.py
SRC=src/main_v12.py
$PY $H new V12-00d-identity --src $SRC --config '{}' --title "v1.2 dev build d (AttIncr code, off)" --hypothesis "identity" --parent RC-1.1.0c
$PY $H run V12-00d-identity --set DEV --procs 11 > /dev/null 2>&1
$PY $H compare V12-00d-identity --set DEV --ref RC-1.1.0c | head -2
for cfg in "incr256:{\"att_incr\": 1, \"att_incr_blk\": 256}" "incr64:{\"att_incr\": 1, \"att_incr_blk\": 64}" "incr2048:{\"att_incr\": 1, \"att_incr_blk\": 2048}" "incr256h:{\"att_incr\": 1, \"att_incr_blk\": 256, \"att_incr_hand\": 1}"; do
  nm=${cfg%%:*}; js=${cfg#*:}
  c=V12-04-$nm
  $PY $H new $c --src $SRC --config "{\"set\": {\"CFG\": $js}}" --title "incremental gravity correction ($nm)" --hypothesis "pointwise shortest-arc correction of a drifting strapdown adds heading error (holonomy)" --parent RC-1.1.0c
  $PY $H run $c --set DEV --procs 11 > /dev/null 2>&1
  $PY $H compare $c --set DEV --ref RC-1.1.0c > /tmp/cmp_$c.txt; sed -n 1,9p /tmp/cmp_$c.txt; grep -A3 "TUM-VI\] comp" /tmp/cmp_$c.txt | head -4
  $PY harness/v12_diag.py $c --set DEV --procs 11 --out /tmp/dd_$c.json > /tmp/dd_$c.log 2>&1; grep "heading" /tmp/dd_$c.log
done
