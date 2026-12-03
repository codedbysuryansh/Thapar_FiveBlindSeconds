#!/bin/bash
# v1.2 batch 10: promotion runs of the attitude package (incremental correction in 3 bias iterations + robust rest clusters)
cd ~/SamsungPRISM_FiveBlindSeconds/opt
PY=../.venv/bin/python
H=harness/fbsopt.py
SRC=src/main_v12.py
BASE='"att_incr": 1, "att_incr_iter": 1, "att_incr_blk": 2048, "att_iters": 3, "rest_robust": 1'
$PY $H new V12-RC1 --src $SRC --config "{\"set\": {\"CFG\": {$BASE}}}" --title "v1.2 attitude package: incremental gravity correction (3 bias iterations) + robust rest clusters" --hypothesis "heading holonomy and a vetoed rest window caused most of the drone heading drift" --parent RC-1.1.0c
$PY $H new V12-RC1b --src $SRC --config "{\"set\": {\"CFG\": {$BASE, \"lam2\": 10.0}}}" --title "V12-RC1 + lam2 10" --hypothesis "stiffer bias spline" --parent RC-1.1.0c
for c in V12-RC1 V12-RC1b; do
  for s in DEV DEV2 CONF STRESS S42; do
    $PY $H run $c --set $s --procs 11 > /dev/null 2>&1
    $PY $H compare $c --set $s --ref RC-1.1.0c > /tmp/cmp_${c}_$s.txt
    echo "=== $c $s"; sed -n 2,7p /tmp/cmp_${c}_$s.txt; grep -A1 "TUM-VI\] comp" /tmp/cmp_${c}_$s.txt | head -1; grep "ALL\] comp" /tmp/cmp_${c}_$s.txt
  done
done
