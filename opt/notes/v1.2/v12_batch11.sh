#!/bin/bash
# v1.2 batch 11: robust rest clusters on the rotor branch only (CONF showed 2 hand-held decision changes), and 2 vs 3 bias iterations
cd ~/SamsungPRISM_FiveBlindSeconds/opt
PY=../.venv/bin/python
H=harness/fbsopt.py
SRC=src/main_v12.py
BASE='"att_incr": 1, "att_incr_iter": 1, "att_incr_blk": 2048, "rest_robust": 1'
$PY $H new V12-RC2 --src $SRC --config "{\"set\": {\"CFG\": {$BASE, \"att_iters\": 3}}}" --title "v1.2 attitude package, robust rest on the rotor branch only" --hypothesis "as V12-RC1 without the hand-held decision changes" --parent RC-1.1.0c
$PY $H new V12-RC2-it2 --src $SRC --config "{\"set\": {\"CFG\": {$BASE, \"att_iters\": 2}}}" --title "V12-RC2 with 2 bias iterations" --hypothesis "speed" --parent V12-RC2
for s in DEV CONF STRESS S42; do
  $PY $H run V12-RC2 --set $s --procs 11 > /dev/null 2>&1
  $PY $H compare V12-RC2 --set $s --ref RC-1.1.0c > /tmp/cmp_V12-RC2_$s.txt
  echo "=== V12-RC2 $s"; sed -n 2,7p /tmp/cmp_V12-RC2_$s.txt; grep -A1 "TUM-VI\] comp" /tmp/cmp_V12-RC2_$s.txt | head -1; grep "ALL\] comp" /tmp/cmp_V12-RC2_$s.txt
done
for s in DEV CONF; do
  $PY $H run V12-RC2-it2 --set $s --procs 11 > /dev/null 2>&1
  $PY $H compare V12-RC2-it2 --set $s --ref V12-RC2 > /tmp/cmp_V12-RC2-it2_$s.txt
  echo "=== V12-RC2-it2 vs RC2 $s"; sed -n 2,7p /tmp/cmp_V12-RC2-it2_$s.txt; grep "ALL\] comp" /tmp/cmp_V12-RC2-it2_$s.txt
done
