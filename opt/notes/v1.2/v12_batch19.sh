#!/bin/bash
# v1.2 batch 19: ablation of the robust rest clusters in the final release (rest_robust 0), on the confirmation sets
cd ~/SamsungPRISM_FiveBlindSeconds/opt
PY=../.venv/bin/python
H=harness/fbsopt.py
$PY $H new V12-13-norr --src src/main_v12_rel4.py --config '{"set": {"CFG": {"rest_robust": 0}}}' --title "ablation: v1.2.0 without the robust rest clusters" --hypothesis "isolates the contribution of rest_robust (DEV +0.19 % when added alone)" --parent V12-RC7
for s in DEV CONF STRESS; do
  $PY $H run V12-13-norr --set $s --procs 11 > /dev/null 2>&1
  $PY $H compare V12-13-norr --set $s --ref V12-RC7 > /tmp/cmp_V12-13-norr_$s.txt; echo "=== norr vs RC7 $s"; sed -n 2,3p /tmp/cmp_V12-13-norr_$s.txt; grep "TUM-VI\] composite" /tmp/cmp_V12-13-norr_$s.txt
done
echo BATCH19 DONE
