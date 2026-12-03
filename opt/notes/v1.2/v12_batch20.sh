#!/bin/bash
# v1.2 batch 20: T2 on the fifth mission set (DEV2, seeds 2001-2004, 136 missions), so that the 1.2.0 regression covers the same
# 986 missions as the 1.1.0 one (S42 34 + DEV 136 + DEV2 136 + CONF 340 + STRESS 340). Byte identity RC6 vs RC5 (efficiency work)
# and RC7 vs RC6 (clean-up); RC7 vs RC-1.1.0c is recorded as a further comparison (DEV2 was used for V12-RC1, so not held out).
cd ~/SamsungPRISM_FiveBlindSeconds/opt
PY=../.venv/bin/python
H=harness/fbsopt.py
for c in V12-RC5 V12-RC6 V12-RC7; do
  $PY $H run $c --set DEV2 --procs 10 > /tmp/run_${c}_DEV2.log 2>&1; echo "run $c DEV2 exit $?"; tail -1 /tmp/run_${c}_DEV2.log
done
$PY $H compare V12-RC6 --set DEV2 --ref V12-RC5 > /tmp/cmp_RC6_DEV2.txt; echo "=== RC6 vs RC5 DEV2"; sed -n 1,3p /tmp/cmp_RC6_DEV2.txt
$PY $H compare V12-RC7 --set DEV2 --ref V12-RC6 > /tmp/cmp_RC7_DEV2.txt; echo "=== RC7 vs RC6 DEV2"; sed -n 1,3p /tmp/cmp_RC7_DEV2.txt
$PY $H compare V12-RC7 --set DEV2 --ref RC-1.1.0c > /tmp/cmp_RC7_110_DEV2.txt; echo "=== RC7 vs RC-1.1.0c DEV2"; sed -n 1,12p /tmp/cmp_RC7_110_DEV2.txt
echo BATCH20 DONE
