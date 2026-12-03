#!/bin/bash
# v1.2 batch 15: blind-rule decisions; efficiency: smoother rates (hand 100 -> 50 Hz, rotor 25 -> 12.5 Hz)
cd ~/SamsungPRISM_FiveBlindSeconds/opt
PY=../.venv/bin/python
H=harness/fbsopt.py
$PY $H decide V12-11-hold --status rejected --reason "DEV -0.45 % (where the idea came from) not confirmed: CONF -0.15 % [-0.59,+0.23], STRESS -0.04 %, STRESS points -0.108 [-0.221,-0.007]; below the 0.5 % practical threshold"
$PY $H decide V12-11-tau02 --status rejected --reason "DEV -0.28 %, CONF -0.10 % [-0.35,+0.11], STRESS -0.06 %: no confirmed gain; keep the v1.1.0 damped-velocity rule (0.5 s)"
$PY $H new V12-12-dh4 --src src/main_v12_rc.py --config '{"set": {"CFG": {"dec_hand": 4}}}' --title "efficiency: hand-held smoother at 50 Hz (dec_hand 4)" --hypothesis "halves the hand-held smoother cost (45 % of TUM-VI runtime) at no accuracy cost" --parent V12-RC5
$PY $H new V12-12-dr16 --src src/main_v12_rc.py --config '{"set": {"CFG": {"dec_rotor": 16}}}' --title "efficiency: rotor grid at 12.5 Hz (dec_rotor 16)" --hypothesis "halves both rotor-grid smoothers (guard + rotor, ~40 % of EuRoC runtime)" --parent V12-RC5
for c in V12-12-dh4 V12-12-dr16; do
  for s in DEV CONF; do
    $PY $H run $c --set $s --procs 11 > /dev/null 2>&1
    $PY $H compare $c --set $s --ref V12-RC5 > /tmp/cmp_${c}_$s.txt; echo "=== $c $s"; sed -n 2,4p /tmp/cmp_${c}_$s.txt; grep -A1 "TUM-VI\] composite" /tmp/cmp_${c}_$s.txt | head -1
  done
done
echo BATCH15 DONE
