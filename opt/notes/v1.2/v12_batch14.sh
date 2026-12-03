#!/bin/bash
# v1.2 batch 14: rebuilt release source (cheaper normalisation, blind_tau flag) must equal RC4; rotor blind = hold vs damped velocity
cd ~/SamsungPRISM_FiveBlindSeconds/opt
PY=../.venv/bin/python
H=harness/fbsopt.py
$PY $H new V12-RC5 --src src/main_v12_rc.py --config '{}' --title "v1.2.0-dev: RC4 + cheaper prefix-product normalisation + blind_tau flag (default 0.5)" --hypothesis "identity with RC4" --parent V12-RC4
$PY $H run V12-RC5 --set DEV --procs 11 > /dev/null 2>&1
$PY $H compare V12-RC5 --set DEV --ref V12-RC4 | head -3
$PY $H new V12-11-hold --src src/main_v12_rc.py --config '{"set": {"CFG": {"blind_tau": 0.0}}}' --title "v1.2 + rotor blind window = hold" --hypothesis "with the better hand-over state, holding beats damped velocity (DEV post-hoc -1.3 %)" --parent V12-RC5
$PY $H new V12-11-tau02 --src src/main_v12_rc.py --config '{"set": {"CFG": {"blind_tau": 0.2}}}' --title "v1.2 + rotor blind damped velocity 0.2 s" --hypothesis "shorter damping" --parent V12-RC5
for c in V12-11-hold V12-11-tau02; do
  for s in DEV CONF STRESS; do
    [ "$s" != "DEV" ] || true
    $PY $H run V12-RC5 --set $s --procs 11 > /dev/null 2>&1 < /dev/null; true
  done
  break
done
for c in V12-11-hold V12-11-tau02; do
  for s in DEV CONF STRESS; do
    $PY $H run $c --set $s --procs 11 > /dev/null 2>&1
    $PY $H compare $c --set $s --ref V12-RC5 > /tmp/cmp_${c}_$s.txt; echo "=== $c $s"; sed -n 3,9p /tmp/cmp_${c}_$s.txt
  done
done
