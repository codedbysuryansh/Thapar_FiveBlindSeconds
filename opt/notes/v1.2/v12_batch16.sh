#!/bin/bash
# v1.2 batch 16: release source (efficiency changes E0-E1, lean rotor RTS storage, render pieces) must reproduce RC5 byte for byte;
# then T4 robustness on the release file, the rc12 release folder and the T3 protocol on it.
cd ~/SamsungPRISM_FiveBlindSeconds/opt
PY=../.venv/bin/python
H=harness/fbsopt.py
$PY $H new V12-RC6 --src src/main_v12_rel.py --config '{}' --title "v1.2.0 release: RC5 + efficiency (bit-identical micro-optimisations, component-major strapdown scan, lean rotor RTS storage, smaller render pieces)" --hypothesis "byte-identical outputs to RC5, faster, lower heap" --parent V12-RC5
for s in DEV CONF STRESS S42; do
  $PY $H run V12-RC6 --set $s --procs 11 > /dev/null 2>&1
  [ "$s" = "S42" ] && $PY $H run V12-RC5 --set S42 --procs 11 > /dev/null 2>&1
  $PY $H compare V12-RC6 --set $s --ref V12-RC5 > /tmp/cmp_RC6_$s.txt; echo "=== RC6 vs RC5 $s"; sed -n 2,3p /tmp/cmp_RC6_$s.txt; grep "TUM-VI\] composite\|ALL\] composite" /tmp/cmp_RC6_$s.txt
done
echo "--- T4"
$PY regression/p5_t4_robustness.py src/main_v12_rel.py regression/p5_t4_v12rel.json > regression/p5_t4_v12rel.log 2>&1
$PY regression/p5_t4_verdict.py regression/p5_t4_v12rel.json > regression/p5_t4_v12rel_verdict.txt; tail -2 regression/p5_t4_v12rel_verdict.txt
$PY regression/p5_t4_cmp.py regression/p5_t4_v12b.json regression/p5_t4_v12rel.json 0.0001 | grep -E "^E[0-9]+ ate|differs|cases" | head -12
echo "--- rc12"
cd ~/SamsungPRISM_FiveBlindSeconds
rm -rf rc12_tmp; mkdir -p rc12_tmp; rsync -a --exclude __pycache__ rc/ rc12_tmp/; cp opt/src/main_v12_rel.py rc12_tmp/main.py
[ -d rc12 ] || mv rc12_tmp rc12
ls rc12; shasum -a 256 rc12/main.py
.venv/bin/python rc12/tools/evaluate.py --protocol --degrade research/official/degrade_imu.py --euroc data/euroc --tumvi data/tumvi --seeds 42,5,6,7,8,9,10,11,12,13 --procs 10 --json opt/regression/p5_t3_protocol_v12.json > opt/regression/p5_t3_protocol_v12.log 2>&1
cat opt/regression/p5_t3_protocol_v12.log | tail -14
echo BATCH16 DONE
