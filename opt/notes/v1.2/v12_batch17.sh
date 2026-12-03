#!/bin/bash
# v1.2 batch 17: FINAL release file (rejected experimental flags and unused helpers removed, < 32768 source tokens so CPython's
# parser does not double its token array). Must reproduce RC6 byte for byte; then the full regression on rc12 with this file.
cd ~/SamsungPRISM_FiveBlindSeconds/opt
PY=../.venv/bin/python
H=harness/fbsopt.py
while pgrep -f p5_v12_light.sh > /dev/null; do sleep 10; done
$PY $H new V12-RC7 --src src/main_v12_rel4.py --config '{}' --title "v1.2.0 release (final): RC6 without the rejected experimental flags and unused helpers" --hypothesis "byte-identical outputs to RC6" --parent V12-RC6
for s in DEV CONF STRESS S42; do
  $PY $H run V12-RC7 --set $s --procs 11 > /dev/null 2>&1
  $PY $H compare V12-RC7 --set $s --ref V12-RC6 > /tmp/cmp_RC7_$s.txt; echo "=== RC7 vs RC6 $s"; sed -n 2,2p /tmp/cmp_RC7_$s.txt
done
cd ~/SamsungPRISM_FiveBlindSeconds
cp rc12/main.py opt/regression/ref/rc12_main_before_strip.py; cp opt/src/main_v12_rel4.py rc12/main.py; shasum -a 256 rc12/main.py
echo "--- T4"
$PY opt/regression/p5_t4_robustness.py rc12/main.py opt/regression/p5_t4_v12final.json > opt/regression/p5_t4_v12final.log 2>&1
$PY opt/regression/p5_t4_verdict.py opt/regression/p5_t4_v12final.json > opt/regression/p5_t4_v12final_verdict.txt; tail -2 opt/regression/p5_t4_v12final_verdict.txt
$PY opt/regression/p5_t4_cmp.py opt/regression/p5_t4_v12rel.json opt/regression/p5_t4_v12final.json 0.0001 | grep -E "^E[0-9]+ ate|differs" | head -6
echo "--- T3"
$PY rc12/tools/evaluate.py --protocol --degrade research/official/degrade_imu.py --euroc data/euroc --tumvi data/tumvi --seeds 42,5,6,7,8,9,10,11,12,13 --procs 10 --json opt/regression/p5_t3_protocol_v12final.json > opt/regression/p5_t3_protocol_v12final.log 2>&1
tail -2 opt/regression/p5_t3_protocol_v12final.log
$PY - <<'EOF'
import json
a = {(r["name"], r["order"], r["seed"]): r["score"] for r in json.load(open("opt/regression/p5_t3_protocol_v12.json"))}
b = {(r["name"], r["order"], r["seed"]): r["score"] for r in json.load(open("opt/regression/p5_t3_protocol_v12final.json"))}
d = [k for k in a if a[k] != b[k]]; print("T3 final vs pre-strip: %d missions, %d with any score difference" % (len(a), len(d)))
EOF
echo "--- light"
rm -rf opt/notes/measure_v12_prestrip; mv opt/notes/measure_v12 opt/notes/measure_v12_prestrip
zsh opt/regression/p5_v12_light.sh
echo BATCH17 DONE
