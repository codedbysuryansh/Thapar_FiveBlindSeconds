#!/bin/bash
# v1.2 batch 18 (after 17): T4 and T3 on the final rc12/main.py (batch 17 had a wrong interpreter path for them), then T4-fresh
# held-out robustness (E46 stress seed 1, F55 windows of seed-7 files) for V12-RC7 against v1.1.0c (cached) and the champion.
cd ~/SamsungPRISM_FiveBlindSeconds
PY=.venv/bin/python
while pgrep -f v12_batch17.sh > /dev/null; do sleep 15; done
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
echo "--- T4-fresh"
$PY opt/regression/p5_t4_cands.py --fresh --fams E46,F55 --cands RC-1.1.0c V12-RC7 --subset all --out opt/regression/t4fresh_v12.txt > opt/logs/t4fresh_v12.log 2>&1
tail -30 opt/regression/t4fresh_v12.txt
echo BATCH18 DONE
