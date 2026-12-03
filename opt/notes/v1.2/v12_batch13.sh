#!/bin/bash
# v1.2 batch 13: drag-offset drift that grows with the measured jamming level (order A: the accelerometer bias walks late in the flight)
cd ~/SamsungPRISM_FiveBlindSeconds/opt
PY=../.venv/bin/python
H=harness/fbsopt.py
SRC=src/main_v12.py
BASE='"att_incr": 1, "att_incr_iter": 1, "att_incr_blk": 2048, "att_iters": 2, "rest_robust": 1'
for cfg in "t01:{$BASE, \"drag_jam\": 0.01, \"drag_jam_src\": \"time\"}" "t03:{$BASE, \"drag_jam\": 0.03, \"drag_jam_src\": \"time\"}" \
           "l01:{$BASE, \"drag_jam\": 0.01, \"drag_jam_src\": \"loss\"}" "l03:{$BASE, \"drag_jam\": 0.03, \"drag_jam_src\": \"loss\"}"; do
  nm=${cfg%%:*}; js=${cfg#*:}; c=V12-10-dj$nm
  $PY $H new $c --src $SRC --config "{\"set\": {\"CFG\": $js}}" --title "v1.2 + drag-offset drift with jamming ($nm)" --hypothesis "late accelerometer-bias walk cannot be absorbed by the steady drag prior" --parent V12-RC3
  $PY $H run $c --set DEV --procs 11 > /dev/null 2>&1
  $PY $H compare $c --set DEV --ref V12-RC3 > /tmp/cmp_$c.txt; echo "== $c"; sed -n 3,7p /tmp/cmp_$c.txt
  $PY - << EOF
import json, numpy as np
def load(c): return {x["tag"]: x for x in json.load(open("candidates/%s/results_DEV.json" % c))["missions"]}
R = load("V12-RC3"); X = load("$c")
for o in "AB":
    ts = [t for t in R if R[t]["dataset"] == "EuRoC" and t.split("_")[-1][0] == o]
    f = lambda D, k: np.mean([D[t]["score"][k] for t in ts])
    print("   ", o, "ate %.3f->%.3f wp %.3f->%.3f b_abs %.3f->%.3f drop %.3f->%.3f" % (f(R, "ate"), f(X, "ate"), f(R, "wp"), f(X, "wp"), f(R, "b_abs"), f(X, "b_abs"), f(R, "drop"), f(X, "drop")))
EOF
done
