#!/bin/bash
# v1.2 batch 12: is the steady drag-offset prior right for every flight when the accelerometer is clean (order B)?
cd ~/SamsungPRISM_FiveBlindSeconds/opt
PY=../.venv/bin/python
H=harness/fbsopt.py
SRC=src/main_v12.py
BASE='"att_incr": 1, "att_incr_iter": 1, "att_incr_blk": 2048, "rest_robust": 1, "att_iters": 3'
for cfg in "sw0:{$BASE, \"switch_r\": 0.0}" "sw99:{$BASE, \"switch_r\": 99.0}"; do
  nm=${cfg%%:*}; js=${cfg#*:}; c=V12-09-$nm
  $PY $H new $c --src $SRC --config "{\"set\": {\"CFG\": $js}}" --title "RC2 + $nm" --hypothesis "drag-offset prior vs column order (accelerometer jamming)" --parent V12-RC2
  $PY $H run $c --set DEV --procs 11 > /dev/null 2>&1
done
$PY - << 'EOF'
import json, numpy as np
def load(c): return {x["tag"]: x for x in json.load(open("candidates/%s/results_DEV.json" % c))["missions"]}
R = load("V12-RC2"); 
for c in ("V12-09-sw0", "V12-09-sw99"):
    X = load(c)
    for o in "AB":
        ts = [t for t in R if R[t]["dataset"] == "EuRoC" and t.split("_")[-1][0] == o]
        f = lambda D, k: np.mean([D[t]["score"][k] for t in ts])
        print(c, o, "ate %.3f->%.3f wp %.3f->%.3f b_abs %.3f->%.3f drop %.3f->%.3f" % (f(R, "ate"), f(X, "ate"), f(R, "wp"), f(X, "wp"), f(R, "b_abs"), f(X, "b_abs"), f(R, "drop"), f(X, "drop")))
        for env in ("MH", "V1", "V2"):
            te = [t for t in ts if t.startswith(env)]
            print("    %s ate %.3f->%.3f b_abs %.3f->%.3f" % (env, np.mean([R[t]["score"]["ate"] for t in te]), np.mean([X[t]["score"]["ate"] for t in te]), np.mean([R[t]["score"]["b_abs"] for t in te]), np.mean([X[t]["score"]["b_abs"] for t in te])))
EOF
