#!/bin/bash
# v1.2 registry decisions (every number from the compare files of batches 1-19, /tmp/cmp_*.txt and candidates/*/compare_*.txt)
cd ~/SamsungPRISM_FiveBlindSeconds/opt
D() { ../.venv/bin/python harness/fbsopt.py decide "$1" --status "$2" --reason "$3"; }
for c in V12-00-identity V12-00b-identity V12-00c-identity V12-00d-identity V12-00e-identity V12-00f-identity; do
  D $c validation "identity check: the v1.2 development build with the new code switched off equals RC-1.1.0c byte for byte (DEV 136/136)"
done
for c in V12-01-attit1 V12-01-attit2 V12-01-attit3 V12-01-attit4 V12-01-attit10 V12-01-attit20; do
  D $c rejected "on the 1.1.0 attitude (pointwise correction) no other cap on the bias iterations helps: DEV +1.40 / +0.94 / +0.56 / +0.24 % (1-4), +0.06 % (10), +1.42 % (20); revisited with the incremental correction (V12-05, V12-RC2-it2)"
done
for c in V12-02-vridge10 V12-02-vridge100 V12-02-vridge1000 V12-02-vridge10000; do
  D $c rejected "no effect (DEV -0.06 to -0.08 % [-1.35, +1.09]): the heading drift does not come from the heading-axis bias increments; the cause was the holonomy of the pointwise correction (V12-04)"
done
D V12-03-b0mean rejected "worse: DEV +2.03 % [+0.00, +6.54]; the mean gyro of a flight is not a heading-bias estimate"
D V12-03-b0mean-h rejected "as V12-03 and also hand-held: DEV EuRoC +2.03 %, TUM-VI +279 %"
D V12-04-incr2048 accepted "incremental (path-ordered) gravity correction: DEV EuRoC -3.49 % [-8.53, +1.79], TUM-VI 0.00 %; the sub-block size does not matter (64-2048: -3.49 to -3.53 %), 2048 = one correction per chunk, the cheapest; part of V12-RC2"
D V12-04-incr256 rejected "same as V12-04-incr2048 (-3.52 %) at a higher cost"
D V12-04-incr64 rejected "same as V12-04-incr2048 (-3.53 %) at a higher cost"
D V12-04-incr256h rejected "incremental correction also on the hand-held path: no gain on DEV (TUM-VI 0.00 %); the hand-held path stays as in 1.1.0"
D V12-05-incrit3 accepted "incremental correction inside the bias iterations, 3 iterations: DEV EuRoC -3.52 % [-8.61, +1.72] (6 iterations -3.48 %), 36 % faster; part of V12-RC1 / RC2"
D V12-05-incrit6 rejected "3 iterations as good (-3.52 % vs -3.48 %) and cheaper"
D V12-05-incrit6v rejected "with the heading-axis ridge: -3.29 %, no better than without"
D V12-05-incrit10 rejected "10 iterations: -3.39 %, no better than 3"
D V12-06-k10 rejected "bias-spline knots 10 s: DEV +0.80 % [+0.18, +1.88] against V12-05-incrit3"
D V12-06-k14 rejected "knots 14 s: DEV +0.44 % [+0.10, +1.04]"
D V12-06-k30 rejected "knots 30 s: DEV -0.22 % [-0.61, +0.05], below the 0.5 % practical threshold"
D V12-06-l1 rejected "smoothness weight 1: DEV +0.29 % [+0.02, +0.75]"
D V12-06-l10 rejected "smoothness weight 10: DEV -0.22 % [-0.57, -0.01], below the 0.5 % threshold (confirmed small on CONF as V12-RC1b: 0.18 % better than RC1)"
D V12-06-b0m rejected "mean-gyro heading bias with the incremental correction: DEV +0.19 % [+0.00, +0.61]"
D V12-06-k10l1 rejected "knots 10 s + weight 1: DEV +1.06 % [+0.28, +2.44]"
D V12-07-rr accepted "robust rest clusters (rotor): DEV +0.19 % [+0.00, +0.49] alone, but the ablation of the final release (V12-13-norr) shows it is worth -2.0 % on both confirmation sets; part of V12-RC1 / RC2"
D V12-07-rrl10 rejected "robust rest + smoothness weight 10: DEV -0.03 %"
D V12-07-rrb0m rejected "robust rest + mean-gyro heading bias: as V12-07-rr (+0.19 %), the heading bias adds nothing"
for c in V12-07-het V12-07-het1 V12-07-het4; do D $c rejected "per-block (heteroscedastic) accelerometer noise on the hand-held path: no effect on DEV (TUM-VI -0.00 %)"; done
D V12-07-hetrot rejected "heteroscedastic noise also on the rotor path: DEV +0.07 % [-0.01, +0.16]"
D V12-08-rr validation "reference for batch 9 (= incr3 + robust rest)"
D V12-08-l0a rejected "bias-spline ridge lam0 variant a: DEV +0.02 % [-1.62, +1.88]"
D V12-08-l0b rejected "lam0 variant b: DEV +6.66 % [+0.62, +14.25]"
D V12-08-l0c rejected "lam0 variant c: DEV +0.36 % [-0.13, +0.91]"
D V12-09-sw0 rejected "steady drag offset on every rotor flight: DEV -0.30 % [-4.37, +4.29] against V12-RC2, not significant; the 1.7 m switch stays"
D V12-09-sw99 rejected "never the steady drag offset: DEV +14.97 % [+3.40, +26.36]; the switch stays"
for c in V12-10-djt01 V12-10-djt03 V12-10-djl01 V12-10-djl03; do D $c rejected "drag-offset drift raised under accelerometer jamming: worse on DEV (+0.10 to +13.36 % against V12-RC3)"; done
D V12-RC1 validation "package (incremental correction, 3 iterations, robust rest on both paths): CONF EuRoC -6.56 % [-11.78, -1.30], STRESS -5.24 % [-11.18, -1.02], S42 -11.83 %, DEV2 -0.27 %; TUM-VI CONF +1.41 % [+0.00, +5.43] from the robust rest on the hand-held path -> V12-RC2"
D V12-RC1b rejected "V12-RC1 + smoothness weight 10: CONF -6.74 % vs -6.56 %, the 0.18 % gain is below the 0.5 % threshold"
D V12-RC2 accepted "package with robust rest on the rotor path only: CONF EuRoC -6.56 % [-11.78, -1.30], STRESS -5.24 % [-11.18, -1.02], S42 -11.83 %; TUM-VI 0.00 % on every set"
D V12-RC2-it2 accepted "2 bias iterations: CONF +0.03 % [-0.19, +0.20], DEV +0.06 % against V12-RC2 (equivalent), each iteration a full pass"
D V12-RC3 validation "release source with the package as defaults (= V12-RC2-it2 byte for byte); T4 showed 2 iterations hurting hand-held spline stress cases -> V12-RC4"
D V12-RC4 validation "hand-held spline keeps 6 bias iterations (T4 fix); DEV identical to RC3"
D V12-RC5 validation "RC4 + cheaper prefix-product normalisation + blind_tau flag (default 0.5): DEV 136/136 identical to RC4; T4 rule 7b PASS"
D V12-RC6 validation "efficiency build (direct LAPACK solve, component-major strapdown scan, fewer NumPy calls per smoother step, lean rotor RTS storage, smaller render pieces): 849/850 byte-identical to RC5 (DEV 136, CONF 339, STRESS 340, S42 34; the remaining room2_B3003 agrees to 10 significant figures)"
D V12-13-norr rejected "ablation: without the robust rest clusters CONF +2.05 % [-0.17, +6.91], STRESS +2.03 % [+0.00, +5.89] (DEV -0.16 %); rest_robust stays"
D V12-RC7 promoted "Champion v1.2.0 (rc12/main.py, sha256 84f41784...4656): RC6 without the rejected experimental flags and unused helpers, 850/850 byte-identical to RC6. T3 (seeds 42, 5-13): EuRoC ATE -4.8 % [-9.9, -0.8], blind -7.2 %, orientation -13.6 % against v1.1.0; TUM-VI identical. T4 rule 7b PASS (E46 -4.15 %, E55 -9.10 %, E60 -17.96 % vs v1.0.0), held-out -4.8 % / -7.7 %; T1 34/34, T6 PASS (macOS NumPy 1.22.4 / 1.26.4 / latest, Linux x86-64 34/34 identical), T7 37/37"
../.venv/bin/python harness/fbsopt.py registry > /dev/null 2>&1; grep -c "V12-" REGISTRY.md
