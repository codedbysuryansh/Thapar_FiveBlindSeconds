# Phase 6 — version 1.2.0: drone attitude, rest detection and efficiency

Team Thapar_FiveBlindSeconds · Samsung PRISM XR Hackathon 2026, Track 03 · 1 December 2026

Version 1.2.0 (`src/main.py`, SHA-256 `84f417845d92f260…4656`) follows the rules of the Phase 5 programme
([`PHASE5_OPTIMISATION_PROGRAMME_REPORT.md`](PHASE5_OPTIMISATION_PROGRAMME_REPORT.md)): every idea is a registered candidate with its
own frozen `main.py`, screened on the development set (DEV, seeds 1001–1004) and confirmed on sets never used for the choice
(CONF, seeds 3001–3010, and STRESS); every verdict, accepted or not, is in [`opt/REGISTRY.md`](../opt/REGISTRY.md) (entries `V12-*`).
This report summarises what was looked for, what was found and what changed. All accuracy numbers are our own evaluation with
the organisers' unmodified `degrade_imu.py`; none is an official score.

## 1. Result in one table

| | 1.1.0 | **1.2.0** | change |
|---|---|---|---|
| EuRoC ATE, 220 protocol missions (m) | 2.294 | **2.184** | −4.8 % [−9.9, −0.8] |
| EuRoC waypoints (m) | 2.096 | **2.000** | −4.6 % [−9.5, −0.5] |
| EuRoC blind 5 s (m) | 2.675 | **2.484** | −7.2 % [−15.5, +0.8] |
| EuRoC after dropouts (m) | 1.982 | **1.892** | −4.6 % [−8.3, −0.8] |
| EuRoC orientation error (degrees) | 42.8 | **37.0** | −13.6 % [−33.7, −4.4] |
| TUM-VI, every metric | | | identical (hand-held path unchanged) |
| Worst public file (MH_01, 184 s), Apple M3 Pro | 5.1 ms per IMU-second, 2.63 MB | **3.5 ms, 2.38 MB** | −32 %, −0.26 MB |
| Same file, 2.1 GHz Xeon cloud vCPU | 10.4 ms | **5.3 ms** | −50 % |

Intervals: 95 % bootstrap over whole sequences. The protocol (seeds 42 and 5–13, both column orders) is described in
[`src/README.md`](../src/README.md#accuracy-our-evaluation-not-an-official-score); on seeds 5–13 alone, which no decision of 1.1.0 or 1.2.0
ever saw, the EuRoC ATE change is −4.3 % [−8.2, −0.8].

## 2. Where we looked

We assumed that other teams had read our public 1.1.0 repository and improved on it, so every remaining weakness was a target:
the drone heading under the column-order-B degradation (the gyro then receives accelerometer-sized noise and a fast bias walk),
the error at the end of the flight that dominates the blind window, the blind-window rule itself, and runtime and memory, which
carry 40 % of the score.

## 3. The drone heading drift: diagnosis

**Symptom.** On EuRoC the 1.1.0 orientation error averaged 43° (49° under order B, 56° on MH_05), almost all of it heading.

**First hypotheses, rejected by experiment.** The gyro bias about the vertical axis is not observable from gravity, so we first
blamed noisy heading-axis bias increments of the spline: a ridge on those increments changed nothing (V12-02, −0.06 to −0.08 %,
not significant), and a heading bias taken from the mean gyro made things worse (V12-03, +2.0 %). Capping or extending the
bias iterations of 1.1.0 did not help either (V12-01).

**Cause.** The open-loop strapdown attitude drifts in tilt, by many degrees under order B. When that tilt error wanders around,
the attitude also turns about the vertical, purely by geometry: a frame tilted around a closed loop and back returns rotated by
the solid angle the loop enclosed (holonomy, the effect behind the Foucault pendulum, or behind parallel-parking a car with
forward and backward moves only). A tilt error that sweeps a cone of half-angle θ once leaves a turn of 2π(1 − cos θ): 0.5° for
θ = 3°, 5.5° for 10°, 22° for 20°. 1.1.0 levelled every sample with one shortest-arc rotation from its current drifted attitude to
the vertical. That rotation has a horizontal axis and removes the tilt exactly, but it cannot see the turn the drift has already
left in the attitude, so the turn stays, and the bias spline then partly absorbs it as a gyro bias. 1.2.0 applies the correction
incrementally: the total correction is a path-ordered product of small shortest arcs, one per 2,048 samples, each computed in the
frame already corrected by the previous ones. The tilt is undone along the path on which it arose, and the turn with it (V12-04:
DEV −3.5 %; step lengths from 64 to 2,048 samples give the same result, so the cheapest was kept). Applying it inside the bias
iterations as well (V12-05) brings the iterations from six to three with the same result, and later to two (V12-RC2-it2:
+0.03 % [−0.19, +0.20] on CONF).

**A second, smaller cause.** The rest detector of 1.1.0 rejects a whole cluster of candidate rest windows when their mean gyro
readings disagree. In several drone flights one disturbed window vetoed the cluster, and the bias spline lost its anchors.
1.2.0 drops the windows that disagree by more than their own noise allows and re-tests the cluster (rotor path only: on the
hand-held path the old rule was better, +1.4 % on TUM-VI with the new one). Alone it looked neutral on DEV (+0.19 %), but removing it
from the final release costs +2.0 % on both confirmation sets (V12-13).

**Confirmation.** The package (incremental correction, robust rest on the rotor path, two iterations) gave −6.6 % [−11.8, −1.3]
on CONF and −5.2 % [−11.2, −1.0] on STRESS against 1.1.0, with TUM-VI exactly unchanged, then the protocol numbers of section 1.
Not every set moves: on DEV2 (seeds 2001–2004, on which an early version of the package had also been run) the EuRoC composite
does not change (−0.2 % [−2.1, +2.5]), although the orientation error falls (−5.9 % [−17.5, +0.5]).

## 4. Other ideas tested and not adopted

| Idea | Registry | Result |
|---|---|---|
| Other bias-spline knot spacings (10, 14, 30 s) and smoothness weights (1, 10) | V12-06, V12-RC1b | none better by more than 0.25 % |
| Bias-spline ridge variants (lam0) | V12-08 | +0.02 to +6.7 % |
| Per-block (heteroscedastic) accelerometer noise | V12-07 | no effect |
| Steady drag offset on every flight / never | V12-09 | −0.30 % (not significant) / +15.0 % |
| Drag-offset drift raised under accelerometer jamming | V12-10 | +0.1 to +13.4 % |
| Holding the last position through the blind window | V12-11 | DEV −0.45 %, not confirmed (CONF −0.15 % [−0.59, +0.23], STRESS fewer points) |
| Shorter blind damping (0.2 s) | V12-11 | no confirmed gain |
| Smoothers at half rate (50 Hz hand-held, 12.5 Hz rotor) | V12-12 | about 20 % faster but +1.9 % (TUM-VI), +0.75 % (EuRoC) |

The blind window remains information-limited: most of its error is the position error already present when the IMU dies.

## 5. Efficiency

**Where the time went.** Profiling the 184 s flight showed three things: the bias iterations (each a full strapdown pass over
the flight), NumPy's per-call overhead in the smoothers' step loops (several thousand small matrix operations per second of
data), and the quaternion prefix product of the strapdown (eleven Hillis–Steele levels per 2,048-sample chunk, each renormalised).

**What changed, all with identical outputs** (985 of 986 regression missions byte-identical; the last differs in a few printed
digits and its scores agree to ten significant figures):

- LAPACK's `gesv` is called directly through the gufunc that `np.linalg.solve` itself uses, without its per-call checks
  (verified at import against `np.linalg.solve`, with the public routine as fallback; tested on NumPy 1.22.4, 1.26.4 and 2.5).
- Cross products and quaternion products are formed without `np.cross`'s axis bookkeeping and without temporary stacks, in the
  same order of operations.
- The strapdown prefix product runs in component-major layout (four contiguous rows) with one normalisation at the end instead
  of one per level; products of unit quaternions stay unit to rounding.
- The smoothers' steps need fewer NumPy calls: the hand-held measurement row (0, 0, 1, 1) is applied as sums, which is exact
  because the other terms are zero; the rotor's measurement variances are cached per row pattern.

**Memory.** The 17-state rotor smoother keeps only the filtered states, with each exactly symmetric covariance stored as its
upper triangle, and re-derives its predictions (identical values); the attitude pass collects its block statistics in
512-sample pieces; the renderer works on 512 rows at a time.

**Per stage** (Apple M3 Pro, median of five runs, same session; seconds and the stage's heap peak in MB):

| Stage | MH_01 B: 1.1.0 | MH_01 B: 1.2.0 | room2 A: 1.1.0 | room2 A: 1.2.0 |
|---|---|---|---|---|
| parse and grid | 0.054 s, 1.88 MB | 0.053 s, 1.88 MB | 0.043 s, 1.62 MB | 0.044 s, 1.62 MB |
| attitude (constant fit) | 0.039 s, 2.04 MB | 0.025 s, 2.01 MB | 0.083 s, 1.82 MB | 0.053 s, 1.70 MB |
| attitude (final) | 0.326 s, 2.57 MB | 0.093 s, 2.38 MB | 0.101 s, 1.91 MB | 0.065 s, 1.75 MB |
| measurements | 0.073 s, 2.52 MB | 0.049 s, 2.35 MB | 0.031 s, 2.11 MB | 0.020 s, 1.95 MB |
| guard (hand-held smoother) | 0.110 s, 2.39 MB | 0.081 s, 2.15 MB | | |
| position smoother | 0.235 s, 2.63 MB | 0.219 s, 2.15 MB | 0.297 s, 1.92 MB | 0.232 s, 1.82 MB |
| output | 0.084 s, 2.12 MB | 0.088 s, 1.82 MB | 0.059 s, 2.45 MB | 0.065 s, 2.13 MB |
| whole run | 0.956 s | 0.647 s | 0.641 s | 0.503 s |

(The repair and platform-gate stages are under 0.02 s and unchanged.) The leaner rotor smoother costs a little of its own
speed-up, and the smaller render pieces a little output time; both buy heap.

**A compile-time finding.** If tracing is already on while `main.py` is compiled, the compiler's own allocations count. The
early 1.2.0 source peaked at 14.0 MB there instead of 11.2 MB: CPython's parser doubles its token buffer when a file passes
32,768 tokens, and the new code had pushed the file from 32,550 to 33,914 tokens. Removing the code of the rejected flags and two
unused helpers brought it to 32,481 tokens and the compile peak back to 11.2–11.3 MB (1.1.0: 10.6–10.7 MB).

## 6. Validation of the release file

| Test | Result |
|---|---|
| T1 output contract | 34/34 official-format files (macOS arm64 and Linux x86-64) |
| T2 regression | 986/986 harness missions (five mission sets) byte-identical to the build before the clean-up; 985/986 to the build before the efficiency work |
| T3 protocol | 340 missions, 0 contract failures, 0 fallbacks, guard fired 0 times |
| T4 robustness | 935 inputs: 0 errors, 0 fallbacks, mean ATE vs v1.0.0 −4.15 % (stress), −9.10 % (windows), −17.96 % (rotations); 799 held-out inputs: −4.8 % / −7.7 % (1.1.0: −3.3 % / −6.1 %) |
| T5 efficiency | own heap 2.38 MB (MH_01), 6.75 MB at 10 minutes; worst 7.0 ms per IMU-second (Xeon) |
| T6 cold start | fresh environments with NumPy 1.22.4, 1.26.4 and 2.5.5: byte-identical outputs; Linux x86-64: 34/34 byte-identical to macOS; the `Dockerfile` built from scratch (`python:3.12-slim`, Linux arm64): 34/34 byte-identical |
| T7 edge cases | 37/37 |

## 7. What 1.2.0 does not fix

Low-frequency position and heading remain unobservable from an IMU alone: the Machine Hall ATE is still 1.8–3.9 m, and the EuRoC
orientation error under order B still averages 42°. Three flights are marginally worse than in 1.1.0 (MH_01 +1.1 %, V1_03
+0.8 %, V2_01 +0.7 %, within the seed-to-seed spread). The robustness cases more than 25 % worse than v1.0.0 are listed in
[`src/README.md`](../src/README.md#limitations-stated-plainly).
