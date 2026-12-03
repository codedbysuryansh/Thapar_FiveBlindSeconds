# Five Blind Seconds — IMU-only trajectory estimation under sensor degradation

Samsung PRISM XR Hackathon 2026 · Track 03 "Path Finder: Trajectory Estimation Under Sensor Degradation" · team **Thapar_FiveBlindSeconds** · version **1.2.0**

`main.py` reads one degraded IMU recording (EuRoC format, `imu0/data.csv`, zipped or not) and writes `estimated_trajectory.txt`
(TUM format): one 6-DoF pose for **every input row**, including duplicated rows and the rows of the final five blind seconds.
It is a single file that needs **Python ≥ 3.9 and NumPy ≥ 1.22 only**, runs on one CPU thread and uses no network, no other
input and no randomness.

## Run it

```bash
pip install -r requirements.txt                      # numpy>=1.22
python main.py path/to/input.zip estimated_trajectory.txt
```

| Argument form | Meaning |
|---|---|
| `python main.py INPUT [OUTPUT]` (also `-i/--input`, `-o/--output`) | `INPUT`: a `.zip` (searched for `*/imu0/data.csv`, else any `data.csv`, else the only `.csv`), a folder (same search) or a CSV file |
| `OUTPUT` a folder | writes `OUTPUT/estimated_trajectory.txt` |
| no arguments | searches the working folder for an input, writes `./estimated_trajectory.txt` |

The program prints the path it wrote and exits with code 0. It never leaves without a valid file: if estimation fails it falls
back to the hand-held branch, then to a motionless trajectory with gravity-levelled orientation, still one pose per row
(the fallback is reported on stderr).

Docker (the same two steps inside `python:3.12-slim`):

```bash
docker build -t fiveblindseconds .
docker run --rm -v "$PWD":/data fiveblindseconds input.zip estimated_trajectory.txt
```

Output lines are `"%d.%09d %.6f %.6f %.6f %.7f %.7f %.7f %.7f"`: timestamp in seconds written from the integer nanoseconds
(no floating-point rounding), position in metres, unit quaternion `qx qy qz qw` (body to world, z up).

## How it works

A strapdown integrator is a blindfolded walker counting steps: every miscount stays forever, so position error grows at least
with the square of time. This program instead asks which smooth, physically plausible path of a drone or of a hand-held device best
explains *every* accelerometer sample, before and after each moment, the way a detective reconstructs a route from all the
clues at once.

```
imu0/data.csv
 1 Ingest         uniform slot grid at the median time step; duplicated rows share a slot (one output row each);
                  zero, NaN and exact-repeat rows are invalid; missing rows become invalid slots
 2 Blind split    the trailing run of invalid slots is the blind window (predicted, never fitted)
 3 Repair         implausible |a| windows invalid; isolated spikes interpolated
 4 Platform gate  rigidity of the thrust axis (gap-filled, one 1 Hz low-pass): rotor if the lock statistic < 0.035
 5 Attitude       Ornstein-Uhlenbeck gyro bridge across gaps -> strapdown -> integrated-random-walk gravity smoother
                  (12.5 Hz block means, time constant 3 s; rotation uncertainty min(k2*T^2/2, 1 rad) across a gap of length T)
                  -> tilt correction (rotor: applied incrementally, a path-ordered product of small shortest arcs, which
                  also removes the turn a wandering tilt leaves); gyro bias: rotor -> penalised 20 s linear spline;
                  hand-held -> constant / rest-anchored unless a drift test fires; hand-held with a clean gyro -> final
                  attitude with a 24 s time constant
 6 Position       world-frame specific force is a MEASUREMENT of a stochastic motion prior; Kalman filter + RTS smoother
                    rotor     : spring-damper prior + accelerometer bias + rotor-drag rows + lever arm (17 states, 25 Hz)
                    hand-held : Matern-5/2 stationary prior + accelerometer bias (100 Hz)
                  zero-velocity rows at genuine rest (quietest half of the 0.5 s windows with gyro sd < 0.06 rad/s, which
                  includes a drone on the ground with its rotors spinning); no drag rows at rest;
                  accelerometer-bias variance + 0.25*min(1, T/2 s) after every gap
 7 Guard, switch  rotor solution's RMS radius > 12x the hand-held one -> hand-held solution; otherwise, if the radius is
                  >= 1.7 m (large workspace), smooth again with a steady drag-row offset and keep that solution only if it
                  passes the same guard
 8 Blind window   rotor: smoothed velocity at failure, decaying with a 0.5 s time constant; hand-held: the smoother's prediction;
                  orientation held
 9 Output         one pose per input row, input order
```

Why these choices: the organisers' degradation produces thousands of 5 ms drops; a filter that resets its uncertainty at every
gap (as most designs do) breaks on that pattern, and a per-segment low-pass breaks the platform statistic. Steps 4–6 are built
around gap length. The full study of version 1.0 is in `docs/PHASE3_FINAL_RESEARCH_AND_ARCHITECTURE_FREEZE.md`.

### What changed in 1.2.0, and why

Version 1.2.0 continues the same registered programme (screen on one mission set, confirm on two others never used for the
choice, every candidate and its verdict kept in the registry). Three changes to the drone (rotor) path survived; the hand-held
path is unchanged, so every TUM-VI number below is identical to 1.1.0. A separate round of efficiency work leaves the outputs
byte for byte as they were.

1. **A tilt correction that also undoes the turn that tilt drift leaves behind.** The gyro-only attitude drifts in tilt, and the
   gravity smoother says how to level it. When the tilt error wanders around (by many degrees under the noisy-gyro
   degradation), the open-loop attitude also turns about the vertical, purely by geometry: a frame tilted around a loop and back
   returns rotated by the solid angle the loop enclosed (holonomy, the effect behind the Foucault pendulum and behind
   parallel-parking a car with forward and backward moves only). Version 1.1.0 levelled every sample with one shortest-arc
   rotation from its current drifted attitude, which removes the tilt but leaves that turn in. Version 1.2.0 accumulates the
   correction along the path instead: a path-ordered product of small shortest arcs, one per 2,048 samples (about 10 s), each
   computed in the already-corrected frame, also inside the gyro-bias iterations. Undoing the tilt where it happened undoes
   the turn with it.
2. **Rest windows that one moving window cannot veto.** Zero-velocity rows need genuine rest. Version 1.1.0 rejected a whole
   cluster of candidate rest windows when their mean gyro readings disagreed; 1.2.0 drops only the windows that disagree by more
   than their own noise allows and re-tests the rest of the cluster, so a single disturbed window no longer vetoes the anchor of
   its whole cluster (drone path only: on the hand-held recordings the stricter rule was better). Removing it from 1.2.0
   costs 2.0 % on both confirmation sets.
3. **Two gyro-bias iterations instead of six (drone path).** With the cleaner tilt correction the bias spline converges faster:
   on the screening set three iterations were as good as six (−3.52 % and −3.48 % against 1.1.0), and on a confirmation set two
   were as good as three (+0.03 % [−0.19, +0.20]). Each iteration is a full pass over the flight.

Together, against 1.1.0 on the EuRoC composite: −6.6 % [−11.8, −1.3] and −5.2 % [−11.2, −1.0] on the two confirmation sets;
on the protocol below, ATE −4.8 %, blind window −7.2 % and orientation −13.6 % (MH_05: from 56° to 18°). Not every set moves:
on a fifth set (DEV2, seeds 2001–2004, on which an early version of the package was also run) the EuRoC composite does not change (−0.2 % [−2.1, +2.5]), although the orientation error falls (−5.9 % [−17.5, +0.5]).

**Efficiency, with identical outputs.** Profiling showed the time going into NumPy's per-call overhead in the smoothers' step
loops and into the quaternion prefix product of the strapdown. Version 1.2.0 calls LAPACK's solver directly (the routine
`np.linalg.solve` itself calls, without its per-call checks), forms cross and quaternion products without temporary stacks, runs
the strapdown prefix product in component-major layout with one normalisation at the end, and needs fewer NumPy calls per smoother
step. On the memory side, the 17-state rotor smoother keeps only filtered states with packed (upper-triangle) covariances and
re-derives its predictions, the attitude pass collects its block statistics in smaller pieces, and the renderer works on 512 rows
at a time. Of the 986 regression missions, 985 give byte-identical output files; in the remaining one (a hand-held recording) a
different rounding order changes a few printed digits and the scores agree to ten significant figures. Together with the two
bias iterations, the worst public file runs 32 % faster on the M3 Pro and 50 % faster on the Xeon than 1.1.0, and its own
heap falls from 2.63 MB to 2.38 MB.

Tested in 1.2.0 and not adopted: a ridge on the heading-axis bias increments; a heading-axis bias taken from the mean gyro; a
per-block (heteroscedastic) accelerometer noise level; other knot spacings and smoothness weights of the bias spline (none
better by more than 0.25 %); holding the last position through the blind window (−0.45 % on the screening set, not confirmed:
−0.15 % [−0.59, +0.23] and fewer points on the stress set); a shorter blind damping (0.2 s); and the smoothers at half rate
(about 20 % faster, but 0.75 % worse on EuRoC and 1.9 % worse on TUM-VI).

### What changed in 1.1.0, and why

Version 1.1.0 comes out of a registered optimisation programme: about 160 candidates (the rejected ones are kept with their
reasons) ran on the same official degradation and were compared mission by mission with the previous version; a change was
screened on one set of seeds, replicated on a second and confirmed on a third that was never used for a choice. Three changes
survived:

1. **Ground handling for drones.** A drone standing on the ground with its rotors spinning now counts as "at rest", and the
   rotor-drag rows are dropped there. On the ground the accelerometer measures the push of the floor, not air drag: the old
   model learned an offset of about −0.65 m/s² there and needed about 20 s after take-off to unlearn it.
2. **A steady drag offset in large workspaces.** Think of the drag-row offset as the tare of a kitchen scale. In the large
   Machine Hall it stays put for the whole flight, so the program fixes the tare and every drag row then carries velocity
   information; in the small Vicon rooms it wanders, so the program keeps re-taring as before. The choice is made on the size
   of the first (loose) solution after the radius guard has checked that solution, and the steady solution must pass the same
   guard. (An earlier build checked the guard after the switch; the robustness suite showed the guard then rejecting sound
   Machine Hall solutions, so the order was fixed before release.)
3. **A calmer tilt estimate for hand-held devices.** When the gyro is clean (constant bias, residual bias ≤ 0.002 rad/s, sample
   noise ≤ 0.04 rad/s), the final attitude uses a 24 s gravity smoother instead of 3 s: a spirit level with a heavier damper,
   so a quick arm swing no longer tips it and less motion leaks into the tilt.

Tested and not adopted, among others: a learned velocity model (a 1-D CNN trained leave-one-environment-out is worse than the
physics at every weighting; trained on the test sequences themselves it would gain about 9 % on our development set, which is
memorisation and was not used), soft or ratio-gated drag switches, a drag-offset-wander statistic (better on the official data,
but it switches the small rooms on under strong accelerometer drifts), shorter hand-held time constants and re-tuned motion
priors (no gain above 0.5 %).

## Accuracy (our evaluation, not an official score)

The organisers' `degrade_imu.py`, unmodified, applied to the 17 public sequences (11 EuRoC MAV flights, 6 TUM-VI rooms), both
plausible column orders, seeds 42 and 5–13 (340 missions); SE(3) Umeyama alignment over all output rows, as the FAQ describes.
Seeds 5–13 were never used to choose anything in 1.1.0 or 1.2.0; seed 42 (the 34 official-format files) was used in 1.2.0 to
diagnose the heading drift, so the change on seeds 5–13 alone is given as well. "Motionless" (all positions zero) is the honest
floor every IMU-only method must beat. Change: relative change of the mean, with a 95 % bootstrap interval that resamples whole
sequences.

| Group (missions) | Metric (m) | Motionless | v1.0.0 | v1.1.0 | **v1.2.0** | Change v1.1.0 → v1.2.0 | Change v1.0.0 → v1.2.0 |
|---|---|---|---|---|---|---|---|
| EuRoC (220) | ATE | 3.448 | 2.670 | 2.294 | **2.184** | −4.8 % [−9.9, −0.8] | −18.2 % [−27.5, −6.3] |
|  | waypoints (8 per mission) | 3.248 | 2.488 | 2.096 | **2.000** | −4.6 % [−9.5, −0.5] | −19.6 % [−30.2, −5.7] |
|  | blind 5 s, mean error | 3.083 | 2.764 | 2.675 | **2.484** | −7.2 % [−15.5, +0.8] | −10.1 % [−19.4, −0.4] |
|  | 1 s after each dropout of ≥ 5 samples | 3.045 | 2.285 | 1.982 | **1.892** | −4.6 % [−8.3, −0.8] | −17.2 % [−27.5, −4.3] |
|  | orientation error (degrees) | 139.0 | 44.0 | 42.8 | **37.0** | −13.6 % [−33.7, −4.4] | −15.9 % [−35.9, −3.7] |
| TUM-VI rooms (120) | ATE | 1.080 | 0.451 | 0.418 | **0.418** | identical (path unchanged) | −7.3 % [−13.8, +1.5] |
|  | waypoints (8 per mission) | 1.110 | 0.388 | 0.343 | **0.343** | identical (path unchanged) | −11.4 % [−18.1, +0.3] |
|  | blind 5 s, mean error | 0.614 | 0.599 | 0.593 | **0.593** | identical (path unchanged) | −1.0 % [−6.8, +5.2] |
|  | 1 s after each dropout of ≥ 5 samples | 1.025 | 0.408 | 0.387 | **0.387** | identical (path unchanged) | −5.2 % [−10.4, +2.4] |
|  | orientation error (degrees) | 102.0 | 6.6 | 6.8 | **6.8** | identical (path unchanged) | +2.4 % [−0.3, +6.9] |

On seeds 5–13 alone (198 EuRoC missions) the changes from v1.1.0 to v1.2.0 are: ATE −4.3 % [−8.2, −0.8], waypoints −4.2 % [−8.2, −0.5], blind −5.8 % [−13.1, +1.8], after dropouts −4.1 % [−7.3, −0.8], orientation −12.3 % [−29.9, −3.8]; by column order, ATE −3.4 % [−8.9, +0.1] (order A) and −5.2 % [−8.3, −1.4] (order B).

Per sequence (ATE in m, 20 missions each; orientation error in degrees):

| Sequence | Motionless | v1.0.0 | v1.1.0 | **v1.2.0** | Change v1.1.0 → v1.2.0 | Orientation v1.1.0 → v1.2.0 |
|---|---|---|---|---|---|---|
| MH_01_easy | 4.33 | 4.14 | 3.91 | **3.95** | +1.1 % | 64.5° → 61.2° |
| MH_02_easy | 4.66 | 4.30 | 3.89 | **3.68** | −5.2 % | 53.1° → 49.4° |
| MH_03_medium | 3.58 | 2.60 | 2.00 | **1.83** | −8.6 % | 26.2° → 20.1° |
| MH_04_difficult | 6.81 | 4.93 | 3.47 | **3.38** | −2.5 % | 24.0° → 20.9° |
| MH_05_difficult | 6.87 | 5.16 | 3.81 | **3.09** | −18.8 % | 56.0° → 18.2° |
| V1_01_easy | 1.85 | 1.60 | 1.57 | **1.52** | −2.7 % | 35.9° → 36.7° |
| V1_02_medium | 1.78 | 0.98 | 0.96 | **0.92** | −4.4 % | 9.1° → 7.5° |
| V1_03_difficult | 1.58 | 0.96 | 0.95 | **0.96** | +0.8 % | 22.5° → 21.8° |
| V2_01_easy | 2.30 | 2.13 | 2.12 | **2.14** | +0.7 % | 162.5° → 156.1° |
| V2_02_medium | 2.11 | 1.32 | 1.32 | **1.30** | −1.2 % | 6.9° → 5.5° |
| V2_03_difficult | 2.06 | 1.26 | 1.26 | **1.26** | +0.0 % | 9.9° → 9.1° |
| room1 | 1.00 | 0.34 | 0.32 | **0.32** | identical | 11.0° → 11.0° |
| room2 | 1.22 | 0.30 | 0.30 | **0.30** | identical | 9.3° → 9.3° |
| room3 | 1.25 | 0.41 | 0.44 | **0.44** | identical | 3.8° → 3.8° |
| room4 | 1.08 | 0.81 | 0.69 | **0.69** | identical | 8.7° → 8.7° |
| room5 | 0.93 | 0.41 | 0.42 | **0.42** | identical | 3.9° → 3.9° |
| room6 | 0.99 | 0.43 | 0.34 | **0.34** | identical | 3.9° → 3.9° |

Orientation is compared after the SE(3) alignment fitted on positions; on V2_01, whose position estimate is close to the
motionless floor, that alignment's heading is poorly determined, which inflates its orientation figure.

0 contract failures, 0 fallbacks, and the radius guard fired on 0 of the 340 missions.

Reproduce (needs your own EuRoC and TUM-VI copies, the organisers' `degrade_imu.py` and pandas, which that script uses;
a few minutes on 10 cores):

```bash
python tools/evaluate.py --protocol --degrade path/to/degrade_imu.py --euroc path/to/euroc --tumvi path/to/tumvi \
       --seeds 42,5,6,7,8,9,10,11,12,13 --procs 10
```

`--euroc` expects `<name>/mav0/` folders, `--tumvi` the `dataset-<room>_512_16/mav0/` folders. Each mission is degraded, run through
`main.py`, written in the submission format and scored from that file; the rotor-drag coefficient of each flight is the mean of
the other ten flights' fits (`--k-drag loso`, the default). To score one output: `python tools/evaluate.py estimated_trajectory.txt
input.zip mav0/state_groundtruth_estimate0/data.csv` (`--gt-tum gt.txt` also writes the ground truth for `evo_ape tum gt.txt
estimated_trajectory.txt -a`, which agrees with our ATE to 5e-7 m).

## Efficiency (measured on this `main.py`, complete program)

Heap is the tracemalloc peak; the organisers' measurement window is not published, so four windows are reported:
**own** = after `import numpy` and `import main` (our data structures and buffers, the FAQ's definition);
**+main** = after `import numpy` only, with `main` loaded from its cached bytecode; **whole** = from before `import numpy`
(NumPy's import alone is 7.5–8.1 MB); **+interp** = `python -X tracemalloc`. Runtime excludes start-up, which is listed
separately. 1 MB = 10^6 bytes.

| Input (IMU seconds) | Machine | own | +main | whole | +interp | ms per IMU-second | start-up s |
|---|---|---|---|---|---|---|---|
| MH_01 order B (184 s, rotor, worst public file) | Apple M3 Pro | 2.38 | 2.90 | 10.37 | 12.19 | 3.5 | 0.06 |
|  | 2.1 GHz Xeon cloud vCPU | 2.37 | 2.91 | 10.96 | 13.01 | 5.3 | 0.09 |
| room2 order A (144 s, hand-held) | Apple M3 Pro | 2.13 | 2.64 | 10.12 | 11.93 | 3.5 | 0.06 |
|  | 2.1 GHz Xeon cloud vCPU | 2.13 | 2.66 | 10.71 | 12.76 | 6.7 | 0.09 |
| 10-minute rotor input (600 s) | Apple M3 Pro | 6.75 | 7.27 | 14.75 | 16.56 | 4.7 | 0.06 |
|  | 2.1 GHz Xeon cloud vCPU | 6.76 | 7.29 | 15.33 | 17.38 | 7.0 | 0.08 |
| 10-minute hand-held input (600 s) | Apple M3 Pro | 6.59 | 7.11 | 14.59 | 16.40 | 3.5 | 0.06 |
|  | 2.1 GHz Xeon cloud vCPU | 6.60 | 7.12 | 15.17 | 17.22 | 5.9 | 0.09 |

Runtime is the median of five runs (three for the Xeon's 10-minute inputs); Apple M3 Pro: macOS, Python 3.12.7, NumPy 2.5.4; Xeon: Linux, Python 3.13.18, NumPy 2.5.3 (cloud vCPU timings vary by about ±15 % from run to run). Against 1.1.0, measured in the same session on the
same machines: on the M3 Pro, runtime −32 % on MH_01, −22 % on room2, −32 % on the 10-minute rotor input and −23 % on the 10-minute hand-held one; own heap 2.63 → 2.38 MB (MH_01), 2.45 → 2.13 MB (room2), 6.86 → 6.75 MB (10-minute rotor). The 10-minute inputs gain less memory because there the per-sample arrays (raw samples, slot times)
dominate. If tracing is already on when `main.py` itself is compiled (a first import without `__pycache__`, or `runpy` under
tracing), the compilation alone peaks at 11.2–11.3 MB on CPython 3.10–3.13 (1.1.0: 10.6–10.7 MB) and releases all but 0.5–0.6 MB before estimation starts; 1.2.0 keeps its
source below 32,768 tokens, where CPython's parser doubles its token buffer (about 2 MB more). `metadata.json` holds the full
measurements (both machines, all windows, per-stage time and heap, versions). Reproduce with `python tools/measure.py INPUT`.

## Tests (all run on this `main.py`; its SHA-256 is in `metadata.json`)

| Test | What it checks | Result |
|---|---|---|
| T1 contract | rows out = rows in, 8 single-space fields, timestamps = `%d.%09d` of the input ns, decimals, unit quaternions (`tools/check_output.py`) | 34/34 official-format files on macOS arm64; 34/34 on Linux x86-64 |
| T2 regression | byte identity with the registered research builds of the same configuration (5 mission sets, both orders, 17 sequences) | 986/986 harness missions identical to the build before the clean-up of unused code; 985/986 to the build before the efficiency work (the remaining one agrees to ten significant figures) |
| T3 protocol | 340 missions, the accuracy table above | 0 contract failures, 0 fallbacks, and the radius guard fired on 0 of the 340 missions |
| T4 robustness | the 935 inputs of version 1.0 (29-condition stress suite, official-degradation windows, rotated sensor frames) and 799 held-out inputs (the stress suite with a new seed, windows of seed-7 files) | 0 errors, 0 fallbacks; mean ATE vs v1.0.0: −4.15 % (stress), −9.10 % (windows), −17.96 % (rotations), −4.8 % / −7.7 % on the held-out sets (1.1.0: −3.3 % / −6.1 %); one bias-mode decision changes (as in 1.1.0); the radius guard no longer fires on eight stress variants of MH_02 (the drone solution is sound there now); the cases more than 25 % worse are listed under Limitations |
| T5 efficiency | heap and runtime (§ Efficiency) | own heap ≤ 2.38 MB at 3 min, 6.75 MB at 10 min; worst runtime 7.0 ms per IMU-second (2.1 GHz Xeon) |
| T6 cold start | fresh macOS environments with only `main.py`, `requirements.txt` and NumPy from PyPI (Python 3.13.7 + NumPy 2.5.5, Python 3.10.20 + NumPy 1.22.4, Python 3.10.20 + NumPy 1.26.4; the drone file also on NumPy 1.22.4); Linux x86-64 (Python 3.13.18, NumPy 2.5.3); the `Dockerfile` built from scratch and run on all 34 official-format inputs (`python:3.12-slim`, Python 3.12.16, NumPy 2.5.5, Linux arm64) | every output byte-identical to the development build; 34/34 Linux outputs byte-identical to macOS; 34/34 container outputs byte-identical to macOS |
| T7 edge cases | 37 inputs: headers, CRLF, blank lines, spaces, scientific notation, nested zips, no blind window, 1–2 rows, all-zero, duplicates, NaN, long gaps, non-monotonic time, unit errors, CLI forms | 37/37 (`tests/test_edge_cases.py`) |
| renderer | the output formatter against `%`-formatting | 10^7 random rows and the edge cases: 0 mismatches (`tests/test_render.py`) |

## Limitations (stated plainly)

- **Physics.** Low-frequency position is not observable from an IMU. On the Machine Hall flights (20–40 m paths in a large hall)
  the ATE stays at about 1.8–3.9 m, 9–55 % below the motionless floor; the blind-window error is dominated by the error already present when the IMU dies (a perfect predictor of the
  blind motion would lower it by only 6–8 % on EuRoC). Heading is not observable from gravity either: under the column-order-B
  degradation (gyro noise about 0.18 rad/s and a fast gyro-bias walk) the EuRoC orientation error is still 42° on average.
- **Where 1.2.0 is not better.** Three EuRoC flights are marginally worse than in 1.1.0 (MH_01_easy +1.1 %, V1_03_difficult +0.8 %, V2_01_easy +0.7 %), within the seed-to-seed spread; the anchored blind displacement (the motion predicted inside the window, measured from the last pose) changes by −2.1 % [−8.8, +3.5] on EuRoC; the hand-held path, and so every TUM-VI result, is unchanged by design.
- **Robustness beyond the official script.** Against v1.0.0, 13 of the 935 robustness inputs are more than 25 % worse in 1.2.0 — stress conditions: L3 (V2_02_medium +47 %); ramp_r_0.0005 (room1 +52 %); ramp_x_0.01 (MH_02_easy +27 %, V1_01_easy +26 %); rampwin_0.05_10s_persist (V1_01_easy +35 %); acc_ramp_1 (MH_03_medium +30 %, V2_02_medium +186 %, room1 +29 %); official-degradation windows: room5, window s60 (order A +25 %, order B +42 %); V2_02_medium, window m20_50 (order A +47 %, order B +31 %); V2_01_easy, window m50_80 (order B +63 %). These are gyro-bias ramps (`ramp_r_*` / `ramp_x_*`: a bias growing at the given rate in rad/s per second, `rampwin`: a 10 s ramp that stays), an accelerometer bias ramp to 1 m/s² (`acc_ramp_1`, more than ten times the official walk), our heaviest combined degradation (`L3`: noise 0.1 rad/s and 1 m/s², biases 0.05 rad/s and 0.5 m/s², three 2 s gaps) and recordings cut to a short window (`m20_50` keeps 20–50 % of the file, `m50_80` 50–80 %, `s60` starts at 60 %). None of these situations occurs in a full recording degraded by the
  organisers' script, where no sequence is more than 1.1 % worse than in 1.1.0 on average.
- **Validation scope.** Four environments, two platforms, two IMUs, sequences of at most 184 s. Hidden data from another platform
  (for example a head-mounted device) could sit near the platform-gate threshold; the radius guard is the second line of defence.
- **Unknown evaluation details.** The tracemalloc window, the grading machine, the column order fed to the degradation script and
  the exact waypoint / blind / dropout definitions are not published; every number above is our own measurement.
- **Very long inputs.** Every large structure is linear in the input length (about 50 bytes per IMU sample, 10 kB per
  IMU-second at 200 Hz): 2.4 MB own heap at 3 minutes, 6.8 MB at 10 minutes, so 8 MB is reached at about 12 minutes (about 11 minutes in the stricter after-NumPy window), extrapolated from the two measurements. In the rare case where the gravity-health check
  fails (1 of 374 rotor missions in our 1.1.0 tests) the gyro-bias start is a full-rate array (24 more bytes per sample), so on
  that path the limit is reached at about 8 minutes.
- **Sensor-frame sensitivity.** Under the column-order-B degradation (gyro noise ~0.18 rad/s) the rotor estimate moves by
  0.1–0.3 m between rotated sensor frames, without a systematic penalty.

## Files

| Path | Content |
|---|---|
| `main.py` | the estimator (everything needed at inference) |
| `requirements.txt`, `Dockerfile` | environment |
| `tools/check_output.py` | output-contract checker (standard library only) |
| `tools/measure.py` | heap (four windows), runtime and start-up measurement |
| `tools/make_samples.py` | official-format inputs from local EuRoC / TUM-VI copies with the organisers' `degrade_imu.py` (both column orders, any seeds) |
| `tools/evaluate.py` | SE(3) Umeyama ATE, waypoint, blind and dropout proxies, RPE; `--protocol` reproduces the accuracy table |
| `tests/test_edge_cases.py`, `tests/test_render.py` | edge cases (T7); output renderer vs `%`-formatting on 10^7 random rows |
| `metadata.json` | measured memory and runtime, machines, versions |

## Data and licences

No dataset file is included. EuRoC MAV: M. Burri et al., "The EuRoC micro aerial vehicle datasets", IJRR 2016; ETH Research
Collection, DOI 10.3929/ethz-b-000690084, "In Copyright – Non-Commercial Use Permitted". TUM-VI: D. Schubert et al., "The TUM VI
Benchmark for Evaluating Visual-Inertial Odometry", IROS 2018; data licensed CC BY 4.0. The organisers' `degrade_imu.py` was used
unmodified (SHA-256 `cc7398db…2f31`) and is not redistributed here.
