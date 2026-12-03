# Champion v1.2.0 (immutable)

Promoted 1 Dec 2026 by the v1.2 round of the optimisation programme (registry entry V12-RC7). The folder
`champion/v1.2.0/` is read-only and carries the macOS user-immutable flag; `champion/v1.1.0/` and `champion/v1.0.0/` stay untouched.

## What it is

- `release/` is the release folder `rc12/` at promotion time: main.py, requirements.txt, Dockerfile, README.md, metadata.json,
  tools/ and tests/ (bytecode caches excluded).
- `logs/` holds the regression of this exact main.py: T1 (macOS arm64 and Linux x86-64 output hashes), T3 official protocol
  (log and per-mission JSON), T4 on the Phase 4 robustness inputs (log, JSON, verdict) and on the held-out set, T5 measurements
  (Apple M3 Pro, 2.1 GHz Xeon, v1.1.0 measured in the same sessions, compile transient), T6 (fresh macOS environments, Linux
  x86-64), T7 and the renderer test.
- `evidence/` holds the programme rules, the registry (registry.json, REGISTRY.md: entries V12-*) and the protocol tables.
- `SHA256SUMS` lists every file in the folder except itself.

## Identity

- main.py SHA-256: 84f417845d92f26024b596d447a5aed6f21ce5f8825a7dc14aa0838d88cb4656, `__version__ = "1.2.0"`, 32,481 source tokens.
- Configuration: v1.1.0 + rotor path: incremental path-ordered tilt correction (2048-slot steps, also inside the bias
  iterations), robust rest clusters, 2 Gauss-Newton iterations for the bias spline. Hand-held path identical to v1.1.0.
- Efficiency changes with byte-identical outputs (985/986 harness missions vs the unoptimised build; 986/986 vs the build before
  the clean-up of unused code; 849/850 and 850/850 at promotion, before the fifth mission set DEV2 was added).

## Verified behaviour

- T3 (seeds 42 + 5-13, both orders, 340 missions): EuRoC ATE 2.184 m (v1.1.0 2.294, -4.8 % [-9.9, -0.8]), waypoints -4.6 %,
  blind -7.2 % [-15.5, +0.8], after dropouts -4.6 %, orientation -13.6 % [-33.7, -4.4]; TUM-VI identical to v1.1.0;
  0 contract failures, 0 fallbacks, guard fired 0 times.
- T4: 0 errors, 0 fallbacks; vs v1.0.0 E46 -4.15 %, E55 -9.10 %, E60 -17.96 %; held-out E46 seed 1 -4.8 %, F55 -7.7 %.
- T5 (Apple M3 Pro): MH_01 B 3.5 ms per IMU-second, own heap 2.38 MB (v1.1.0 5.1 ms, 2.63 MB, same session).
- T6: byte-identical in fresh environments with NumPy 1.22.4, 1.26.4, 2.5.5, on Linux x86-64 (34/34) and in the Docker
  container built from the shipped `Dockerfile` (`python:3.12-slim`, Python 3.12.16, NumPy 2.5.5, Linux arm64; 34/34).
- T7 37/37; renderer 10^7 rows, 0 mismatches.

## Additions before publication (1 Dec 2026, afternoon)

Documentation only; `main.py` is unchanged (same SHA-256). The promotion folder `champion/v1.2.0/` stays as it was; the
additions are recorded in `champion/v1.2.0-docrev1/` (read-only, with its own SHA256SUMS).

- T2 extended to the fifth harness mission set (DEV2, seeds 2001-2004, 136 missions): 136/136 byte-identical for both steps,
  so 986/986 against the build before the clean-up and 985/986 against the build before the efficiency work.
- T6 in a container: the shipped `Dockerfile` built from scratch and run on all 34 official-format inputs, 34/34 outputs
  byte-identical to the macOS development run.
- Accuracy on DEV2 against v1.1.0 (not a confirmation set; an early version of the package had been run on it): EuRoC
  composite -0.21 % [-2.08, +2.49], orientation -5.9 % [-17.5, +0.5]. Now stated in the README and the Phase 6 report.
- README wording: the tilt-correction line now says that the path-ordered correction also removes the turn a wandering
  tilt leaves (consistent with the holonomy explanation), instead of saying that it adds no heading.
