#!/usr/bin/env python3
"""v12_diag.py - Round-2 diagnostics on a candidate (research only; ground truth used for scoring only).

For every mission of a set: run the candidate in-process, then measure
  * the error profile around the failure F (first half, F-15..F-5, F-5..F-1, F-1..F, blind) after the official alignment,
  * post-hoc blind-window variants (displacement scaled by s; s = 0 is hold, s = 1 the candidate's own rule),
  * RPE over 1 s windows that start AND end before the failure (pre-failure RPE, comparable to other reports),
  * the error if the whole trajectory were rescaled about its centroid (amplitude diagnostic, oracle only).
  v12_diag.py CAND --set DEV [--procs 11] [--out FILE]
"""
import os, sys, json, time, argparse, tempfile, shutil
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fbsopt as F                                                       # noqa: E402
EV = F.EV
SCALES = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5)
AMPS = (0.7, 0.85, 1.0, 1.2, 1.5, 2.0)

def win_err(er, sel):
    return float(np.mean(er[sel])) if sel.any() else float("nan")

def analyse(m, p, q):
    fin = np.isfinite(p).all(1); A = m.ok & fin
    Rm, tt = EV.umeyama(p[A], m.gp[A]); e = p @ Rm.T + tt - m.gp; er = np.linalg.norm(e, axis=1)
    Tp = m.T - 5.0; pre = A & ~m.blind; b = A & m.blind; t = m.t
    out = dict(T=float(m.T))
    out["w_half1"] = win_err(er, pre & (t < Tp / 2)); out["w_half2"] = win_err(er, pre & (t >= Tp / 2))
    out["w_f15_5"] = win_err(er, pre & (t >= Tp - 15) & (t < Tp - 5)); out["w_f5_1"] = win_err(er, pre & (t >= Tp - 5) & (t < Tp - 1))
    out["w_f1_0"] = win_err(er, pre & (t >= Tp - 1)); out["w_blind"] = win_err(er, b)
    # horizontal / vertical split of the error near the end
    out["h_f1_0"] = win_err(np.linalg.norm(e[:, :2], axis=1), pre & (t >= Tp - 1)); out["v_f1_0"] = win_err(np.abs(e[:, 2]), pre & (t >= Tp - 1))
    # post-hoc blind variants: p_b = p_L + s (p_b - p_L), full re-scoring (alignment refitted)
    L = int(np.where(pre)[0][-1]); bi = np.where(m.blind)[0]
    for s in SCALES:
        pp = p.copy(); pp[bi] = p[L] + s * (p[bi] - p[L]); sc = EV.score(m, pp, None); out["b_abs_s%.2f" % s] = sc["b_abs"]; out["ate_s%.2f" % s] = sc["ate"]; out["wp_s%.2f" % s] = sc["wp"]
    # amplitude oracle: scale the whole trajectory about its centroid, re-score
    c = p[A].mean(0)
    for a_ in AMPS:
        pp = c + a_ * (p - c); sc = EV.score(m, pp, None); out["ate_a%.2f" % a_] = sc["ate"]; out["b_abs_a%.2f" % a_] = sc["b_abs"]; out["wp_a%.2f" % a_] = sc["wp"]
    # pre-failure RPE (1 s windows entirely before the failure) and all-window RPE
    qn = q / np.linalg.norm(q, axis=1, keepdims=True); idx = np.where(A)[0]; d = int(round(m.fs))
    k0 = np.arange(0, len(idx) - d, d); k1 = k0 + d; pe, pg = p[idx], m.gp[idx]; qe, qg = qn[idx], m.gq[idx]
    te = EV.qrot(EV.qconj(qe[k0]), pe[k1] - pe[k0]); tg = EV.qrot(EV.qconj(qg[k0]), pg[k1] - pg[k0])
    dRg = EV.qmul(EV.qconj(qg[k0]), qg[k1]); dRe = EV.qmul(EV.qconj(qe[k0]), qe[k1])
    et = np.sum((te - tg) ** 2, 1); erot = EV.qangle(EV.qmul(EV.qconj(dRg), dRe)) ** 2
    prew = ~m.blind[idx[k1]]
    out["rpe_t_pre"] = float(np.sqrt(np.mean(et[prew]))); out["rpe_r_pre"] = float(np.sqrt(np.mean(erot[prew])))
    out["rpe_t_all"] = float(np.sqrt(np.mean(et))); out["rpe_r_all"] = float(np.sqrt(np.mean(erot)))
    # height statistics
    out["z_std_est"] = float(np.std(p[A, 2])); out["z_std_gt"] = float(np.std(m.gp[A, 2]))
    zc = np.corrcoef((p @ Rm.T)[A, 2], m.gp[A, 2])[0, 1]; out["z_corr"] = float(zc)
    # radius
    out["rad_est"] = float(np.sqrt(np.mean(np.sum((p[A] - p[A].mean(0)) ** 2, 1)))); out["rad_gt"] = float(np.sqrt(np.mean(np.sum((m.gp[A] - m.gp[A].mean(0)) ** 2, 1))))
    # heading / tilt error after the best constant rotation fitted on pre-failure orientations
    Re = qmat(qn); Rg = qmat(m.gq); sel = A & ~m.blind
    Mx = np.einsum("nij,nkj->ik", Rg[sel], Re[sel]); U, S_, Vt = np.linalg.svd(Mx); C = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    E = np.einsum("ij,njk,nlk->nil", C, Re, Rg); tilt = np.degrees(np.arccos(np.clip(E[:, 2, 2], -1, 1))); yaw = np.degrees(np.arctan2(E[:, 1, 0] - E[:, 0, 1], E[:, 0, 0] + E[:, 1, 1]))
    last = sel & (m.t > m.T - 25)
    out["yaw_rms"] = float(np.sqrt(np.mean(yaw[sel] ** 2))); out["tilt_rms"] = float(np.sqrt(np.mean(tilt[sel] ** 2))); out["yaw_last"] = float(np.sqrt(np.mean(yaw[last] ** 2)))
    sc = EV.score(m, p, q); out.update({"sc_" + k: v for k, v in sc.items()})
    return out

def qmat(q):
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1), np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)

def _job(job):
    cid, n, tag = job; M, cfg = F.load_candidate(cid); zf = os.path.join(F.CACHE, "missions", tag + ".zip"); z = np.load(os.path.join(F.CACHE, "missions", tag + ".npz"))
    tno = z["tno"]; kd = F.k_loso(n); od = tempfile.mkdtemp(prefix="v12d_"); est = os.path.join(od, "est.txt")
    try:
        _p, info = M.run(zf, est, k_drag=kd); ens, p, q = EV.read_estimate(est); m = EV.mission(tno, F.gt_cached(n)); r = analyse(m, p, q)
        r.update(tag=tag, name=n, dataset=F.dataset(n), order=tag.split("_")[-1][0], info={k: (v if isinstance(v, (bool, int, str)) or v is None else float(v)) for k, v in info.items()})
        r["motionless"] = json.loads(str(z["motionless"]))
    except Exception as ex:                                                 # noqa: BLE001
        r = dict(tag=tag, name=n, error=repr(ex))
    shutil.rmtree(od, ignore_errors=True); return r

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cid"); ap.add_argument("--set", default="DEV"); ap.add_argument("--procs", type=int, default=11); ap.add_argument("--out", default="")
    ap.add_argument("--seqs", default="")
    a = ap.parse_args(); ms = F.missions(a.set, a.seqs.split(",") if a.seqs else None); jobs = [(a.cid, n, tag) for n, _sp, tag in ms]; t0 = time.time()
    from multiprocessing import get_context
    with get_context("spawn").Pool(a.procs) as pool: res = list(pool.imap_unordered(_job, jobs, chunksize=1))
    res.sort(key=lambda r: r["tag"]); out = a.out or os.path.join(F.cdir(a.cid), "v12diag_%s.json" % a.set)
    json.dump(dict(cid=a.cid, set=a.set, seconds=time.time() - t0, missions=res), open(out, "w"), indent=1)
    bad = [r for r in res if "error" in r]; print("done %d missions in %.1f s, %d errors -> %s" % (len(res), time.time() - t0, len(bad), out))
    for dsn in ("EuRoC", "TUM-VI"):
        rr = [r for r in res if r.get("dataset") == dsn]
        if not rr: continue
        def mn(k): return np.nanmean([r[k] for r in rr])
        print("[%s] n=%d" % (dsn, len(rr)))
        print("  ate %.3f wp %.3f b_abs %.3f drop %.3f | still ate %.3f b_abs %.3f" % (mn("sc_ate"), mn("sc_wp"), mn("sc_b_abs"), mn("sc_drop"), np.mean([r["motionless"]["ate"] for r in rr]), np.mean([r["motionless"]["b_abs"] for r in rr])))
        print("  windows: half1 %.3f half2 %.3f F-15..-5 %.3f F-5..-1 %.3f F-1..0 %.3f blind %.3f | end h %.3f v %.3f" % tuple(mn(k) for k in ("w_half1", "w_half2", "w_f15_5", "w_f5_1", "w_f1_0", "w_blind", "h_f1_0", "v_f1_0")))
        print("  blind scale s: " + "  ".join("%.2f:%.3f" % (s, mn("b_abs_s%.2f" % s)) for s in SCALES))
        print("  amp oracle  a: " + "  ".join("%.2f:%.3f/%.3f" % (x, mn("ate_a%.2f" % x), mn("b_abs_a%.2f" % x)) for x in AMPS))
        print("  rpe pre t %.3f r %.2f | all t %.3f r %.2f | z std %.3f (gt %.3f) corr %.2f | radius %.2f (gt %.2f)" % tuple(mn(k) for k in ("rpe_t_pre", "rpe_r_pre", "rpe_t_all", "rpe_r_all", "z_std_est", "z_std_gt", "z_corr", "rad_est", "rad_gt")))
        print("  heading RMS %.2f deg (last 20 s %.2f), tilt RMS %.2f deg" % (mn("yaw_rms"), mn("yaw_last"), mn("tilt_rms")))
        for o in ("A", "B"):
            ro = [r for r in rr if r.get("order") == o]
            print("  order %s: ate %.3f b_abs %.3f F-1..0 %.3f" % (o, np.mean([r["sc_ate"] for r in ro]), np.mean([r["sc_b_abs"] for r in ro]), np.mean([r["w_f1_0"] for r in ro])))
    # per sequence
    seqs = sorted({r["name"] for r in res if "error" not in r}, key=F.SEQS.index)
    print("per sequence: ate | b_abs (still) | F-1..0 | hold b_abs | radius est/gt")
    for s in seqs:
        rr = [r for r in res if r.get("name") == s]
        print("  %-16s %.3f | %.3f (%.3f) | %.3f | %.3f | %.2f/%.2f" % (s, np.mean([r["sc_ate"] for r in rr]), np.mean([r["sc_b_abs"] for r in rr]), np.mean([r["motionless"]["b_abs"] for r in rr]),
              np.mean([r["w_f1_0"] for r in rr]), np.mean([r["b_abs_s0.00"] for r in rr]), np.mean([r["rad_est"] for r in rr]), np.mean([r["rad_gt"] for r in rr])))

if __name__ == "__main__":
    main()
