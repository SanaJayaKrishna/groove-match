"""
Accuracy tests of server/multiview.py on synthetic data (tests/synth.py), with known ground truth.

    python tests/test_multiview.py            all checks (about a minute)
    python tests/test_multiview.py lens room  only some

Checks:
  model   the lens model and its inverse agree with OpenCV's projectPoints
  lens    lens calibration from rendered board views recovers the lens (sub-pixel)
  room    room calibration from a 40 s walk seen by 3 cameras: camera positions, floor, scale
  live    triangulation of a new sequence with the calibration found: joint error, left/right fixes, occlusion
"""
import json
import math
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "server"))
import multiview as mv  # noqa: E402
import synth  # noqa: E402

RESULTS = []
BODY = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]


def check(name, ok, detail):
    RESULTS.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}", flush=True)


def umeyama(A, B):
    """Similarity (s, R, t) with B ~ s R A + t."""
    ma, mb = A.mean(0), B.mean(0)
    A0, B0 = A - ma, B - mb
    U, D, Vt = np.linalg.svd(B0.T @ A0 / len(A))
    S = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / (A0 ** 2).sum(1).mean()
    return s, R, mb - s * R @ ma


def test_model():
    L = synth.lens()
    rng = np.random.default_rng(3)
    xn = rng.uniform(-1.0, 1.0, (500, 2))
    obj = np.hstack([xn, np.ones((500, 1))]).reshape(-1, 1, 3)
    ref, _ = cv2.projectPoints(obj, np.zeros(3), np.zeros(3), L.K, L.dist[:5])
    mine = L.project_normalised(xn)
    e1 = float(np.abs(ref.reshape(-1, 2) - mine).max())
    back, s, ok = L.undistort_pixels(mine)
    e2 = float(np.abs(back - xn)[ok].max() * L.f)
    check("lens model matches OpenCV", e1 < 1e-6 and e2 < 1e-4 and ok.mean() > 0.98,
          f"projection diff {e1:.1e} px, inverse round trip {e2:.1e} px, {ok.mean():.0%} invertible")
    half = L.scaled(320, 240)
    p_full = L.project_normalised(np.array([[0.3, -0.2]]))[0]
    p_half = half.project_normalised(np.array([[0.3, -0.2]]))[0]
    check("lens scaling to another image size", np.allclose((p_full + 0.5) / 2 - 0.5, p_half, atol=1e-9),
          f"full {p_full.round(3)} -> half {p_half.round(3)}")


def test_lens():
    L = synth.lens()
    rng = np.random.default_rng(5)
    det = mv.BoardDetector()
    col = mv.LensCollector(L.width, L.height)
    seen = kept = 0
    t0 = time.time()
    for R, t in synth.board_poses(140, rng, L):
        img = synth.render_board(L, R, t, rng)
        pts, ids, _ = det.detect(img)
        if pts is not None:
            seen += 1
        k, _ = col.offer(pts, ids)
        kept += k
    est, rep = mv.solve_lens(col.views, L.width, L.height)
    # compare where each lens puts the rays over the area the boards covered
    u, v = np.meshgrid(np.linspace(20, L.width - 20, 40), np.linspace(20, L.height - 20, 30))
    uv = np.stack([u, v], -1).reshape(-1, 2)
    xt, _, okt = L.undistort_pixels(uv)
    xe, _, oke = est.undistort_pixels(uv)
    m = okt & oke
    diff = np.linalg.norm(xt[m] - xe[m], axis=1) * L.f
    check("lens calibration from board views",
          rep["rms_px"] < 0.5 and np.percentile(diff, 95) < 1.5 and col.coverage() > 0.6,
          f"{seen} views with the board, {kept} kept, coverage {col.coverage():.0%}, RMS {rep['rms_px']} px, "
          f"ray error median {np.median(diff):.2f} px / 95% {np.percentile(diff, 95):.2f} px, "
          f"f {rep['fx']:.1f} (true 290), FOV {rep['hfov_deg']} deg, {time.time() - t0:.1f} s")
    return est


ROOM = {}


def test_room():
    cams = synth.rig(3)
    samples, truth = synth.walk(cams, seconds=40, seed=0)
    lenses = {c.serial: c.lens for c in cams}
    d01 = float(np.linalg.norm(cams[0].centre - cams[1].centre))
    t0 = time.time()
    res = mv.solve_room(samples, [c.serial for c in cams], lenses, height_m=synth.HEIGHT,
                        cam_distance=("S1", "S2", d01), log=lambda *a: None)
    dt = time.time() - t0
    rep = res["report"]
    est = res["cameras"]
    # align the found world to the true one with the skeletons (they are what the cameras saw)
    Xe = res["skeletons"]
    ce = res["conf"]
    picks = np.linspace(0, len(samples) - 1, len(Xe)).round().astype(int) if len(Xe) != len(truth) else np.arange(len(truth))
    T = truth[picks]
    m = ce > 0.8
    s, R, t = umeyama(Xe[m], T[m])
    pos_err = [float(np.linalg.norm(s * R @ est[c.serial].centre + t - c.centre)) for c in cams]
    rot_err = [mv.rotation_angle_deg((est[c.serial].R @ R.T) @ c.R.T) for c in cams]
    up_err = math.degrees(math.acos(min(1.0, float((R @ [0, 1, 0]) @ [0, 1, 0]))))
    floor_err = abs(float(t[1]))
    check("room calibration: camera positions",
          max(pos_err) < 0.05 and max(rot_err) < 1.0,
          f"position error {[round(e * 100, 1) for e in pos_err]} cm, rotation error "
          f"{[round(e, 2) for e in rot_err]} deg, reprojection RMS {rep['rms_px']} px, {rep['samples']} moments, "
          f"{rep['left_right_fixes']} left/right fixes, {dt:.1f} s")
    check("room calibration: floor, up and scale",
          up_err < 1.5 and floor_err < 0.03 and abs(s - 1) < 0.02,
          f"up axis off by {up_err:.2f} deg, floor off by {floor_err * 100:.1f} cm, scale {s:.4f} "
          f"({rep['scale_from']}), estimated height {rep.get('est_height_cm')} cm (true {synth.HEIGHT * 100:.0f}), "
          f"floor: {rep['floor']}")
    check("room calibration: bone lengths steady", (rep["bone_spread_cm"] or 99) < 4.5,
          f"median bone-length spread {rep['bone_spread_cm']} cm; walked area {rep['walked_area_m2']} m2")
    # height-only scale: the anthropometric ratio (about 2 % error expected)
    res_h = mv.solve_room(samples, [c.serial for c in cams], lenses, height_m=synth.HEIGHT)
    Xh = res_h["skeletons"]
    sh, _, _ = umeyama(Xh[res_h["conf"] > 0.8], T[res_h["conf"] > 0.8])
    check("room calibration: scale from the height alone", abs(sh - 1) < 0.04,
          f"scale {sh:.4f} (1 = exact)")
    ROOM.update(cams=cams, est=est, align=(s, R, t))


def _run_live(cams, est_by_key, align, seconds=20, seed=7):
    s, R, t = align
    rng = np.random.default_rng(11)
    keys = [c.serial for c in cams]
    P = np.stack([est_by_key[k].P for k in keys])
    errs, occl, wrong, injected, times = [], [], [], 0, []
    prev = None
    for i in range(int(seconds * 30)):
        X = synth.pose_at(i / 30, seed=seed)
        xs, ws, ss, vs = [], [], [], []
        hidden_cam = 2 if (i // 90) % 3 == 1 else None          # every few seconds one camera loses the person
        for k, cam in enumerate(cams):
            lm, sw = synth.observe(cam, X, rng)
            injected += sw
            if lm is None or k == hidden_cam:
                lm = np.zeros((33, 5))
            xn, w, sc = mv.landmarks_to_obs(lm, est_by_key[cam.serial].lens, 640, 480)
            xs.append(xn), ws.append(w), ss.append(sc), vs.append(np.clip(lm[:, 3], 0, 1))
        t0 = time.perf_counter()
        fr = mv.solve_frame(P, np.stack(xs), np.stack(ws), np.stack(ss), vis=np.stack(vs), prev=prev)
        times.append(time.perf_counter() - t0)
        prev = (fr.X, fr.conf)
        Xw = (s * fr.X @ R.T) + t
        e = np.linalg.norm(Xw - X, axis=1)
        es = np.linalg.norm(Xw - X[mv.SWAP], axis=1)
        m = fr.conf[BODY] > 0.5
        errs.extend(e[BODY][m].tolist())
        if hidden_cam is not None:
            occl.extend(e[BODY][m].tolist())
        for J in ([11, 13, 15], [23, 25, 27]):
            if e[J].sum() > es[J].sum():
                wrong.append(i)
                break
    return np.array(errs) * 100, np.array(occl) * 100, wrong, injected, np.mean(times) * 1000


def test_live():
    """Triangulation of a new 20 s sequence (2.5 px landmark noise, hidden joints, outliers, mix-ups). At these
    distances (2-4.5 m) with this wide lens one pixel is about 1.1 cm, so the floor is a few cm per joint; the
    check is that the calibration found is as good as the true one, and that mix-ups and lost cameras are handled.
    """
    if not ROOM:
        test_room()
    cams, est = ROOM["cams"], ROOM["est"]
    e_est, o_est, wrong, injected, ms = _run_live(cams, est, ROOM["align"])
    e_true, o_true, wrong_t, _, _ = _run_live(cams, {c.serial: c for c in cams}, (1.0, np.eye(3), np.zeros(3)))
    check("live triangulation with the calibration found (3 cameras)",
          np.median(e_est) < 1.1 * np.median(e_true) and np.percentile(e_est, 95) < 1.2 * np.percentile(e_true, 95)
          and np.median(e_est) < 5.0,
          f"joint error median {np.median(e_est):.2f} cm, 95% {np.percentile(e_est, 95):.2f} cm "
          f"(true calibration: {np.median(e_true):.2f} / {np.percentile(e_true, 95):.2f} cm), {ms:.2f} ms per frame")
    check("live: one camera lost (2 left)", np.median(o_est) < 1.15 * np.median(o_true) and np.median(o_est) < 6,
          f"median {np.median(o_est):.2f} cm, 95% {np.percentile(o_est, 95):.2f} cm "
          f"(true calibration {np.median(o_true):.2f} / {np.percentile(o_true, 95):.2f})")
    n = 600
    check("live: left/right labels right", len(wrong) / n < 0.02,
          f"{n - len(wrong)}/{n} frames labelled right (true calibration: {n - len(wrong_t)}/{n}); "
          f"{injected} single-view mix-ups injected; wrong frames {wrong[:12]}")


TESTS = {"model": test_model, "lens": test_lens, "room": test_room, "live": test_live}

if __name__ == "__main__":
    want = sys.argv[1:] or list(TESTS)
    t0 = time.time()
    for name in want:
        TESTS[name]()
    n_ok = sum(ok for _, ok, _ in RESULTS)
    print(json.dumps({"passed": n_ok, "total": len(RESULTS), "seconds": round(time.time() - t0, 1)}))
    sys.exit(0 if n_ok == len(RESULTS) else 1)
