"""
Multi-camera geometry for the avatar POC: lens model, ChArUco lens calibration, room calibration from the person
(no board needed), and triangulation of the 33 MediaPipe pose landmarks.

Conventions
- Pixels: OpenCV's (the centre of the top-left pixel is (0, 0)). MediaPipe's normalised x, y become
  u = x * width - 0.5, v = y * height - 0.5.
- Camera frame: x right, y down, z forward (OpenCV). A camera pose (R, t) maps world to camera: Xc = R Xw + t.
- World frame (after room calibration): metres; y up; origin on the floor in the middle of the area walked during
  calibration; z points towards the first camera of the rig, so a person facing camera 1 faces +z; x = y × z, the
  left of a person facing +z. This is three.js's convention: the browser uses the numbers as they are.
- "Normalised" image coordinates are undistorted: x = Xc / Zc, y = Yc / Zc.

Only numpy and OpenCV (no scipy): the bundle adjustment is a small Levenberg-Marquardt with a Schur complement.
"""
import itertools
import math
import time

import cv2
import numpy as np

# ---------------------------------------------------------------- MediaPipe skeleton
N_JOINTS = 33
SWAP_PAIRS = {
    "face": [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10)],
    "arms": [(11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22)],
    "legs": [(23, 24), (25, 26), (27, 28), (29, 30), (31, 32)],
}
GROUPS = list(SWAP_PAIRS)
SWAP = np.arange(N_JOINTS)
for _pairs in SWAP_PAIRS.values():
    for _a, _b in _pairs:
        SWAP[_a], SWAP[_b] = _b, _a
GROUP_JOINTS = {g: np.array(sorted(sum(p, ()))) for g, p in SWAP_PAIRS.items()}
CENTRE_JOINTS = np.array([0])
# joints used to find where the cameras are (well localised, rarely invented by the model)
CALIB_JOINTS = np.array([0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32])
BONES = {"shoulders": (11, 12), "hips": (23, 24), "upper arm L": (11, 13), "upper arm R": (12, 14),
         "forearm L": (13, 15), "forearm R": (14, 16), "thigh L": (23, 25), "thigh R": (24, 26),
         "shin L": (25, 27), "shin R": (26, 28)}
FOOT_JOINTS = [29, 30, 31, 32]       # heels and toes: the lowest points of the feet
EYE_HEIGHT_RATIO = 0.936             # eye height / standing height (adult anthropometry, Drillis & Contini)
SHOULDER_HEIGHT_RATIO = 0.818        # shoulder height / standing height (same source)
FOOT_LANDMARK_HEIGHT = 0.02          # heel / toe landmarks sit about this far (m) above the floor
CAUCHY_PX = 8.0                      # robust scale of the 2D landmark error (pixels)


# ---------------------------------------------------------------- rotations
def skew(v):
    v = np.asarray(v, float)
    z = np.zeros(v.shape[:-1])
    return np.stack([np.stack([z, -v[..., 2], v[..., 1]], -1),
                     np.stack([v[..., 2], z, -v[..., 0]], -1),
                     np.stack([-v[..., 1], v[..., 0], z], -1)], -2)


def rodrigues(w):
    w = np.asarray(w, float)
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3) + skew(w)
    K = skew(w / th)
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def rotation_angle_deg(R):
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))


# ---------------------------------------------------------------- lens model
def _dist8(d):
    d = np.zeros(8) if d is None else np.asarray(d, float).ravel()
    out = np.zeros(8)
    out[:min(8, d.size)] = d[:8]
    return out


def distort(xn, d):
    """Undistorted normalised coordinates (..., 2) -> distorted normalised coordinates (OpenCV model, k1..k6, p1, p2)."""
    k1, k2, p1, p2, k3, k4, k5, k6 = _dist8(d)
    x, y = xn[..., 0], xn[..., 1]
    r2 = x * x + y * y
    r4, r6 = r2 * r2, r2 * r2 * r2
    rad = (1 + k1 * r2 + k2 * r4 + k3 * r6) / (1 + k4 * r2 + k5 * r4 + k6 * r6)
    xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.stack([xd, yd], -1)


def undistort(xd, d, iters=30):
    """Distorted -> undistorted normalised coordinates by Newton's method.

    Returns (xn, det, ok): det is the Jacobian determinant of the distortion at the solution (how much the lens
    stretches the image there; used to express errors in pixels), ok marks points that converged.
    """
    xd = np.asarray(xd, float)
    x = xd.copy()
    e = 1e-7
    ok = np.zeros(xd.shape[:-1], bool)
    det = np.ones(xd.shape[:-1])
    for _ in range(iters):
        f = distort(x, d) - xd
        fx = (distort(x + np.array([e, 0.0]), d) - xd - f) / e
        fy = (distort(x + np.array([0.0, e]), d) - xd - f) / e
        a, b, c, dd = fx[..., 0], fy[..., 0], fx[..., 1], fy[..., 1]
        det = a * dd - b * c
        safe = np.where(np.abs(det) < 1e-9, 1e-9, det)
        step = np.stack([(dd * f[..., 0] - b * f[..., 1]) / safe, (-c * f[..., 0] + a * f[..., 1]) / safe], -1)
        step = np.clip(step, -0.5, 0.5)
        x = x - step
        ok = np.abs(f).max(-1) < 1e-9
        if ok.all():
            break
    f = distort(x, d) - xd
    ok = (np.abs(f).max(-1) < 1e-7) & (det > 0.05)
    return x, det, ok


class Lens:
    """Camera intrinsics (K, distortion) at one image size; scaled to other sizes of the same sensor."""

    def __init__(self, K, dist, width, height, **meta):
        self.K = np.asarray(K, float).reshape(3, 3)
        self.dist = _dist8(dist)
        self.width, self.height = int(width), int(height)
        self.meta = meta

    @classmethod
    def from_dict(cls, d):
        meta = {k: v for k, v in d.items() if k not in ("K", "dist", "width", "height")}
        return cls(d["K"], d["dist"], d["width"], d["height"], **meta)

    def to_dict(self):
        n = 8 if np.any(self.dist[5:]) else 5
        return {"width": self.width, "height": self.height, "K": np.round(self.K, 4).tolist(),
                "dist": [round(float(v), 7) for v in self.dist[:n]], **self.meta}

    @property
    def f(self):
        return float((self.K[0, 0] + self.K[1, 1]) / 2)

    def scaled(self, width, height):
        if (width, height) == (self.width, self.height):
            return self
        sx, sy = width / self.width, height / self.height
        K = self.K.copy()
        K[0, 0] *= sx
        K[1, 1] *= sy
        K[0, 2] = (K[0, 2] + 0.5) * sx - 0.5
        K[1, 2] = (K[1, 2] + 0.5) * sy - 0.5
        return Lens(K, self.dist, width, height, **self.meta)

    def to_pixels(self, xd):
        return np.stack([self.K[0, 0] * xd[..., 0] + self.K[0, 1] * xd[..., 1] + self.K[0, 2],
                         self.K[1, 1] * xd[..., 1] + self.K[1, 2]], -1)

    def project_normalised(self, xn):
        return self.to_pixels(distort(xn, self.dist))

    def undistort_pixels(self, uv):
        """Pixels (..., 2) -> (normalised undistorted (..., 2), pixels per normalised unit (...), ok (...))."""
        uv = np.asarray(uv, float)
        y = (uv[..., 1] - self.K[1, 2]) / self.K[1, 1]
        x = (uv[..., 0] - self.K[0, 2] - self.K[0, 1] * y) / self.K[0, 0]
        xn, det, ok = undistort(np.stack([x, y], -1), self.dist)
        return xn, self.f * np.sqrt(np.abs(det)), ok

    def fov_deg(self):
        """Horizontal and vertical field of view through the image centre (degrees; None if the model fails)."""
        cx, cy = self.K[0, 2], self.K[1, 2]
        hx, _, okh = self.undistort_pixels(np.array([[0.0, cy], [self.width - 1.0, cy]]))
        vy, _, okv = self.undistort_pixels(np.array([[cx, 0.0], [cx, self.height - 1.0]]))
        span = lambda a, b: round(math.degrees(math.atan(abs(a))) + math.degrees(math.atan(abs(b))), 1)
        return (span(hx[0, 0], hx[1, 0]) if okh.all() else None, span(vy[0, 1], vy[1, 1]) if okv.all() else None)


class Camera:
    """A calibrated camera of the rig: lens plus pose (world -> camera)."""

    def __init__(self, lens, R, t, serial="", index=0, **meta):
        self.lens = lens
        self.R = np.asarray(R, float).reshape(3, 3)
        self.t = np.asarray(t, float).reshape(3)
        self.serial, self.index, self.meta = str(serial), int(index), meta

    @property
    def P(self):
        return np.hstack([self.R, self.t[:, None]])

    @property
    def centre(self):
        return -self.R.T @ self.t

    def at_size(self, width, height):
        if (width, height) == (self.lens.width, self.lens.height):
            return self
        return Camera(self.lens.scaled(width, height), self.R, self.t, self.serial, self.index, **self.meta)

    def project(self, X):
        """World points (..., 3) -> (pixels (..., 2), in front of the camera (...))."""
        Y = np.asarray(X, float) @ self.R.T + self.t
        z = Y[..., 2]
        front = z > 1e-6
        xn = Y[..., :2] / np.where(front, z, 1.0)[..., None]
        return self.lens.project_normalised(xn), front

    def to_dict(self):
        return {"serial": self.serial, "index": self.index, "lens": self.lens.to_dict(),
                "R": np.round(self.R, 7).tolist(), "t": np.round(self.t, 5).tolist(),
                "centre": np.round(self.centre, 4).tolist(), **self.meta}

    @classmethod
    def from_dict(cls, d):
        meta = {k: v for k, v in d.items() if k not in ("serial", "index", "lens", "R", "t", "centre")}
        return cls(Lens.from_dict(d["lens"]), d["R"], d["t"], d.get("serial", ""), d.get("index", 0), **meta)


# ---------------------------------------------------------------- landmarks -> normalised observations
def landmarks_to_obs(lm, lens, width, height, min_vis=0.0):
    """MediaPipe image landmarks (33, >=4: x, y, z, visibility, ...) -> (xn (33, 2), weight (33), px_scale (33)).

    The weight is the visibility (a landmark at 0.9 counts 4.5x one at 0.2, the model's guess for a hidden
    joint); points far outside the image or where the lens model does not invert get weight 0.
    """
    lm = np.asarray(lm, float)
    L = lens.scaled(width, height)
    uv = np.stack([lm[:, 0] * width - 0.5, lm[:, 1] * height - 0.5], -1)
    xn, s, ok = L.undistort_pixels(uv)
    vis = np.clip(lm[:, 3], 0.0, 1.0)
    inside = (lm[:, 0] > -0.05) & (lm[:, 0] < 1.05) & (lm[:, 1] > -0.05) & (lm[:, 1] < 1.05)
    w = np.where(ok & inside & (vis > 1e-3) & (vis >= min_vis), np.maximum(vis, 0.1), 0.0)   # 0: no person here
    xn = np.where(ok[:, None], xn, 0.0)
    return xn, w, s


# ---------------------------------------------------------------- triangulation
def triangulate(P, x, w, s, iters=3, c_px=CAUCHY_PX):
    """Robust multi-view triangulation of Q points.

    P (N, 3, 4) world -> camera; x (N, Q, 2) normalised; w (N, Q) weights (0 = not seen); s (N, Q) pixels per
    normalised unit. Weighted linear (DLT) start, then Gauss-Newton on the reprojection error in pixels with
    Cauchy weights, so one view that disagrees with the others counts less.
    Returns X (Q, 3), err (N, Q) in pixels, robust weight (N, Q), ok (Q) (at least two views).
    """
    P = np.asarray(P, float)
    N, Q = w.shape
    R, t = P[:, :, :3], P[:, :, 3]
    ok = (w > 1e-6).sum(0) >= 2
    X = np.zeros((Q, 3))
    if ok.any():
        A = np.zeros((Q, 2 * N, 4))
        wq = w.T[:, :, None]
        xq = x.transpose(1, 0, 2)
        A[:, 0::2] = wq * (xq[:, :, 0:1] * P[None, :, 2, :] - P[None, :, 0, :])
        A[:, 1::2] = wq * (xq[:, :, 1:2] * P[None, :, 2, :] - P[None, :, 1, :])
        _, _, Vt = np.linalg.svd(A[ok])
        h = Vt[:, -1]
        h3 = np.where(np.abs(h[:, 3:4]) < 1e-12, 1e-12, h[:, 3:4])
        X[ok] = h[:, :3] / h3
    err = np.zeros((N, Q))
    om = np.zeros((N, Q))
    for it in range(iters + 1):
        Y = np.einsum("nij,qj->nqi", R, X) + t[:, None, :]
        z = Y[..., 2]
        front = z > 1e-6
        iz = 1.0 / np.where(front, z, 1.0)
        r = (Y[..., :2] * iz[..., None] - x) * s[..., None]
        e2 = (r ** 2).sum(-1)
        err = np.sqrt(e2)
        om = w * front / (1.0 + e2 / c_px ** 2)
        if it == iters or not ok.any():
            break
        D = np.zeros((N, Q, 2, 3))
        D[..., 0, 0] = iz
        D[..., 1, 1] = iz
        D[..., 0, 2] = -Y[..., 0] * iz ** 2
        D[..., 1, 2] = -Y[..., 1] * iz ** 2
        D *= s[..., None, None]
        J = np.einsum("nqij,njk->nqik", D, R)
        H = np.einsum("nq,nqij,nqik->qjk", om, J, J)
        H += (1e-4 * np.trace(H, axis1=1, axis2=2) / 3 + 1e-12)[:, None, None] * np.eye(3)
        g = -np.einsum("nq,nqij,nqi->qj", om, J, r)
        X[ok] += np.linalg.solve(H[ok], g[ok][..., None])[..., 0]
    return X, err, om, ok


def robust_cost(err, w, c_px=CAUCHY_PX):
    return w * c_px ** 2 * np.log1p((err / c_px) ** 2)


class FrameResult:
    __slots__ = ("X", "err", "conf", "views", "swapped", "rms")

    def __init__(self, X, err, conf, views, swapped, rms):
        self.X, self.err, self.conf, self.views, self.swapped, self.rms = X, err, conf, views, swapped, rms


KEY_PAIR = {"face": (7, 8), "arms": (11, 12), "legs": (23, 24)}
FACE_JOINTS = [0, 2, 5, 7, 8]


def solve_frame(P, x, w, s, vis=None, prev=None, swap_penalty=4.0, temporal_px=25.0, c_px=CAUCHY_PX):
    """Triangulate one moment seen by N cameras, fixing left/right mix-ups of single views first.

    MediaPipe sometimes labels a view the wrong way round (mostly a back view taken for a front view; sometimes
    only the legs, when they cross).
    1. Which views agree with each other: every pattern of swapped views is triangulated per body group (face,
       arms, legs). The whole body takes the pattern with the lowest total cost (the arms and legs decide; the
       face is too small to tell from geometry); a group keeps its own pattern only if that is clearly better.
    2. Which way round: the pattern or its mirror image fit equally well, so evidence decides: views that see the
       face (the model is reliable on front views), the anatomy (nose ahead of the ears; up x forward = the
       person's left) when two cameras see the face, and the previous frame.
    prev: (X (33, 3), conf (33)) of the previous frame, or None.
    """
    P = np.asarray(P, float)
    N = P.shape[0]
    vis = w if vis is None else vis
    swapped = np.zeros((N, len(GROUPS)), bool)
    x, w, s, vis = x.copy(), w.copy(), s.copy(), vis.copy()
    if N >= 2:
        views = np.arange(N)
        combos = np.array(list(itertools.product([False, True], repeat=N - 1)), bool).reshape(-1, N - 1)
        combos = np.concatenate([np.zeros((len(combos), 1), bool), combos], 1)           # (M, N), view 0 fixed
        M = len(combos)
        costs, pts = {}, {}
        for g in GROUPS:
            J = GROUP_JOINTS[g]
            if (w[:, J] > 1e-6).any(1).sum() < 2:
                continue
            idx = np.where(combos[:, :, None], SWAP[J][None, None, :], J[None, None, :])   # (M, N, |J|)
            xb = x[views[None, :, None], idx].transpose(1, 0, 2, 3).reshape(N, -1, 2)
            wb = w[views[None, :, None], idx].transpose(1, 0, 2).reshape(N, -1)
            sb = s[views[None, :, None], idx].transpose(1, 0, 2).reshape(N, -1)
            Xb, eb, _, _ = triangulate(P, xb, wb, sb, iters=2, c_px=c_px)
            cost = robust_cost(eb, wb, c_px).reshape(N, M, len(J)).sum((0, 2))
            cost += swap_penalty * (combos * w[:, J].sum(1)[None, :]).sum(1)
            Xm = Xb.reshape(M, len(J), 3)
            if prev is not None:
                Xp, cp = prev
                d_same = np.minimum(((Xm - Xp[J][None]) ** 2).sum(-1), 0.25)
                d_flip = np.minimum(((Xm - Xp[SWAP[J]][None]) ** 2).sum(-1), 0.25)
                cw = np.minimum(cp[J], cp[SWAP[J]])[None]
                cost += temporal_px * (cw * np.minimum(d_same, d_flip)).sum(1) / 0.01
            costs[g], pts[g] = cost, Xm
        if costs:
            whole = int(np.argmin(sum(c for g, c in costs.items() if g != "face") if len(costs) > 1 or "face" not in costs
                                  else costs["face"]))
            pick = {}
            for g, c in costs.items():
                k = int(np.argmin(c))
                pick[g] = k if (g != "face" and c[k] < 0.6 * c[whole] - 50.0) else whole
            # evidence for "which way round", per pattern
            face_q = (vis[:, FACE_JOINTS] * (w[:, FACE_JOINTS] > 1e-6)).mean(1)
            left = None
            face_seen = ((vis[:, [0, 7, 8]] > 0.6) & (w[:, [0, 7, 8]] > 1e-6)).sum(0)
            if all(g in pts for g in GROUPS) and (face_seen >= 2).all():
                Xn, _, _, okn = triangulate(P, x[:, :1], w[:, :1], s[:, :1], iters=2, c_px=c_px)
                J = {g: list(GROUP_JOINTS[g]) for g in GROUPS}
                F = pts["face"][pick["face"]]
                A = pts["arms"][pick["arms"]]
                L = pts["legs"][pick["legs"]]
                up = A[[J["arms"].index(11), J["arms"].index(12)]].mean(0) - L[[J["legs"].index(23), J["legs"].index(24)]].mean(0)
                fwd = Xn[0] - F[[J["face"].index(7), J["face"].index(8)]].mean(0)
                nu = np.linalg.norm(up)
                if okn[0] and nu > 1e-9:
                    fh = fwd - (fwd @ up) / nu ** 2 * up
                    nf = np.linalg.norm(fh)
                    if 0.06 * nu < nf < 0.6 * nu:
                        left = np.cross(up / nu, fh / nf)

            def evidence(g, k):
                """> 0: keep view 0's labels for group g under pattern k; < 0: mirror it."""
                best, Jg = combos[k], list(GROUP_JOINTS[g])
                Xg = pts[g][k]
                q = face_q ** 2 * vis[:, GROUP_JOINTS[g]].mean(1) + 1e-6
                e = 1.5 * float((q * np.where(best, -1, 1)).sum() / q.sum())
                if left is not None:
                    a, b = KEY_PAIR[g]
                    d = Xg[Jg.index(a)] - Xg[Jg.index(b)]
                    e += 2.0 * float(d @ left) / (np.linalg.norm(d) + 1e-12)
                if prev is not None and (prev[1][Jg] > 0.5).sum() >= len(Jg) // 2:
                    d_same = np.minimum(((Xg - prev[0][Jg]) ** 2).sum(-1), 0.25).sum()
                    d_flip = np.minimum(((Xg - prev[0][SWAP[Jg]]) ** 2).sum(-1), 0.25).sum()
                    e += float((d_flip - d_same) / (d_flip + d_same + 1e-12))
                return e

            joint_groups = [g for g in pts if pick[g] == whole]
            flip_whole = sum(evidence(g, whole) for g in joint_groups) < 0
            for gi, g in enumerate(GROUPS):
                if g not in pts:
                    continue
                k = pick[g]
                flip = flip_whole if k == whole else evidence(g, k) < 0
                best = ~combos[k] if flip else combos[k]
                swapped[:, gi] = best
                Jg = GROUP_JOINTS[g]
                for v in np.nonzero(best)[0]:
                    x[v, Jg], w[v, Jg], s[v, Jg], vis[v, Jg] = (x[v, SWAP[Jg]], w[v, SWAP[Jg]], s[v, SWAP[Jg]],
                                                                vis[v, SWAP[Jg]])
    X, err, om, ok = triangulate(P, x, w, s, iters=3, c_px=c_px)
    good = vis * (1.0 / (1.0 + (err / c_px) ** 2)) * (w > 1e-6)
    second = np.sort(good, axis=0)[-2] if N >= 2 else np.zeros(N_JOINTS)
    conf = np.clip(second / 0.8, 0.0, 1.0) * ok
    views = ((vis > 0.5) & (err < 3 * c_px) & (w > 1e-6)).sum(0)
    used = (w > 1e-6) & ok[None]
    rms = float(np.sqrt((err[used] ** 2 * w[used]).sum() / max(1e-9, w[used].sum()))) if used.any() else None
    if prev is not None:                      # joints nobody could triangulate: keep the last position
        X = np.where(ok[:, None], X, prev[0])
    return FrameResult(X, err, conf, views, swapped, rms)


# ---------------------------------------------------------------- lens calibration with a ChArUco board
BOARD_SQUARES = (6, 4)            # squares across, down: 5 x 3 = 15 inner corners
BOARD_SQUARE_MM = 45.0
BOARD_MARKER_MM = 34.0
BOARD_DICT = cv2.aruco.DICT_4X4_50


def charuco_board():
    d = cv2.aruco.getPredefinedDictionary(BOARD_DICT)
    return cv2.aruco.CharucoBoard(BOARD_SQUARES, BOARD_SQUARE_MM / 1000, BOARD_MARKER_MM / 1000, d)


def board_png(dpi=300, page="a4"):
    """The pattern on an A4 landscape page at its true size (print at 100 %), or sized for a screen."""
    board = charuco_board()
    if page == "screen":
        img = board.generateImage((1500, 1000), marginSize=60)
    else:
        mm = dpi / 25.4
        W, H = int(round(297 * mm)), int(round(210 * mm))
        bw, bh = int(round(BOARD_SQUARES[0] * BOARD_SQUARE_MM * mm)), int(round(BOARD_SQUARES[1] * BOARD_SQUARE_MM * mm))
        img = np.full((H, W), 255, np.uint8)
        b = board.generateImage((bw, bh), marginSize=0)
        y0, x0 = (H - bh) // 2, (W - bw) // 2
        img[y0:y0 + bh, x0:x0 + bw] = b
        txt = (f"Avatar POC lens pattern - ChArUco {BOARD_SQUARES[0]}x{BOARD_SQUARES[1]}, 4X4_50, squares "
               f"{BOARD_SQUARE_MM:g} mm. Print at 100 % (no scaling) and keep it flat.")
        cv2.putText(img, txt, (x0, H - int(8 * mm)), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * dpi / 300, 0,
                    max(1, int(2 * dpi / 300)), cv2.LINE_AA)
    ok, png = cv2.imencode(".png", img)
    return png.tobytes()


class BoardDetector:
    def __init__(self):
        self.board = charuco_board()
        dp = cv2.aruco.DetectorParameters()
        dp.adaptiveThreshWinSizeMin = 3
        dp.adaptiveThreshWinSizeMax = 33
        dp.minMarkerPerimeterRate = 0.02          # small markers: the board is often far from a wide lens
        cp = cv2.aruco.CharucoParameters()
        self.detector = cv2.aruco.CharucoDetector(self.board, cp, dp)
        self.n_corners = (BOARD_SQUARES[0] - 1) * (BOARD_SQUARES[1] - 1)

    def detect(self, gray):
        cc, ci, mc, mi = self.detector.detectBoard(gray)
        n_markers = 0 if mi is None else len(mi)
        if ci is None or len(ci) < 4:
            return None, None, n_markers
        return cc.reshape(-1, 2).astype(np.float32), ci.reshape(-1).astype(np.int32), n_markers


class LensCollector:
    """Keeps board views that add something: a new part of the image, or a new distance or tilt."""
    GRID = (8, 6)
    MAX_VIEWS = 60
    MIN_CORNERS = 6

    def __init__(self, width, height):
        self.width, self.height = width, height
        self.views = []          # dicts: corners, ids, desc
        self.cover = np.zeros(self.GRID[::-1], int)
        self.board = charuco_board()
        cols = BOARD_SQUARES[0] - 1
        self.grid_xy = np.array([[i % cols, i // cols] for i in range(cols * (BOARD_SQUARES[1] - 1))], np.float32)

    def cells(self, pts):
        gx = np.clip((pts[:, 0] / self.width * self.GRID[0]).astype(int), 0, self.GRID[0] - 1)
        gy = np.clip((pts[:, 1] / self.height * self.GRID[1]).astype(int), 0, self.GRID[1] - 1)
        return set(zip(gy.tolist(), gx.tolist()))

    def describe(self, pts, ids):
        c = pts.mean(0) / [self.width, self.height]
        hull = cv2.convexHull(pts.reshape(-1, 1, 2))
        size = math.sqrt(max(1.0, cv2.contourArea(hull)) / (self.width * self.height))
        tilt = np.zeros(2)
        if len(ids) >= 6:
            H, _ = cv2.findHomography(self.grid_xy[ids], pts, 0)
            if H is not None:
                cols, rows = BOARD_SQUARES[0] - 2, BOARD_SQUARES[1] - 2
                q = cv2.perspectiveTransform(np.array([[[0, 0], [cols, 0], [cols, rows], [0, rows]]], np.float32), H)[0]
                top, bottom = np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3])
                left, right = np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1])
                tilt = np.array([math.log(max(top, 1) / max(bottom, 1)), math.log(max(left, 1) / max(right, 1))])
        return {"c": c, "size": size, "tilt": tilt}

    def offer(self, pts, ids):
        """Returns (kept, reason)."""
        if pts is None or len(ids) < self.MIN_CORNERS:
            return False, "board not found (or too few corners)"
        if len(self.views) >= self.MAX_VIEWS:
            return False, "enough views"
        try:
            if self.board.checkCharucoCornersCollinear(ids.reshape(-1, 1)):
                return False, "corners in one line"
        except cv2.error:
            pass
        desc = self.describe(pts, ids)
        new_cells = self.cells(pts) - {tuple(c) for c in np.argwhere(self.cover > 0).tolist()}
        far = all(np.linalg.norm(desc["c"] - v["desc"]["c"]) > 0.08
                  or abs(math.log(desc["size"] / v["desc"]["size"])) > 0.3
                  or np.abs(desc["tilt"] - v["desc"]["tilt"]).max() > 0.15 for v in self.views)
        if not (new_cells or far):
            return False, "similar to a view already kept: move or tilt the board"
        self.views.append({"corners": pts.copy(), "ids": ids.copy(), "desc": desc})
        for gy, gx in self.cells(pts):
            self.cover[gy, gx] += 1
        return True, "kept"

    def coverage(self):
        return float((self.cover > 0).mean())


def invertible_share(lens, step=8):
    """Share of the image where the lens model can be inverted (a fit can fold over beyond the board views)."""
    u, v = np.meshgrid(np.arange(0, lens.width, step, dtype=float), np.arange(0, lens.height, step, dtype=float))
    _, _, ok = lens.undistort_pixels(np.stack([u, v], -1))
    return float(ok.mean())


def solve_lens(views, width, height, log=lambda *a: None):
    """cv2.calibrateCamera on the kept views (standard and rational distortion models; the better one that inverts
    over the whole image wins), dropping views that fit badly. Returns (Lens, report)."""
    board = charuco_board()
    obj, img = [], []
    for v in views:
        o, p = board.matchImagePoints(v["corners"].reshape(-1, 1, 2), v["ids"].reshape(-1, 1))
        if o is not None and len(o) >= 6:
            obj.append(o.reshape(-1, 3).astype(np.float32))
            img.append(p.reshape(-1, 2).astype(np.float32))
    if len(obj) < 8:
        raise ValueError(f"need at least 8 usable board views, have {len(obj)}")
    size = (int(width), int(height))

    def calibrate(obj, img, flags):
        rms, K, D, rvecs, tvecs = cv2.calibrateCamera(obj, img, size, None, None, flags=flags)
        per_view = []
        for o, p, rv, tv in zip(obj, img, rvecs, tvecs):
            q, _ = cv2.projectPoints(o, rv, tv, K, D)
            per_view.append(float(np.sqrt(((q.reshape(-1, 2) - p) ** 2).sum(1).mean())))
        return float(rms), K, D.ravel(), np.array(per_view)

    dropped = 0
    rms, K, D, per_view = calibrate(obj, img, 0)
    bad = per_view > max(3 * float(np.median(per_view)), 1.0)
    if bad.any() and len(obj) - bad.sum() >= 8:
        obj = [o for o, b in zip(obj, bad) if not b]
        img = [p for p, b in zip(img, bad) if not b]
        dropped = int(bad.sum())
        log(f"lens: dropped {dropped} view(s) that fit badly")
    fits = []
    for name, flags in (("standard", 0), ("rational", cv2.CALIB_RATIONAL_MODEL)):
        try:
            rms, K, D, per_view = calibrate(obj, img, flags)
        except cv2.error as e:
            log(f"lens: {name} model failed: {e}")
            continue
        lens = Lens(K, D, width, height)
        inv = invertible_share(lens)
        fits.append((name, rms, lens, per_view, inv))
        log(f"lens: {name} model RMS {rms:.3f} px, invertible over {inv:.0%} of the image")
    usable = [f for f in fits if f[4] > 0.995] or sorted(fits, key=lambda f: -f[4])[:1]
    best = min(usable, key=lambda f: f[1])
    std = next((f for f in usable if f[0] == "standard"), None)
    if std is not None and best[0] != "standard" and best[1] > 0.9 * std[1]:
        best = std                                  # the simpler model unless the rational one is clearly better
    name, rms, lens, per_view, inv = best
    allp = np.concatenate(img)
    gx = np.clip((allp[:, 0] / width * 8).astype(int), 0, 7)
    gy = np.clip((allp[:, 1] / height * 6).astype(int), 0, 5)
    cover = np.zeros((6, 8), bool)
    cover[gy, gx] = True
    hfov, vfov = lens.fov_deg()
    K = lens.K
    report = {"model": name, "rms_px": round(rms, 3), "views_used": len(obj), "views_dropped": dropped,
              "worst_view_px": round(float(per_view.max()), 3), "coverage": round(float(cover.mean()), 2),
              "invertible": round(inv, 3), "fx": round(float(K[0, 0]), 2), "fy": round(float(K[1, 1]), 2),
              "cx": round(float(K[0, 2]), 2), "cy": round(float(K[1, 2]), 2), "hfov_deg": hfov, "vfov_deg": vfov,
              "dist": [round(float(v), 5) for v in lens.dist[:8 if name == "rational" else 5]]}
    lens.meta.update({"model": name, "rms_px": report["rms_px"], "views": len(obj), "coverage": report["coverage"],
                      "created": time.strftime("%Y-%m-%d %H:%M:%S"), "hfov_deg": hfov})
    return lens, report


# ---------------------------------------------------------------- bundle adjustment (cameras + points)
def bundle_adjust(Rs, ts, X, oc, op, ox, os_, ow, fixed=0, iters=40, c_px=6.0, log=lambda *a: None):
    """Levenberg-Marquardt on all camera poses (but `fixed`) and points, reprojection error in pixels, Cauchy loss.

    Rs (C, 3, 3), ts (C, 3), X (P, 3); one row per observation: camera oc, point op, normalised ox (2),
    pixels-per-unit os_, weight ow. Every point needs two or more observations. Returns (Rs, ts, X, residuals px).
    """
    Rs, ts, X = Rs.copy(), ts.copy(), X.copy()
    C, Pn, O = len(Rs), len(X), len(oc)
    free = [c for c in range(C) if c != fixed]
    F = len(free)
    fpos = np.full(C, -1)
    fpos[free] = np.arange(F)

    def resid(Rs, ts, X):
        Y = np.einsum("oij,oj->oi", Rs[oc], X[op]) + ts[oc]
        z = Y[:, 2]
        front = z > 1e-6
        r = (Y[:, :2] / np.where(front, z, 1.0)[:, None] - ox) * os_[:, None]
        r[~front] = 1e3
        return r, Y, front

    def cost(r):
        return float((ow * c_px ** 2 * np.log1p((r ** 2).sum(1) / c_px ** 2)).sum())

    r, Y, front = resid(Rs, ts, X)
    f = cost(r)
    lam = 1e-3
    for it in range(iters):
        e2 = (r ** 2).sum(1)
        om = ow * front / (1 + e2 / c_px ** 2)
        z = np.where(front, Y[:, 2], 1.0)
        iz = 1 / z
        D = np.zeros((O, 2, 3))
        D[:, 0, 0] = iz
        D[:, 1, 1] = iz
        D[:, 0, 2] = -Y[:, 0] * iz ** 2
        D[:, 1, 2] = -Y[:, 1] * iz ** 2
        D *= os_[:, None, None]
        RX = Y - ts[oc]
        Jc = np.concatenate([D @ -skew(RX), D], 2)        # (O, 2, 6): rotation (left increment), translation
        Jp = D @ Rs[oc]                                    # (O, 2, 3)
        U = np.zeros((C, 6, 6))
        np.add.at(U, oc, np.einsum("o,oai,oaj->oij", om, Jc, Jc))
        gc = np.zeros((C, 6))
        np.add.at(gc, oc, -np.einsum("o,oai,oa->oi", om, Jc, r))
        V = np.zeros((Pn, 3, 3))
        np.add.at(V, op, np.einsum("o,oai,oaj->oij", om, Jp, Jp))
        gp = np.zeros((Pn, 3))
        np.add.at(gp, op, -np.einsum("o,oai,oa->oi", om, Jp, r))
        W = np.zeros((Pn, C, 6, 3))
        W[op, oc] = np.einsum("o,oai,oaj->oij", om, Jc, Jp)
        Wf = W[:, free]
        while True:
            Ud = U[free] + lam * (np.einsum("cii->ci", U[free])[:, :, None] * np.eye(6) + 1e-9 * np.eye(6))
            Vd = V + lam * (np.einsum("pii->pi", V)[:, :, None] * np.eye(3)) + 1e-12 * np.eye(3)
            Vi = np.linalg.inv(Vd)
            WVi = np.einsum("pcij,pjk->pcik", Wf, Vi)
            S = -np.einsum("pcik,pdlk->cdil", WVi, Wf)
            S[np.arange(F), np.arange(F)] += Ud
            rhs = gc[free] - np.einsum("pcik,pk->ci", WVi, gp)
            try:
                dc = np.linalg.solve(S.transpose(0, 2, 1, 3).reshape(6 * F, 6 * F), rhs.ravel()).reshape(F, 6)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            dp = np.einsum("pij,pj->pi", Vi, gp - np.einsum("pcij,ci->pj", Wf, dc))
            Rn, tn = Rs.copy(), ts.copy()
            for c in free:
                k = fpos[c]
                Rn[c] = rodrigues(dc[k, :3]) @ Rs[c]
                tn[c] = ts[c] + dc[k, 3:]
            Xn = X + dp
            rn, Yn, frontn = resid(Rn, tn, Xn)
            fn = cost(rn)
            if fn < f:
                rel = (f - fn) / max(f, 1e-12)
                Rs, ts, X, r, Y, front, f = Rn, tn, Xn, rn, Yn, frontn, fn
                lam = max(lam / 3, 1e-9)
                break
            lam *= 5
            if lam > 1e8:
                rel = 0
                break
        if it % 5 == 0 or rel < 1e-7:
            e = np.sqrt((r ** 2).sum(1))
            log(f"  BA iteration {it + 1}: median error {np.median(e):.2f} px, robust cost {f:.0f}")
        if rel < 1e-7 or lam > 1e8:
            break
    return Rs, ts, X, np.sqrt((r ** 2).sum(1))


# ---------------------------------------------------------------- room calibration from the person
class RoomSample:
    """One moment of the calibration walk: per camera key, MediaPipe image landmarks (33 x >=4) and image size."""

    def __init__(self, t, views):
        self.t, self.views = t, views      # views: {cam_key: (lm array, width, height)}


def _prepare(samples, keys, lenses, min_vis):
    """Normalised observations: x (S, C, 33, 2), w (S, C, 33), s (S, C, 33), vis (S, C, 33)."""
    S, C = len(samples), len(keys)
    x = np.zeros((S, C, N_JOINTS, 2))
    w = np.zeros((S, C, N_JOINTS))
    s = np.ones((S, C, N_JOINTS))
    vis = np.zeros((S, C, N_JOINTS))
    for i, smp in enumerate(samples):
        for c, k in enumerate(keys):
            v = smp.views.get(k)
            if v is None:
                continue
            lm, W, H = v
            xn, ww, ss = landmarks_to_obs(lm, lenses[k], W, H, min_vis=min_vis)
            x[i, c], w[i, c], s[i, c] = xn, ww, ss
            vis[i, c] = np.where(ww > 0, np.clip(np.asarray(lm)[:, 3], 0, 1), 0)
    return x, w, s, vis


def _pair_pose(xa, xb, thr):
    E, mask = cv2.findEssentialMat(xa, xb, np.eye(3), method=cv2.RANSAC, prob=0.9995, threshold=thr)
    if E is None or E.shape != (3, 3):
        return None
    n, R, t, mask2 = cv2.recoverPose(E, xa, xb, np.eye(3), mask=mask.copy())
    inl = mask2.ravel() > 0
    if n < 8:
        return None
    # median parallax angle of the inliers (a wide baseline gives a well-posed start)
    Pa = np.hstack([np.eye(3), np.zeros((3, 1))])
    Pb = np.hstack([R, t])
    Xh = cv2.triangulatePoints(Pa, Pb, xa[inl].T, xb[inl].T)
    X = (Xh[:3] / Xh[3]).T
    ca, cb = np.zeros(3), (-R.T @ t).ravel()
    da, db = X - ca, X - cb
    cosang = (da * db).sum(1) / (np.linalg.norm(da, axis=1) * np.linalg.norm(db, axis=1) + 1e-12)
    ang = float(np.degrees(np.median(np.arccos(np.clip(cosang, -1, 1)))))
    return {"R": R, "t": t.ravel(), "inliers": int(inl.sum()), "n": len(xa), "parallax_deg": ang}


def solve_room(samples, keys, lenses, height_m=None, cam_distance=None, ref_key=None, max_samples=900,
               log=lambda *a: None, progress=lambda f, m: None):
    """Find where each camera is from the person walking around (2D landmarks of several cameras at once).

    keys: camera keys (serials) in rig order; lenses: {key: Lens}; height_m: the person's height;
    cam_distance: (key_a, key_b, metres) measured between two cameras; ref_key: camera the world z axis points to.
    Returns a dict with "cameras" ({key: Camera}) and a quality report.
    """
    t0 = time.time()
    keys = list(keys)
    C = len(keys)
    if C < 2:
        raise ValueError("need at least two cameras")
    if len(samples) > max_samples:
        pick = np.linspace(0, len(samples) - 1, max_samples).round().astype(int)
        samples = [samples[i] for i in pick]
    S = len(samples)
    progress(0.05, f"preparing {S} moments from {C} cameras")
    x, w, s, vis = _prepare(samples, keys, lenses, min_vis=0.0)
    fmean = {k: lenses[k].f for k in keys}
    calib = np.zeros(N_JOINTS, bool)
    calib[CALIB_JOINTS] = True
    good = (vis > 0.75) & calib[None, None, :]               # confident landmarks for the geometry

    # ---- best pair: most inlier correspondences with a useful baseline
    progress(0.1, "relative pose of each camera pair")
    pairs = {}
    for a, b in itertools.combinations(range(C), 2):
        m = good[:, a] & good[:, b]
        if m.sum() < 40:
            continue
        thr = 3.0 / min(fmean[keys[a]], fmean[keys[b]])
        res = _pair_pose(x[:, a][m].astype(np.float64), x[:, b][m].astype(np.float64), thr)
        if res is not None:
            pairs[(a, b)] = res
            log(f"pair {keys[a]}-{keys[b]}: {res['inliers']}/{res['n']} consistent, parallax {res['parallax_deg']:.1f} deg")
    if not pairs:
        raise ValueError("no two cameras saw the person well at the same time; check that the cameras overlap and "
                         "that the person was visible in at least two cameras for most of the recording")
    score = {p: r["inliers"] * min(1.0, r["parallax_deg"] / 10.0) for p, r in pairs.items()}
    a, b = max(score, key=score.get)
    Rs = np.repeat(np.eye(3)[None], C, 0)
    ts = np.zeros((C, 3))
    reg = {a}
    Rs[b], ts[b] = pairs[(a, b)]["R"], pairs[(a, b)]["t"]
    reg.add(b)

    def tri_all(regset, min_views=2):
        cams = sorted(regset)
        Pm = np.stack([np.hstack([Rs[c], ts[c][:, None]]) for c in cams])
        xx = x[:, cams].transpose(1, 0, 2, 3).reshape(len(cams), -1, 2)
        ww = (w[:, cams] * good[:, cams]).transpose(1, 0, 2).reshape(len(cams), -1)
        ss = s[:, cams].transpose(1, 0, 2).reshape(len(cams), -1)
        Xf, ef, _, okf = triangulate(Pm, xx, ww, ss, iters=3, c_px=8.0)
        nv = (ww > 0).sum(0)
        okf &= nv >= min_views
        return Xf.reshape(S, N_JOINTS, 3), okf.reshape(S, N_JOINTS)

    # ---- add the other cameras one by one (PnP on the points seen so far)
    progress(0.2, "placing the other cameras")
    while len(reg) < C:
        Xs, okX = tri_all(reg)
        best = None
        for c in range(C):
            if c in reg:
                continue
            m = okX & good[:, c]
            if m.sum() < 30:
                continue
            if best is None or m.sum() > best[1]:
                best = (c, int(m.sum()))
        if best is None:
            missing = [keys[c] for c in range(C) if c not in reg]
            raise ValueError(f"camera(s) {', '.join(missing)} did not see the person together with the others")
        c = best[0]
        m = okX & good[:, c]
        obj = Xs[m].astype(np.float64)
        img = x[:, c][m].astype(np.float64)
        thr = 4.0 / fmean[keys[c]]
        okp, rvec, tvec, inl = cv2.solvePnPRansac(obj, img, np.eye(3), None, iterationsCount=500,
                                                  reprojectionError=thr, confidence=0.999,
                                                  flags=cv2.SOLVEPNP_EPNP)
        if not okp or inl is None or len(inl) < 20:
            raise ValueError(f"could not place camera {keys[c]} (too few consistent points)")
        inl = inl.ravel()
        rvec, tvec = cv2.solvePnPRefineLM(obj[inl], img[inl], np.eye(3), None, rvec, tvec)
        Rs[c] = cv2.Rodrigues(rvec)[0]
        ts[c] = tvec.ravel()
        reg.add(c)
        log(f"camera {keys[c]} placed from {len(inl)}/{len(obj)} points")

    def run_ba(label, iters):
        Xs, okX = tri_all(set(range(C)))
        pid = -np.ones((S, N_JOINTS), int)
        pid[okX] = np.arange(okX.sum())
        Xp = Xs[okX]
        sel = good & okX[:, None, :] & (w > 0)
        si, ci, ji = np.nonzero(sel)
        oc, op = ci, pid[si, ji]
        ox, os_, ow = x[si, ci, ji], s[si, ci, ji], np.clip(vis[si, ci, ji], 0.3, 1.0) ** 2
        log(f"{label}: {len(Xp)} points, {len(oc)} observations")
        Rn, tn, Xn, res = bundle_adjust(Rs, ts, Xp, oc, op, ox, os_, ow, fixed=a, iters=iters, log=log)
        return Rn, tn, res, oc

    progress(0.35, "bundle adjustment")
    Rs, ts, res, oc = run_ba("bundle adjustment 1", 40)

    # ---- fix left/right mix-ups with the first geometry, then adjust again
    progress(0.6, "fixing left/right mix-ups and adjusting again")
    Pm = np.stack([np.hstack([Rs[c], ts[c][:, None]]) for c in range(C)])
    n_swaps = 0
    for i in range(S):
        fr = solve_frame(Pm, x[i], w[i], s[i], vis=vis[i])
        for c in range(C):
            for gi, g in enumerate(GROUPS):
                if fr.swapped[c, gi]:
                    J = GROUP_JOINTS[g]
                    x[i, c, J], w[i, c, J], s[i, c, J], vis[i, c, J] = (x[i, c, SWAP[J]], w[i, c, SWAP[J]],
                                                                        s[i, c, SWAP[J]], vis[i, c, SWAP[J]])
                    good[i, c, J] = good[i, c, SWAP[J]]
                    n_swaps += 1
    log(f"left/right fixes: {n_swaps} (view, body part) pairs relabelled")
    Rs, ts, res, oc = run_ba("bundle adjustment 2", 30)

    # ---- every moment as a skeleton (unscaled), for the floor, the scale and the report
    progress(0.8, "floor, scale and axes")
    Pm = np.stack([np.hstack([Rs[c], ts[c][:, None]]) for c in range(C)])
    Xall = np.zeros((S, N_JOINTS, 3))
    conf = np.zeros((S, N_JOINTS))
    prev = None
    for i in range(S):
        fr = solve_frame(Pm, x[i], w[i], s[i], vis=vis[i], prev=prev)
        Xall[i], conf[i] = fr.X, fr.conf
        prev = (fr.X, fr.conf)
    centres = {keys[c]: -Rs[c].T @ ts[c] for c in range(C)}
    ref = ref_key if ref_key in centres else keys[0]
    frame, notes = world_frame(Xall, conf, centres, ref, height_m=height_m, cam_distance=cam_distance)
    Rw, o, scale = frame["Rw"], frame["origin"], frame["scale"]

    cams = {}
    per_cam = {}
    for c, k in enumerate(keys):
        R2 = Rs[c] @ Rw.T
        t2 = scale * (Rs[c] @ o + ts[c])
        e = res[oc == c]
        per_cam[k] = {"observations": int(len(e)), "median_px": round(float(np.median(e)), 2) if len(e) else None,
                      "rms_px": round(float(np.sqrt(np.mean(np.minimum(e, 30) ** 2))), 2) if len(e) else None,
                      "inlier_share": round(float((e < 10).mean()), 3) if len(e) else None}
        cams[k] = Camera(lenses[k], R2, t2, serial=k, index=c, **per_cam[k])
    Xw = scale * (Xall - o) @ Rw.T
    report = room_report(Xw, conf, cams, per_cam)
    report.update(notes)
    report.update({"samples": S, "pairs": {f"{keys[p[0]]}-{keys[p[1]]}": {k: (round(v, 2) if isinstance(v, float) else v)
                                                                          for k, v in r.items() if k in ("inliers", "n", "parallax_deg")}
                                           for p, r in pairs.items()},
                   "left_right_fixes": n_swaps, "solve_s": round(time.time() - t0, 1), "reference_camera": ref})
    progress(1.0, "done")
    return {"cameras": cams, "report": report, "skeletons": Xw, "conf": conf}


def _plane_ransac(F, up0, thr, iters=400, rng=None):
    rng = np.random.default_rng(1) if rng is None else rng
    best, best_n = None, 0
    for _ in range(iters):
        i = rng.choice(len(F), 3, replace=False)
        n = np.cross(F[i[1]] - F[i[0]], F[i[2]] - F[i[0]])
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        if n @ up0 < 0:
            n = -n
        if n @ up0 < math.cos(math.radians(30)):
            continue
        inl = np.abs((F - F[i[0]]) @ n) < thr
        if inl.sum() > best_n:
            best, best_n = inl, int(inl.sum())
    if best is None:
        return None, None, 0
    P = F[best]
    c = P.mean(0)
    _, _, Vt = np.linalg.svd(P - c)
    n = Vt[-1]
    if n @ up0 < 0:
        n = -n
    return n, c, best_n


def world_frame(X, conf, centres, ref_key, height_m=None, cam_distance=None):
    """Up, floor, origin, scale and axes from the skeletons of the calibration walk (in the unscaled BA frame)."""
    notes = {}
    ok4 = (conf[:, [11, 12, 23, 24]] > 0.5).all(1)
    if ok4.sum() < 10:
        raise ValueError("too few moments where shoulders and hips were seen by two cameras")
    sh = X[ok4][:, [11, 12]].mean(1)
    hp = X[ok4][:, [23, 24]].mean(1)
    torso = sh - hp
    torso_len = float(np.median(np.linalg.norm(torso, axis=1)))
    u0 = (torso / np.linalg.norm(torso, axis=1, keepdims=True)).mean(0)
    u0 /= np.linalg.norm(u0)
    # lowest foot point of each moment
    fj = np.array(FOOT_JOINTS)
    okf = conf[:, fj] > 0.5
    hts = X[:, fj] @ u0
    hts = np.where(okf, hts, np.inf)
    low = np.argmin(hts, 1)
    has = np.isfinite(hts.min(1))
    F = X[np.arange(len(X)), fj[low]][has]
    up, floor_pt = u0, None
    if len(F) >= 20:
        n, c, n_in = _plane_ransac(F, u0, thr=0.05 * torso_len)
        spread = np.ptp(F - F.mean(0), axis=0)
        if n is not None and n_in >= 0.3 * len(F):
            P2 = F - F.mean(0)
            P2 -= np.outer(P2 @ n, n)
            ext = np.sort(np.linalg.svd(P2, compute_uv=False))
            if ext[-2] / math.sqrt(len(F)) > 0.25 * torso_len:      # feet spread over an area: a real plane
                up, floor_pt = n, c
                notes["floor"] = "plane fitted to the feet"
                notes["floor_tilt_vs_torso_deg"] = round(math.degrees(math.acos(min(1.0, float(n @ u0)))), 1)
    if floor_pt is None:
        h = F @ u0 if len(F) else np.array([float((hp @ u0).min())])
        floor_pt = u0 * float(np.percentile(h, 10))
        notes["floor"] = "from the torso direction (walk around more for a fitted floor)"
    # origin: under the middle of the walked area
    mid = np.median(hp, 0)
    origin = mid - ((mid - floor_pt) @ up) * up
    # axes: z towards the reference camera, along the floor
    v = centres[ref_key] - origin
    v -= (v @ up) * up
    if np.linalg.norm(v) < 1e-9:
        v = np.cross(up, [1.0, 0, 0])
    z = v / np.linalg.norm(v)
    xax = np.cross(up, z)
    Rw = np.stack([xax, up, z])
    # scale
    # height: eyes above the floor while standing (else the shoulders), in calibration units
    foot_h = (np.where(okf, X[:, fj] @ up, np.inf).min(1)) - floor_pt @ up
    standing = np.isfinite(foot_h) & (foot_h < 0.08 * torso_len)
    eye_h = None
    for joints, ratio, name in (([2, 5], EYE_HEIGHT_RATIO, "eyes"), ([11, 12], SHOULDER_HEIGHT_RATIO, "shoulders")):
        use = standing & (conf[:, joints] > 0.5).all(1)
        if use.sum() >= 15:
            eye_h = float(np.median((X[use][:, joints].mean(1) - origin) @ up)) * EYE_HEIGHT_RATIO / ratio
            notes["height_from"] = f"{name} above the floor ({int(use.sum())} standing moments)"
            break
    scale_h = (EYE_HEIGHT_RATIO * height_m - FOOT_LANDMARK_HEIGHT) / eye_h if (height_m and eye_h) else None
    scale_d = None
    if cam_distance:
        ka, kb, d = cam_distance
        if ka in centres and kb in centres:
            scale_d = d / float(np.linalg.norm(centres[ka] - centres[kb]))
    if scale_d:
        scale, notes["scale_from"] = scale_d, f"distance between cameras {cam_distance[0]} and {cam_distance[1]}"
    elif scale_h:
        scale, notes["scale_from"] = scale_h, "the person's height"
    else:
        scale = (0.5 / torso_len)
        notes["scale_from"] = "a typical torso length (give your height or a camera distance for real metres)"
    if eye_h:
        notes["est_height_cm"] = round(((scale * eye_h) + FOOT_LANDMARK_HEIGHT) / EYE_HEIGHT_RATIO * 100, 1)
    if scale_d and scale_h:
        notes["height_check_pct"] = round((scale_d / scale_h - 1) * 100, 1)
    # move the origin down onto the floor itself (the foot landmarks sit a little above it)
    origin = origin - (FOOT_LANDMARK_HEIGHT / scale) * up
    return {"Rw": Rw, "origin": origin, "scale": scale}, notes


def room_report(Xw, conf, cams, per_cam):
    """Quality numbers in world units: bone-length steadiness, walked area, camera layout."""
    bones = {}
    for name, (i, j) in BONES.items():
        okb = (conf[:, i] > 0.8) & (conf[:, j] > 0.8)
        if okb.sum() < 10:
            continue
        L = np.linalg.norm(Xw[okb, i] - Xw[okb, j], axis=1)
        bones[name] = {"median_cm": round(float(np.median(L)) * 100, 1),
                       "spread_cm": round(float(np.percentile(L, 84) - np.percentile(L, 16)) / 2 * 100, 1)}
    hips = Xw[(conf[:, [23, 24]] > 0.5).all(1)][:, [23, 24]].mean(1)
    area = 0.0
    if len(hips) >= 3:
        hull = cv2.convexHull(hips[:, [0, 2]].astype(np.float32).reshape(-1, 1, 2))
        area = float(cv2.contourArea(hull))
    layout = {}
    for k, cam in cams.items():
        c = cam.centre
        fwd = cam.R[2]
        layout[k] = {"position_m": [round(float(v), 2) for v in c], "height_m": round(float(c[1]), 2),
                     "distance_to_centre_m": round(float(np.linalg.norm(c[[0, 2]])), 2),
                     "looks_down_deg": round(math.degrees(math.asin(max(-1, min(1, -fwd[1])))), 1)}
    spreads = [b["spread_cm"] for b in bones.values()]
    allpx = [p["rms_px"] for p in per_cam.values() if p["rms_px"] is not None]
    return {"bones": bones, "bone_spread_cm": round(float(np.median(spreads)), 1) if spreads else None,
            "walked_area_m2": round(area, 2), "cameras": layout,
            "rms_px": round(float(np.sqrt(np.mean(np.square(allpx)))), 2) if allpx else None, "per_camera": per_cam}
