"""
Synthetic data for testing the multi-camera code without cameras: a moving 33-landmark person, virtual cameras
with a wide-angle lens like the Basler daA1280-54uc's, MediaPipe-like 2D landmarks (noise, hidden joints,
left/right mix-ups, outliers) and rendered views of the ChArUco board.

World frame as in server/multiview.py: metres, y up, floor at y = 0.
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "server"))
import multiview as mv  # noqa: E402

# Standing pose of a 1.75 m person facing +z (their left is +x), metres.
BASE = np.zeros((33, 3))
_half = {0: (0, 1.622, 0.100), 1: (0.015, 1.655, 0.090), 2: (0.033, 1.656, 0.085), 3: (0.050, 1.655, 0.078),
         7: (0.078, 1.635, 0.0), 9: (0.025, 1.585, 0.090), 11: (0.19, 1.44, 0.0), 13: (0.21, 1.15, -0.01),
         15: (0.22, 0.89, 0.02), 17: (0.235, 0.81, 0.02), 19: (0.225, 0.80, 0.045), 21: (0.21, 0.84, 0.055),
         23: (0.10, 0.96, 0.0), 25: (0.10, 0.53, 0.02), 27: (0.10, 0.09, -0.01), 29: (0.10, 0.04, -0.06),
         31: (0.10, 0.02, 0.13)}
for i, p in _half.items():
    BASE[i] = p
    if i:
        BASE[mv.SWAP[i]] = (-p[0], p[1], p[2])
HEIGHT = 1.75
LEFT_ARM, RIGHT_ARM = [13, 15, 17, 19, 21], [14, 16, 18, 20, 22]
LEFT_FORE, RIGHT_FORE = [15, 17, 19, 21], [16, 18, 20, 22]
LEFT_LEG, RIGHT_LEG = [25, 27, 29, 31], [26, 28, 30, 32]


def Rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def Ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def pose_at(t, seed=0, area=1.2, spin=0.55):
    """33 world points at time t: walking around, turning, arm swings, squats and small jumps."""
    ph = seed * 1.7
    B = BASE.copy()
    for side, arm, fore, sh, sgn in (("L", LEFT_ARM, LEFT_FORE, 11, 1), ("R", RIGHT_ARM, RIGHT_FORE, 12, -1)):
        k = 1.0 if side == "L" else 1.17
        abd = 0.8 + 0.75 * math.sin(1.3 * k * t + ph + (0 if side == "L" else 1.0))
        flex = 0.6 * math.sin(0.9 * k * t + 2 * ph + (0.5 if side == "R" else 0))
        elbow = 0.7 + 0.6 * math.sin(1.7 * k * t + ph)
        el = arm[0]
        B[fore] = B[el] + (B[fore] - B[el]) @ Rx(-elbow).T
        R = Rx(-flex) @ Rz(sgn * abd)
        B[arm] = B[sh] + (B[arm] - B[sh]) @ R.T
    knee = 0.9 * max(0.0, math.sin(0.37 * t + ph)) ** 6
    thigh = BASE[25, 1] - BASE[23, 1]
    drop = -thigh * (1 - math.cos(knee))         # thigh is negative (knee below hip)
    upper = [j for j in range(33) if j not in LEFT_LEG + RIGHT_LEG]
    B[upper, 1] -= drop
    for hip, leg in ((23, LEFT_LEG), (24, RIGHT_LEG)):
        kn = B[hip] + (BASE[leg[0]] - BASE[hip]) @ Rx(-knee).T
        B[leg] = BASE[leg] - BASE[leg[0]] + kn
    jump = 0.18 * max(0.0, math.sin(2.2 * t + ph)) ** 12 * (1 if math.sin(0.15 * t + ph) > 0.6 else 0)
    yaw = spin * t + 0.8 * math.sin(0.5 * t + ph)
    root = np.array([area * (0.8 * math.sin(0.31 * t + 0.5 + ph) + 0.25 * math.sin(0.83 * t + ph)), jump,
                     area * (0.75 * math.sin(0.23 * t + 1.3 + ph) + 0.25 * math.sin(0.71 * t + 2 + ph))])
    return B @ Ry(yaw).T + root


def lens(width=640, height=480):
    K = [[290.0, 0, 322.0], [0, 291.0, 238.0], [0, 0, 1]]
    return mv.Lens(K, [-0.25, 0.06, 0.0008, -0.0006, 0.0], width, height)   # about 108 deg across, no inverse problems


def look_at(centre, target, up=(0, 1, 0)):
    centre, target = np.asarray(centre, float), np.asarray(target, float)
    z = target - centre
    z /= np.linalg.norm(z)
    x = np.cross(z, up)            # camera x right (y down): right = forward x up
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return R, -R @ centre


def rig(n=3, radius=3.2, heights=(2.1, 1.0, 1.6, 1.3), azimuths=(0, 115, 235, 300)):
    cams = []
    for i in range(n):
        a = math.radians(azimuths[i])
        c = np.array([radius * math.sin(a), heights[i], radius * math.cos(a)])
        R, t = look_at(c, (0, 1.0, 0))
        cams.append(mv.Camera(lens(), R, t, serial=f"S{i + 1}", index=i))
    return cams


def observe(cam, X, rng, noise_px=2.5, swap_p=0.02, back_swap_p=0.25, outlier_p=0.02, hidden_noise_px=8.0):
    """MediaPipe-like landmarks (33 x 5: x, y, z, visibility, presence) of world points X seen by cam."""
    uv, front = cam.project(X)
    W, H = cam.lens.width, cam.lens.height
    vis = np.full(33, 0.95)
    fwd = np.cross(X[12] - X[11], [0, 1, 0])       # facing direction (left shoulder minus right, crossed with up)
    fwd = -fwd / (np.linalg.norm(fwd) + 1e-9)
    left = X[11] - X[12]
    left /= np.linalg.norm(left) + 1e-9
    to_cam = cam.centre - X[[11, 12, 23, 24]].mean(0)
    to_cam /= np.linalg.norm(to_cam)
    side = left @ to_cam                          # > 0: the camera sees the person's left side
    for j in range(1, 33):
        jl = j in (1, 2, 3, 7, 9) or (j >= 11 and j % 2 == 1)
        if (jl and side < -0.55) or (not jl and side > 0.55):
            vis[j] = 0.3
    if fwd @ to_cam < -0.3:
        vis[[0, 1, 2, 3, 4, 5, 6, 9, 10]] = 0.4    # face away from the camera
    noise = rng.normal(0, noise_px, (33, 2))
    noise[vis < 0.5] = rng.normal(0, hidden_noise_px, (int((vis < 0.5).sum()), 2))
    uv = uv + noise
    out = rng.random(33) < outlier_p
    uv[out] += rng.normal(0, 40, (int(out.sum()), 2))
    inside = front & (uv[:, 0] > -0.5) & (uv[:, 0] < W - 0.5) & (uv[:, 1] > -0.5) & (uv[:, 1] < H - 0.5)
    vis = np.where(inside, vis, 0.05)
    lm = np.zeros((33, 5))
    lm[:, 0] = (uv[:, 0] + 0.5) / W
    lm[:, 1] = (uv[:, 1] + 0.5) / H
    lm[:, 3] = vis
    lm[:, 4] = 0.99
    swapped = rng.random() < (back_swap_p if fwd @ to_cam < -0.5 else swap_p)
    if swapped:
        lm = lm[mv.SWAP]
    if not front[[11, 12, 23, 24]].all() or not inside[[11, 12, 23, 24]].any():
        return None, swapped
    return lm, swapped


def walk(cams, seconds=40.0, fps=30.0, seed=0, **kw):
    """Calibration-walk samples (multiview.RoomSample) plus the true skeletons."""
    rng = np.random.default_rng(seed)
    samples, truth = [], []
    for i in range(int(seconds * fps)):
        t = i / fps
        X = pose_at(t, seed=seed)
        views = {}
        for cam in cams:
            lm, _ = observe(cam, X, rng, **kw)
            if lm is not None:
                views[cam.serial] = (lm, cam.lens.width, cam.lens.height)
        if len(views) >= 2:
            samples.append(mv.RoomSample(t, views))
            truth.append(X)
    return samples, np.array(truth)


# ---------------------------------------------------------------- rendered ChArUco views
_RAYS = {}


def _rays(L):
    key = (L.width, L.height, tuple(L.K.ravel()), tuple(L.dist))
    if key not in _RAYS:
        u, v = np.meshgrid(np.arange(L.width, dtype=float), np.arange(L.height, dtype=float))
        xn, _, ok = L.undistort_pixels(np.stack([u, v], -1))
        _RAYS[key] = (np.dstack([xn, np.ones(xn.shape[:2])]), ok)
    return _RAYS[key]


def render_board(L, R, t, rng, blur=0.7, noise=3.0):
    """Grey image of the board (pose R, t: board -> camera; board x right, y down, z into the board)."""
    import cv2
    board = mv.charuco_board()
    px = 100
    sx, sy = mv.BOARD_SQUARES
    tex = board.generateImage((sx * px, sy * px), marginSize=0)
    tex = cv2.copyMakeBorder(tex, px // 2, px // 2, px // 2, px // 2, cv2.BORDER_CONSTANT, value=255)
    d, ok = _rays(L)
    n = R[:, 2]
    lam = (n @ t) / np.where(np.abs(d @ n) < 1e-9, 1e-9, d @ n)
    P = d * lam[..., None] - t
    q = P @ R                                       # board coordinates (metres)
    sq = mv.BOARD_SQUARE_MM / 1000
    mx = (q[..., 0] / sq * px + px / 2).astype(np.float32)
    my = (q[..., 1] / sq * px + px / 2).astype(np.float32)
    bad = ~ok | (lam <= 0)
    mx[bad], my[bad] = -10, -10
    img = cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=170)
    img = cv2.GaussianBlur(img, (0, 0), blur)
    img = np.clip(img + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
    return img


def board_poses(n, rng, L):
    """Board poses spread over the whole image (corners included), 0.25-0.55 m away, tilted up to 45 degrees."""
    sx, sy = mv.BOARD_SQUARES
    w, h = sx * mv.BOARD_SQUARE_MM / 1000, sy * mv.BOARD_SQUARE_MM / 1000
    out = []
    for i in range(n):
        z = rng.uniform(0.25, 0.55)
        u, v = rng.uniform(0.12, 0.88) * L.width, rng.uniform(0.12, 0.88) * L.height
        xn, _, _ = L.undistort_pixels(np.array([u, v]))
        centre = np.array([xn[0] * z, xn[1] * z, z])
        R = Rx(rng.uniform(-0.75, 0.75)) @ Ry(rng.uniform(-0.75, 0.75)) @ Rz(rng.uniform(-0.4, 0.4))
        t = centre - R @ np.array([w / 2, h / 2, 0])
        out.append((R, t))
    return out
