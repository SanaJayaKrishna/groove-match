"""
Hand-made game moves: dance hook steps written as key poses on a standard skeleton.

    python tools/author_moves.py --out authored_moves.json [--sheet DIR] [--only id,id]

The steps themselves are in tools/hook_steps.py. A key pose sets a few named values (everything else comes from the
move's base pose, then from DEFAULTS):

  body   hx, hz   pelvis shift (m; +x = the dancer's left, +z = forward)      dy    pelvis up/down (m; - = bend/squat)
         jump     whole body off the floor (m)       yaw   turn (deg, + = to the dancer's left)
         tilt     pelvis tilt (deg, + = left hip up)  gx, gz   where the feet stand (m; travelling steps)
  spine  lean (deg, + = forward), side (deg, + = bend to the left), twist (deg, chest turn against the pelvis)
  head   nod (deg, + = chin down), htilt (deg, + = towards the left shoulder), turn (deg, + = look left)
  arms   lsh, rsh shoulder shrug (m); lh = (out, up, forward) hand target from the shoulder in the chest frame
         (out is + away from the body on that side); lp = elbow direction hint (out, up, forward); same for r*
  legs   lf = (out, forward, height) ankle from its standing spot under the hip (m); lturn: toes out (deg);
         lpoint: toes pointed (0..1); lkx: knee outward hint; same for r*

Keys are (beat, pose) pairs inside one cycle of `beats` beats; the cycle loops. Between keys values follow a smooth
periodic spline (`snap` 0..1 makes the moves stop at the keys, for hits). `alt=True` adds the mirror image of the
keys half a cycle later (left/right swapped), for steps that alternate sides. A groove layer adds a knee bounce on
every beat (`bounce`, m; `bounce_every` beats) and a head nod (`nodbeat`, deg).

The pelvis height comes from the feet: as high as the planted legs reach with the knees a little soft, then `dy`.
Two-bone IK places elbows and knees; the result is MediaPipe's 33 landmarks in the game's axes (metres, x = the
dancer's left when facing you, y up, z towards you, origin between the hips) plus `lift`, the lowest foot point
above the floor (jumps).
"""
import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from build_moves import limb_dirs  # noqa: E402

# ---------------------------------------------------------------- skeleton (metres)
HIP_W, SH_W, TORSO = 0.21, 0.34, 0.50
UARM, FARM, THIGH, SHIN = 0.28, 0.25, 0.42, 0.41
ANKLE_H, NECK = 0.075, 0.07
REACH_ARM, REACH_LEG = UARM + FARM, THIGH + SHIN
HEAD = {                    # head frame: x = left, y = up, z = forward, from the head base
    0: (0.0, 0.10, 0.10),
    1: (0.016, 0.128, 0.092), 2: (0.033, 0.132, 0.086), 3: (0.048, 0.128, 0.076),
    4: (-0.016, 0.128, 0.092), 5: (-0.033, 0.132, 0.086), 6: (-0.048, 0.128, 0.076),
    7: (0.075, 0.11, 0.0), 8: (-0.075, 0.11, 0.0),
    9: (0.025, 0.065, 0.088), 10: (-0.025, 0.065, 0.088),
}

DEFAULTS = dict(
    hx=0.0, hz=0.0, dy=0.0, jump=0.0, yaw=0.0, tilt=0.0, gx=0.0, gz=0.0,
    lean=0.0, side=0.0, twist=0.0, nod=0.0, htilt=0.0, turn=0.0, lsh=0.0, rsh=0.0,
    lh=(0.05, -0.50, 0.07), lp=(0.35, -0.2, -1.0), rh=(0.05, -0.50, 0.07), rp=(0.35, -0.2, -1.0),
    lf=(0.0, 0.0, 0.0), lturn=8.0, lpoint=0.0, lkx=0.25,
    rf=(0.0, 0.0, 0.0), rturn=8.0, rpoint=0.0, rkx=0.25,
)
VEC3 = {"lh", "lp", "rh", "rp", "lf", "rf"}
# what changes sign / swaps in the mirror image
NEGATE = {"hx", "gx", "yaw", "tilt", "side", "twist", "htilt", "turn"}
SWAPS = [("lsh", "rsh"), ("lh", "rh"), ("lp", "rp"), ("lf", "rf"), ("lturn", "rturn"), ("lpoint", "rpoint"),
         ("lkx", "rkx")]


def names():
    out = []
    for k, v in DEFAULTS.items():
        out += [f"{k}.{i}" for i in range(3)] if k in VEC3 else [k]
    return out


NAMES = names()


def flatten(pose):
    out = []
    for k, v in DEFAULTS.items():
        val = pose.get(k, v)
        out += list(val) if k in VEC3 else [float(val)]
    return np.array(out, float)


def unflatten(x):
    pose, i = {}, 0
    for k in DEFAULTS:
        if k in VEC3:
            pose[k] = x[i:i + 3]
            i += 3
        else:
            pose[k] = x[i]
            i += 1
    return pose


def mirror(pose):
    m = dict(pose)
    for k in NEGATE:
        if k in pose:
            m[k] = -pose[k]
    for a, b in SWAPS:
        va, vb = pose.get(a), pose.get(b)
        m.pop(a, None)
        m.pop(b, None)
        if va is not None:
            m[b] = va
        if vb is not None:
            m[a] = vb
    return m


# ---------------------------------------------------------------- rotations
def Rx(d):
    a = math.radians(d)
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def Ry(d):
    a = math.radians(d)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def Rz(d):
    a = math.radians(d)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def two_bone(root, target, a, b, pole):
    """Joint position of a two-bone chain root->joint->target with lengths a, b, bending towards `pole`."""
    d = target - root
    dist = np.linalg.norm(d)
    dist_c = min(max(dist, abs(a - b) + 1e-4), (a + b) * 0.999)
    u = d / dist if dist > 1e-9 else np.array([0, -1.0, 0])
    end = root + u * dist_c
    v = pole - np.dot(pole, u) * u
    v = unit(v) if np.linalg.norm(v) > 1e-6 else unit(np.cross(u, [1.0, 0, 0]))
    cos_a = (a * a + dist_c * dist_c - b * b) / (2 * a * dist_c)
    sin_a = math.sqrt(max(0.0, 1 - cos_a * cos_a))
    return root + a * (cos_a * u + sin_a * v), end


# ---------------------------------------------------------------- one pose -> 33 landmarks
def solve(p):
    """Pose dict (full) -> (33, 3) landmarks in stage coordinates (floor at y = 0)."""
    P = np.zeros((33, 3))
    yaw = p["yaw"]
    Rp = Ry(yaw) @ Rz(p["tilt"])
    stage = Ry(yaw)
    ground = np.array([p["gx"], 0.0, p["gz"]])
    # feet (ankles) on the stage
    ank = {}
    for side, sgn in (("l", 1), ("r", -1)):
        fx, fz, fy = p[side + "f"]
        ank[side] = ground + stage @ np.array([sgn * (HIP_W / 2 + fx), ANKLE_H + fy, fz])
    # pelvis height: as high as the planted legs reach (knees soft), then dy and jump
    hip_local = {s: Rp @ np.array([sg * HIP_W / 2, 0, 0]) for s, sg in (("l", 1), ("r", -1))}
    x0, z0 = p["hx"], p["hz"]
    heights = []
    for s in ("l", "r"):
        if p[s + "f"][2] > 0.02:
            continue
        hip = np.array([x0, 0, z0]) + hip_local[s]
        dh = math.hypot(ank[s][0] - hip[0], ank[s][2] - hip[2])
        L = REACH_LEG * 0.975
        heights.append(ank[s][1] + math.sqrt(max(L * L - dh * dh, 0.01)) - hip_local[s][1])
    y0 = min(heights) if heights else ANKLE_H + REACH_LEG * 0.975
    jump = p["jump"]
    pel = np.array([x0, y0 + p["dy"] + jump, z0])
    for s in ("l", "r"):
        ank[s] = ank[s] + np.array([0, jump, 0])
    # legs
    for s, sgn, ih, ik, ia, iheel, itoe in (("l", 1, 23, 25, 27, 29, 31), ("r", -1, 24, 26, 28, 30, 32)):
        hip = pel + hip_local[s]
        fyaw = yaw + sgn * p[s + "turn"]
        fwd = Ry(fyaw) @ np.array([0, 0, 1.0])
        pole = fwd + np.array([sgn * p[s + "kx"], 0, 0])
        knee, a = two_bone(hip, ank[s], THIGH, SHIN, pole)
        pt = min(max(p[s + "point"], 0.0), 1.0)
        th = math.radians(55 * pt)
        tdir = math.cos(th) * fwd + math.sin(th) * np.array([0, -1.0, 0])
        P[ih], P[ik], P[ia] = hip, knee, a
        P[iheel] = a - 0.05 * fwd + np.array([0, -0.045 * (1 - pt) - 0.02 * pt, 0])
        P[itoe] = a + 0.15 * tdir + np.array([0, -0.06 * (1 - pt), 0])
    # spine and shoulders
    Rc = Ry(yaw + p["twist"]) @ Rz(-p["side"]) @ Rx(p["lean"])
    mid = pel + Rc @ np.array([0, TORSO, 0])
    sh = {"l": mid + Rc @ np.array([SH_W / 2, p["lsh"], 0]), "r": mid + Rc @ np.array([-SH_W / 2, p["rsh"], 0])}
    # head
    Rh = Rc @ Ry(p["turn"]) @ Rz(-p["htilt"]) @ Rx(p["nod"])
    base = mid + Rc @ np.array([0, NECK, 0.01]) + np.array([0, (p["lsh"] + p["rsh"]) / 3, 0])
    for i, off in HEAD.items():
        P[i] = base + Rh @ np.array(off)
    # arms
    for s, sgn, ish, iel, iwr, ipk, iix, ith in (("l", 1, 11, 13, 15, 17, 19, 21), ("r", -1, 12, 14, 16, 18, 20, 22)):
        hx_, hy_, hz_ = p[s + "h"]
        px_, py_, pz_ = p[s + "p"]
        S = sh[s]
        T = S + Rc @ np.array([sgn * hx_, hy_, hz_])
        pole = Rc @ np.array([sgn * px_, py_, pz_])
        E, W = two_bone(S, T, UARM, FARM, pole)
        f = unit(W - E)
        sv = unit(np.cross(f, unit(pole)))
        P[ish], P[iel], P[iwr] = S, E, W
        P[iix] = W + 0.085 * f + 0.012 * sgn * sv
        P[ipk] = W + 0.075 * f - 0.022 * sgn * sv
        P[ith] = W + 0.045 * f + 0.03 * sgn * sv
    return P


# ---------------------------------------------------------------- keys -> loop
def expand_keys(move):
    beats = move["beats"]
    base = dict(move.get("base", {}))
    keys = []
    for b, pose in move["keys"]:
        keys.append((b % beats, {**base, **pose}))
    if move.get("alt"):
        keys += [((b + beats / 2) % beats, {**base, **mirror(pose)}) for b, pose in move["keys"]]
    keys.sort(key=lambda k: k[0])
    return beats, keys


def spline(keys, beats, n, snap=0.0):
    """Periodic cubic Hermite through the key vectors; n samples over the cycle."""
    t = np.array([k[0] for k in keys], float)
    V = np.stack([flatten(k[1]) for k in keys])
    m = len(t)
    if m == 1:
        return np.repeat(V, n, axis=0)
    # tangents (non-uniform finite differences), scaled down by snap
    tp = np.concatenate([t[-1:] - beats, t, t[:1] + beats])
    Vp = np.concatenate([V[-1:], V, V[:1]])
    M = np.zeros_like(V)
    for i in range(m):
        d0 = (Vp[i + 1] - Vp[i]) / max(tp[i + 1] - tp[i], 1e-6)
        d1 = (Vp[i + 2] - Vp[i + 1]) / max(tp[i + 2] - tp[i + 1], 1e-6)
        M[i] = 0.5 * (d0 + d1) * (1 - snap)
    out = np.zeros((n, V.shape[1]))
    for j in range(n):
        u = j * beats / n
        k = int(np.searchsorted(t, u, side="right")) - 1     # last key at or before u; -1: before the first
        if k < 0:
            k0, k1, ta, tb = m - 1, 0, t[-1] - beats, t[0]
        else:
            k0, ta = k, t[k]
            k1, tb = (k + 1, t[k + 1]) if k + 1 < m else (0, t[0] + beats)
        d = max(tb - ta, 1e-6)
        s = (u - ta) / d
        h00, h10, h01, h11 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2
        out[j] = h00 * V[k0] + h10 * d * M[k0] + h01 * V[k1] + h11 * d * M[k1]
    return out


def build(move):
    beats, keys = expand_keys(move)
    n = max(24, 12 * beats)
    X = spline(keys, beats, n, move.get("snap", 0.0))
    frames, lift = [], []
    bounce, every = move.get("bounce", 0.0), move.get("bounce_every", 1)
    nodbeat = move.get("nodbeat", 0.0)
    for j in range(n):
        p = unflatten(X[j])
        u = j * beats / n
        ph = 2 * math.pi * u / every
        p["dy"] = p["dy"] - bounce * (0.5 + 0.5 * math.cos(ph))
        p["nod"] = p["nod"] + nodbeat * (0.5 + 0.5 * math.cos(ph))
        P = solve(p)
        low = float(np.min(P[27:33, 1]))
        lift.append(max(0.0, low - 0.015))
        frames.append(P - (P[23] + P[24]) / 2)
    F = np.array(frames)
    lift = np.array(lift)
    lift[lift < 0.02] = 0
    motion = 1 - np.linalg.norm(limb_dirs(F).mean(axis=0), axis=-1)
    info = {k: v for k, v in move.items() if k not in ("keys", "base", "alt", "snap", "bounce", "bounce_every", "nodbeat")}
    info.update({
        "beats": beats, "natural_bpm": move["bpm"], "source": "authored", "cycles": 0, "regularity": 1.0,
        "limb_motion": [round(float(v), 3) for v in motion], "vis": [1.0] * 33,
        "lift": [round(float(v), 3) for v in lift], "frames": np.round(F, 3).tolist(),
    })
    info.pop("bpm", None)
    return info


def draw_sheet(path, info):
    import cv2
    P, lf = np.array(info["frames"]), info["lift"]
    n, cell = 16, 120
    img = np.full((cell * 2 + 34, cell * n, 3), 255, np.uint8)
    bones = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
             (24, 26), (26, 28), (27, 31), (28, 32), (29, 31), (30, 32), (15, 19), (16, 20)]
    for k in range(n):
        i = int(k * len(P) / n)
        f = P[i]
        for row, ax in enumerate((0, 2)):
            ox, oy = k * cell + cell // 2, row * cell + cell // 2 + 40
            s = 52
            for a, b in bones:
                col = (0, 0, 220) if (a % 2 == 1) else (220, 80, 0)
                sx = -1 if ax == 0 else 1
                cv2.line(img, (int(ox + sx * f[a, ax] * s), int(oy - (f[a, 1] + lf[i]) * s)),
                         (int(ox + sx * f[b, ax] * s), int(oy - (f[b, 1] + lf[i]) * s)), col, 2)
            hc = (f[7] + f[8]) / 2
            cv2.circle(img, (int(ox + (-1 if ax == 0 else 1) * hc[ax] * s), int(oy - (hc[1] + lf[i]) * s)), 6,
                       (40, 40, 40), 1)
        cv2.putText(img, f"{k * info['beats'] / n:.2f}", (k * cell + 4, cell * 2 + 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.38, (90, 90, 90), 1)
    cv2.putText(img, f"{info['id']}: {info['label']}  ({info['beats']} beats, {info['natural_bpm']} bpm)  "
                     f"top: front as in a mirror, bottom: side (facing right)", (5, 16), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (0, 0, 0), 1)
    cv2.imwrite(path, img)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--sheet")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    from hook_steps import STEPS
    only = set(filter(None, args.only.split(",")))
    moves = []
    for m in STEPS:
        if only and m["id"] not in only:
            continue
        info = build(m)
        moves.append(info)
        F = np.array(info["frames"])
        lens = {n: float(np.ptp(np.linalg.norm(F[:, a] - F[:, b], axis=1))) for n, (a, b) in
                {"uarm": (11, 13), "farm": (13, 15), "thigh": (23, 25), "shin": (25, 27)}.items()}
        print(f"{info['id']:16s} {info['beats']} beats {info['natural_bpm']} bpm  max lift {max(info['lift']):.2f}  "
              f"bone drift {max(lens.values()) * 100:.1f} cm")
        if args.sheet:
            os.makedirs(args.sheet, exist_ok=True)
            draw_sheet(os.path.join(args.sheet, f"{info['id']}.png"), info)
    json.dump({"moves": moves}, open(args.out, "w"), separators=(",", ":"))
    print(f"{len(moves)} moves -> {args.out}")


if __name__ == "__main__":
    main()
