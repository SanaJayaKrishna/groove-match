"""
Turn pose tracks (tools/extract_poses.py) into looping game moves (step 2 of making game moves).

    python tools/build_moves.py SPEC.json --out web/game/moves.json [--sheet DIR]

SPEC.json lists the sources and, for each move, where in which video it is performed:
    {"sources": {"cardio": {"track": "/src/cardio5min.npz", "title": "...", "author": "...", "licence": "CC BY 3.0",
                            "url": "https://commons.wikimedia.org/wiki/File:..."}},
     "moves": [{"id": "jacks", "label": "Jumping jacks", "source": "cardio", "start": 20, "end": 60}, ...]}

For every move:
  1. keep the frames where the whole body is seen at the usual size (drops close-up cuts and frames without a person)
  2. turn the body to face the camera (the segment's mean hip direction) and convert to the viewer axes:
     metres, x to the image's right (the dancer's left), y up, z towards the camera
  3. find the repeat period (the lag at which the pose repeats best; alternating moves get their full left+right cycle)
  4. find every repetition, stretch each to FRAMES samples, and take the per-sample median over all repetitions
  5. smooth the loop with a Fourier series (HARMONICS harmonics, so the end joins the start seamlessly)
  6. count the beats: the cycle has as many beats as gives a tempo nearest 128 BPM; phase 0 is put where the
     body pauses (the end points of the movement land on the beats)
  7. lift: how far the lowest foot is above the floor (from the 2D video), so jumps can be shown

Two more kinds of entry:
    {"id": "stand", "static": true, "source": ..., "start": 12, "end": 16}     a held pose (median of the frames)
    {"id": "arm_jacks", "upper": "jacks", "lower": "stand", "label": ...}      arms and head of one move on the
        legs of another (aerobics "layering": legs first, then add the arms); both already built above it
"""
import argparse
import json
import os
import sys

import numpy as np

FRAMES = 48                    # samples per cycle
HARMONICS = 10
FULL_BODY = [0, 11, 12, 23, 24, 25, 26, 27, 28]
# limbs used to compare poses: (from, to)
LIMBS = [(11, 13), (13, 15), (12, 14), (14, 16), (23, 25), (25, 27), (24, 26), (26, 28), (11, 12), (23, 24)]
SWAP = [0, 4, 5, 6, 1, 2, 3, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17, 20, 19, 22, 21, 24, 23, 26, 25, 28, 27,
        30, 29, 32, 31]


def to_viewer(world):
    """MediaPipe world (x right, y down, z away) -> viewer (x right, y up, z towards the camera)."""
    out = world.copy()
    out[..., 1] *= -1
    out[..., 2] *= -1
    return out


def limb_dirs(P):
    """(..., 33, 3) -> (..., len(LIMBS), 3) unit vectors."""
    d = np.stack([P[..., b, :] - P[..., a, :] for a, b in LIMBS], axis=-2)
    return d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-9)


def sim(Fa, Fb):
    """Mean cosine between limb directions, (..., L, 3) x (..., L, 3) -> (...)"""
    return np.mean(np.sum(Fa * Fb, axis=-1), axis=-1)


def resample(x, t0, t1, n):
    """Linearly resample rows of x (indexed by frame number, may be fractional) at n points over [t0, t1)."""
    pos = t0 + (t1 - t0) * np.arange(n) / n
    i = np.clip(np.floor(pos).astype(int), 0, len(x) - 2)
    f = (pos - i).reshape((-1,) + (1,) * (x.ndim - 1))
    return x[i] * (1 - f) + x[i + 1] * f


def fourier_smooth(x, k):
    """Low-pass a periodic signal along axis 0, keeping k harmonics."""
    X = np.fft.rfft(x, axis=0)
    X[k + 1:] = 0
    return np.fft.irfft(X, n=len(x), axis=0)


def select_frames(t, image, world, start, end, size):
    w, h = size
    seg = (t >= start) & (t <= end)
    ok = seg & ~np.isnan(world[:, 0, 0]) & ~np.isnan(image[:, 0, 0])
    vis = np.nan_to_num(image[:, :, 3])
    ok &= np.all(vis[:, FULL_BODY] >= 0.5, axis=1)
    ys = np.nan_to_num(image[:, :, 1], nan=-1)
    ok &= (ys[:, 0] > 0.01) & (np.max(ys[:, [27, 28]], axis=1) < 0.995)          # head and feet inside the frame
    sh = (image[:, 11, :2] + image[:, 12, :2]) / 2
    hp = (image[:, 23, :2] + image[:, 24, :2]) / 2
    torso_px = np.hypot((sh[:, 0] - hp[:, 0]) * w, (sh[:, 1] - hp[:, 1]) * h)
    med = np.median(torso_px[ok]) if ok.any() else 0
    ok &= (torso_px > 0.8 * med) & (torso_px < 1.25 * med)                         # close-up cuts
    # a few frames either side of anything dropped (cuts blur, tracking needs a moment)
    bad = seg & ~ok
    for s in (-3, -2, -1, 1, 2, 3):
        ok &= ~np.roll(bad, s)
    return ok, torso_px


def facing_turn(Pv):
    """Rotation about y (radians) that turns the mean hip line onto +x (the body then faces +z)."""
    d = Pv[:, 23] - Pv[:, 24]
    ang = np.arctan2(d[:, 2], d[:, 0])
    return float(np.arctan2(np.mean(np.sin(ang)), np.mean(np.cos(ang))))


def rot_y(P, a):
    c, s = np.cos(a), np.sin(a)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])      # rotates +x towards -z by a
    return P @ R.T


def lift_from_image(image, size, ok):
    """Lowest foot above the floor in metres, per frame (0 when standing)."""
    w, h = size
    feet = image[:, [27, 28, 29, 30, 31, 32], 1] * h               # pixels, y down
    low = np.max(feet, axis=1)                                    # the lowest point of the feet
    sh = (image[:, 11, :2] + image[:, 12, :2]) / 2
    hp = (image[:, 23, :2] + image[:, 24, :2]) / 2
    torso_px = np.hypot((sh[:, 0] - hp[:, 0]) * w, (sh[:, 1] - hp[:, 1]) * h)
    floor = np.nanpercentile(low[ok], 92)                          # feet on the floor most of the time
    m_per_px = 0.5 / np.maximum(torso_px, 1)                        # a torso is about 0.5 m
    return np.clip((floor - low) * m_per_px, 0, 1.0)


def period_frames(F, ok, fps, lo=0.45, hi=3.6):
    lags = np.arange(int(lo * fps), int(hi * fps) + 1)
    r = np.full(len(lags), -1.0)
    for i, L in enumerate(lags):
        both = ok[:-L] & ok[L:]
        if both.sum() > 3 * L:
            r[i] = np.mean(sim(F[:-L][both], F[L:][both]))
    if r.max() <= 0:
        raise ValueError("no repetition found")
    peaks = [i for i in range(1, len(r) - 1) if r[i] >= r[i - 1] and r[i] >= r[i + 1] and r[i] > 0]
    best = max(r[i] for i in peaks)
    i1 = next(i for i in peaks if r[i] >= best - 0.04)               # first strong peak
    T = lags[i1]
    # parabolic refinement
    if 0 < i1 < len(r) - 1:
        a, b, c = r[i1 - 1], r[i1], r[i1 + 1]
        den = a - 2 * b + c
        T = T + (0.5 * (a - c) / den if abs(den) > 1e-9 else 0)
    # alternating moves (left then right): the full cycle repeats clearly better than the half
    j = np.argmin(np.abs(lags - 2 * T))
    alternating = abs(lags[j] - 2 * T) < 2 and r[j] > r[i1] + 0.02
    return (2 * T if alternating else T), alternating, r, lags


def find_cycles(F, ok, T):
    """Start (fractional frame) and length of every repetition, matched to the most regular one."""
    n = len(F)
    Ti = int(np.ceil(T * 1.2)) + 2
    def window(p, L):
        a, b = int(np.floor(p)), int(np.ceil(p + L)) + 1
        if a < 0 or b > n or not ok[a:b].all():
            return None
        return resample(F, p, p + L, FRAMES)
    # template: the window most like the next one
    best, tmpl = -1, None
    for p in range(0, n - 2 * Ti):
        A, B = window(p, T), window(p + T, T)
        if A is None or B is None:
            continue
        s = sim(A, B).mean()
        if s > best:
            best, tmpl = s, A
    if tmpl is None:
        raise ValueError("no clean repetition: too few usable frames")
    score = np.full(n, -1.0)
    for p in range(n - Ti):
        W = window(p, T)
        if W is not None:
            score[p] = sim(W, tmpl).mean()
    cycles, used = [], np.zeros(n, bool)
    thr = 0.86 * score.max()
    for p in np.argsort(-score):
        if score[p] < thr:
            break
        if used[max(0, p - int(0.6 * T)):p + int(0.6 * T)].any():
            continue
        # let each repetition have its own length (tempo drifts)
        bestL, bestS = T, score[p]
        for L in np.linspace(0.85 * T, 1.15 * T, 13):
            W = window(p, L)
            if W is not None:
                s = sim(W, tmpl).mean()
                if s > bestS:
                    bestL, bestS = L, s
        used[p] = True
        cycles.append((float(p), float(bestL), float(bestS)))
    cycles.sort()
    return cycles, tmpl, float(best)


def beat_phase(P, beats):
    """Phase offset (0..1) so the beats fall where the body pauses (the end points of the movement)."""
    speed = np.linalg.norm(np.roll(P, -1, axis=0) - np.roll(P, 1, axis=0), axis=-1).sum(axis=-1)
    n = len(P)
    best, off = None, 0
    for o in range(n):
        s = sum(speed[(o + int(round(k * n / beats))) % n] for k in range(beats))
        if best is None or s < best:
            best, off = s, o
    return off


def build_move(spec, src, track):
    t, image, world = track["t"], track["image"], track["world"]
    meta = json.loads(str(track["meta"]))
    size = (meta["width"], meta["height"])
    fps = 1.0 / np.median(np.diff(t))
    ok, _ = select_frames(t, image, world, spec["start"], spec["end"], size)
    if ok.sum() < 2 * fps:
        raise ValueError(f"{spec['id']}: only {ok.sum()} usable frames")
    Pv = to_viewer(np.nan_to_num(world))
    turn = facing_turn(Pv[ok])
    Pv = rot_y(Pv, turn)
    lift = lift_from_image(np.nan_to_num(image), size, ok)
    F = limb_dirs(Pv)
    T, alternating, r, lags = period_frames(F, ok, fps, spec.get("min_period", 0.45), spec.get("max_period", 3.6))
    if spec.get("period"):                                     # forced (seconds)
        T = spec["period"] * fps
    cycles, tmpl, regular = find_cycles(F, ok, T)
    if len(cycles) < 3:
        raise ValueError(f"{spec['id']}: only {len(cycles)} repetitions found")
    reps = np.stack([resample(Pv, p, p + L, FRAMES) for p, L, _ in cycles])          # (C, FRAMES, 33, 3)
    lifts = np.stack([resample(lift, p, p + L, FRAMES) for p, L, _ in cycles])
    P = np.median(reps, axis=0)
    lf = np.median(lifts, axis=0)
    P = fourier_smooth(P, HARMONICS)
    lf = np.clip(fourier_smooth(lf, HARMONICS // 2), 0, None)
    lf[lf < 0.02] = 0
    period_s = float(np.mean([L for _, L, _ in cycles]) / fps)
    want = spec.get("bpm_target", 128)
    beats = spec.get("beats") or min((1, 2, 4, 8), key=lambda b: abs(np.log((60 * b / period_s) / want)))
    off = beat_phase(P, beats) if spec.get("align", True) else 0
    P = np.roll(P, -off, axis=0)
    lf = np.roll(lf, -off, axis=0)
    if spec.get("mirror"):                                      # left <-> right
        P = P[:, SWAP] * np.array([-1, 1, 1])
    vis = np.nan_to_num(image[ok][:, :, 3]).mean(axis=0)
    # how much each limb moves over the cycle (scoring weighs moving limbs more)
    D = limb_dirs(P)
    motion = 1 - np.linalg.norm(D.mean(axis=0), axis=-1)                       # 0: still ... 1: all directions
    spread = float(np.median(np.std(np.stack([sim(limb_dirs(rp), limb_dirs(P)) for rp in reps]), axis=0)))
    info = {
        "id": spec["id"], "label": spec["label"], "beats": int(beats),
        "natural_bpm": round(60 * beats / period_s, 1), "period_s": round(period_s, 3),
        "alternating": bool(alternating), "cycles": len(cycles), "regularity": round(regular, 3),
        "match_mean": round(float(np.mean([s for _, _, s in cycles])), 3), "spread": round(spread, 3),
        "turned_deg": round(float(np.degrees(turn)), 1), "usable_frames": int(ok.sum()),
        "segment": [spec["start"], spec["end"]], "source": spec["source"],
        "cues": spec.get("cues", ""), "impact": spec.get("impact", "low"),
        "limb_motion": [round(float(m), 3) for m in motion],
        "vis": [round(float(v), 2) for v in vis],
        "lift": [round(float(v), 3) for v in lf],
        "frames": np.round(P, 3).tolist(),
    }
    return info, {"r": r, "lags": lags, "fps": fps, "cycles": cycles, "P": P, "reps": reps}


def build_static(spec, track):
    t, image, world = track["t"], track["image"], track["world"]
    meta = json.loads(str(track["meta"]))
    ok, _ = select_frames(t, image, world, spec["start"], spec["end"], (meta["width"], meta["height"]))
    if ok.sum() < 5:
        raise ValueError(f"{spec['id']}: only {ok.sum()} usable frames")
    Pv = to_viewer(np.nan_to_num(world))
    Pv = rot_y(Pv, facing_turn(Pv[ok]))
    P = np.repeat(np.median(Pv[ok], axis=0)[None], FRAMES, axis=0)
    vis = np.nan_to_num(image[ok][:, :, 3]).mean(axis=0)
    return {"id": spec["id"], "label": spec["label"], "beats": spec.get("beats", 4), "natural_bpm": None,
            "period_s": None, "alternating": False, "cycles": 0, "regularity": 1.0, "match_mean": 1.0, "spread": 0,
            "turned_deg": 0, "usable_frames": int(ok.sum()), "segment": [spec["start"], spec["end"]],
            "source": spec["source"], "cues": spec.get("cues", ""), "impact": "none", "static": True,
            "limb_motion": [0.0] * len(LIMBS), "vis": [round(float(v), 2) for v in vis], "lift": [0.0] * FRAMES,
            "frames": np.round(P, 3).tolist()}


UPPER = list(range(0, 23))                          # head, shoulders, arms, hands
LOWER = list(range(23, 33))                         # hips, legs, feet


def build_combined(spec, built):
    U, L = built[spec["upper"]], built[spec["lower"]]
    beats = spec.get("beats") or max(U["beats"], L["beats"])
    def at_beats(m):                                 # repeat a move's cycle to cover `beats`
        P = np.array(m["frames"])
        reps = beats // m["beats"] if beats % m["beats"] == 0 else 1
        idx = (np.arange(FRAMES) * reps) % FRAMES
        return P[idx], np.array(m["lift"])[idx]
    PU, _ = at_beats(U)
    PL, lf = at_beats(L)
    P = PL.copy()
    P[:, UPPER] = PU[:, UPPER]
    vis = np.minimum(np.array(U["vis"]), np.array(L["vis"]))
    motion = 1 - np.linalg.norm(limb_dirs(P).mean(axis=0), axis=-1)
    return {"id": spec["id"], "label": spec["label"], "beats": int(beats), "natural_bpm": U["natural_bpm"],
            "period_s": None, "alternating": U["alternating"] or L["alternating"], "cycles": 0,
            "regularity": min(U["regularity"], L["regularity"]), "match_mean": min(U["match_mean"], L["match_mean"]),
            "spread": max(U["spread"], L["spread"]), "turned_deg": 0, "usable_frames": 0, "segment": None,
            "source": U["source"], "combined": {"upper": U["id"], "lower": L["id"]}, "cues": spec.get("cues", ""),
            "impact": L.get("impact", "low"), "limb_motion": [round(float(m), 3) for m in motion],
            "vis": [round(float(v), 2) for v in vis], "lift": [round(float(v), 3) for v in lf],
            "frames": np.round(P, 3).tolist()}


def draw_sheet(path, info, extra):
    """Stick figures of the cycle (front and side) for checking by eye."""
    import cv2
    P = np.array(info["frames"])
    n = 12
    cell = 160
    img = np.full((cell * 2 + 30, cell * n, 3), 255, np.uint8)
    bones = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
             (24, 26), (26, 28), (27, 31), (28, 32), (0, 11), (0, 12)]
    for k in range(n):
        f = P[int(k * FRAMES / n)]
        for row, (ax, sgn) in enumerate([(0, 1), (2, 1)]):
            ox, oy = k * cell + cell // 2, row * cell + cell // 2 + 30
            sx = 75
            for a, b in bones:
                pa = (int(ox + sgn * f[a, ax] * sx), int(oy - f[a, 1] * sx))
                pb = (int(ox + sgn * f[b, ax] * sx), int(oy - f[b, 1] * sx))
                col = (0, 0, 220) if (a % 2 == 1 and a > 10) else (220, 80, 0)
                cv2.line(img, pa, pb, col, 2)
    cv2.putText(img, f"{info['id']}: {info['beats']} beats, {info['natural_bpm']} bpm, {info['cycles']} reps, "
                     f"regular {info['regularity']}, turned {info['turned_deg']} deg  (top: front, bottom: side)",
                (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.imwrite(path, img)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("spec")
    p.add_argument("--out", required=True)
    p.add_argument("--sheet", help="folder for stick-figure sheets of every move")
    args = p.parse_args()
    spec = json.load(open(args.spec, encoding="utf-8"))
    tracks = {k: np.load(v["track"], allow_pickle=False) for k, v in spec["sources"].items()}
    moves, built = [], {}
    for m in spec["moves"]:
        try:
            if m.get("static"):
                info, extra = build_static(m, tracks[m["source"]]), None
            elif m.get("upper"):
                info, extra = build_combined(m, built), None
            else:
                info, extra = build_move(m, spec["sources"][m["source"]], tracks[m["source"]])
        except (ValueError, KeyError) as e:
            print(f"SKIP {m['id']}: {e}")
            continue
        built[info["id"]] = info
        if m.get("hidden"):                          # only a building block for combined moves
            continue
        moves.append(info)
        if extra is None:
            print(f"{info['id']:18s} beats {info['beats']}  ({'held pose' if info.get('static') else 'combined'})")
        else:
          print(f"{info['id']:18s} beats {info['beats']}  natural {info['natural_bpm']:6.1f} bpm  period "
              f"{info['period_s']:.2f} s  reps {info['cycles']:3d}  regular {info['regularity']:.3f}  match "
              f"{info['match_mean']:.3f}  spread {info['spread']:.3f}  alt {info['alternating']}  turned "
              f"{info['turned_deg']:6.1f}  frames {info['usable_frames']}")
        if args.sheet:
            os.makedirs(args.sheet, exist_ok=True)
            draw_sheet(os.path.join(args.sheet, f"{info['id']}.png"), info, extra)
    sources = {k: {kk: vv for kk, vv in v.items() if kk != "track"} for k, v in spec["sources"].items()}
    out = {"version": 1, "frames_per_cycle": FRAMES,
           "axes": "metres; x to the image's right (the dancer's left when facing you), y up, z towards the "
                   "viewer; origin between the hips; MediaPipe's 33 landmarks",
           "made_with": "tools/extract_poses.py (MediaPipe Pose, heavy) + tools/build_moves.py",
           "sources": sources, "moves": moves}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, separators=(",", ":"))
    print(f"{len(moves)} moves -> {args.out} ({os.path.getsize(args.out) // 1024} KB)")
    return 0 if moves else 1


if __name__ == "__main__":
    sys.exit(main())
