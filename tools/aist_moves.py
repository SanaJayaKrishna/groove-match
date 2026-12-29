"""
Game moves from AIST++ (real dancers, 3D keypoints from 9 calibrated cameras).

    python tools/aist_moves.py --kp DIR/keypoints3d --survey --sheet DIR          look at all 100 basic moves
    python tools/aist_moves.py --kp DIR/keypoints3d --spec tools/aist_spec.json --out aist_moves.json [--sheet DIR]

AIST++ (Li, Yang, Ross, Kanazawa, ICCV 2021; https://google.github.io/aistplusplus_dataset/) gives the 3D keypoints
of the AIST Dance Video DB (Tsuchida et al., ISMIR 2019). The annotations are licensed by Google LLC under
CC BY 4.0; only the keypoints are used here (no video, no music).

The "basic dance" set has 10 street-dance genres x 10 basic moves (choreographies ch01..ch10); each move is danced
by 3 dancers at 4 tempos, and every clip is exactly 16 beats long, so the beat grid is known:
  1. COCO-17 keypoints (cm, y up) -> MediaPipe's 33 landmarks in the game's axes (metres; x = the dancer's left when
     facing you, y up, z towards you); hands and feet are added along the forearm and the facing direction
  2. turn each clip to face the camera
  3. resample every clip onto its beat grid (24 samples per beat)
  4. cycle length in beats (1, 2, 4 or 8): the shortest lag at which the pose repeats nearly as well as the best
  5. line up all 12 clips (circular shift) and take the per-sample median over every repetition of every clip
  6. Fourier smoothing (5 harmonics per beat), 12 frames per beat; phase 0 = the downbeat of the music
  7. lift: lowest ankle above the floor (jumps)
"""
import argparse
import glob
import json
import os
import pickle
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from build_moves import LIMBS, SWAP, limb_dirs, sim, fourier_smooth  # noqa: E402

SPB = 24                      # grid samples per beat
OUT_PER_BEAT = 12             # frames per beat in the output loop
GENRES = {"BR": "Break", "PO": "Pop", "LO": "Lock", "MH": "Middle hip-hop", "LH": "LA hip-hop", "HO": "House",
          "WA": "Waack", "KR": "Krump", "JS": "Street jazz", "JB": "Ballet jazz"}


def coco_to_mp(K):
    """(N, 17, 3) COCO keypoints in metres (viewer axes) -> (N, 33, 3) MediaPipe-style landmarks."""
    N = len(K)
    P = np.zeros((N, 33, 3))
    nose, leye, reye, lear, rear = K[:, 0], K[:, 1], K[:, 2], K[:, 3], K[:, 4]
    P[:, 0] = nose
    P[:, 2], P[:, 5] = leye, reye
    P[:, 1], P[:, 3] = leye + 0.12 * (nose - leye), leye + 0.25 * (lear - leye)
    P[:, 4], P[:, 6] = reye + 0.12 * (nose - reye), reye + 0.25 * (rear - reye)
    P[:, 7], P[:, 8] = lear, rear
    head_mid = (lear + rear) / 2
    down = np.cross(lear - rear, nose - head_mid)              # roughly "down" in the head frame
    down /= np.maximum(np.linalg.norm(down, axis=-1, keepdims=True), 1e-9)
    side = (lear - rear) / np.maximum(np.linalg.norm(lear - rear, axis=-1, keepdims=True), 1e-9)
    mouth = nose + 0.04 * down
    P[:, 9], P[:, 10] = mouth + 0.025 * side, mouth - 0.025 * side
    P[:, 11:17] = K[:, 5:11]
    P[:, 23:29] = K[:, 11:17]
    # hands: along the forearm, fanned a little sideways
    for wr, el, pinky, index, thumb, sgn in ((15, 13, 17, 19, 21, 1), (16, 14, 18, 20, 22, -1)):
        f = P[:, wr] - P[:, el]
        f /= np.maximum(np.linalg.norm(f, axis=-1, keepdims=True), 1e-9)
        s = np.cross(f, np.array([0.0, 0.0, 1.0]))
        s /= np.maximum(np.linalg.norm(s, axis=-1, keepdims=True), 1e-9)
        P[:, index] = P[:, wr] + 0.085 * f + 0.012 * sgn * s
        P[:, pinky] = P[:, wr] + 0.075 * f - 0.022 * sgn * s
        P[:, thumb] = P[:, wr] + 0.045 * f + 0.03 * sgn * s
    # feet: forward = facing direction (perpendicular to the hip line, horizontal)
    hipline = P[:, 23] - P[:, 24]
    fwd = np.stack([-hipline[:, 2], np.zeros(N), hipline[:, 0]], axis=-1)
    fwd /= np.maximum(np.linalg.norm(fwd, axis=-1, keepdims=True), 1e-9)
    up = np.array([0.0, 1.0, 0.0])
    for an, heel, toe in ((27, 29, 31), (28, 30, 32)):
        P[:, heel] = P[:, an] - 0.05 * fwd - 0.045 * up
        P[:, toe] = P[:, an] + 0.15 * fwd - 0.06 * up
    return P


def load_clip(path):
    d = pickle.load(open(path, "rb"))
    K = np.asarray(d.get("keypoints3d_optim", d["keypoints3d"]), float) / 100.0      # cm -> m, y up
    P = coco_to_mp(K)
    # face +z: turn the mean hip line onto +x
    hl = P[:, 23] - P[:, 24]
    a = np.arctan2(np.mean(np.sin(np.arctan2(hl[:, 2], hl[:, 0]))), np.mean(np.cos(np.arctan2(hl[:, 2], hl[:, 0]))))
    c, s = np.cos(a), np.sin(a)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    P = P @ R.T
    # handedness: the nose must be in front of the shoulders (else the data is mirrored: flip z)
    if np.mean(P[:, 0, 2] - (P[:, 11, 2] + P[:, 12, 2]) / 2) < 0:
        P[..., 2] *= -1
    ank = np.minimum(P[:, 27, 1], P[:, 28, 1])
    floor = np.percentile(ank, 10) - 0.07
    return P, floor, float(np.degrees(a))


def to_grid(P, beats=16):
    n = len(P)
    pos = np.arange(beats * SPB) * (n - 1) / (beats * SPB)
    i = np.clip(np.floor(pos).astype(int), 0, n - 2)
    f = (pos - i)[:, None, None]
    return P[i] * (1 - f) + P[i + 1] * f


def cycle_beats(Fs):
    """Shortest of 1, 2, 4, 8 beats at which the limb directions repeat nearly as well as the best."""
    score = {}
    for L in (1, 2, 4, 8):
        lag = L * SPB
        score[L] = float(np.mean([sim(F[:-lag], F[lag:]).mean() for F in Fs]))
    best = max(score.values())
    L = next(L for L in (1, 2, 4, 8) if score[L] >= best - 0.025)
    return L, score


def fold(P, L, shift=0):
    """(16*SPB, 33, 3) -> (cycles, L*SPB, 33, 3), starting `shift` samples in (circular over the clip)."""
    n = L * SPB
    Q = np.roll(P, -shift, axis=0)
    k = len(Q) // n
    return Q[:k * n].reshape(k, n, *P.shape[1:])


def build(seq_paths, spec=None):
    clips = []
    for p in seq_paths:
        P, floor, turn = load_clip(p)
        name = os.path.basename(p)[:-4]
        n_frames = len(P)
        bpm = 16 * 60 / (n_frames / 60)
        G = to_grid(P)
        lift = np.clip(np.minimum(G[:, 27, 1], G[:, 28, 1]) - 0.07 - floor, 0, None)
        hip_h = (G[:, 23, 1] + G[:, 24, 1]) / 2 - floor
        G = G - ((G[:, 23] + G[:, 24]) / 2)[:, None]            # origin between the hips
        clips.append({"name": name, "G": G, "F": limb_dirs(G), "lift": lift, "bpm": bpm, "turn": turn,
                      "hip_h": hip_h})
    L = (spec or {}).get("beats")
    score = None
    if not L:
        L, score = cycle_beats([c["F"] for c in clips])
    n = L * SPB
    # line the clips up on the first one (the music's downbeat should agree; allow any shift within a cycle)
    ref = np.median(fold(clips[0]["F"], L), axis=0)
    for c in clips:
        best, bs = -2, 0
        for s in range(n):
            v = sim(np.median(fold(c["F"], L, s), axis=0), ref).mean()
            if v > best:
                best, bs = v, s
        c["shift"] = bs if bs <= n // 2 else bs - n
    reps = np.concatenate([fold(c["G"], L, c["shift"]) for c in clips])
    lifts = np.concatenate([fold(c["lift"][:, None, None], L, c["shift"]) for c in clips])[..., 0, 0]
    P = np.median(reps, axis=0)
    lf = np.median(lifts, axis=0)
    P = fourier_smooth(P, 5 * L)
    lf = np.clip(fourier_smooth(lf, 3 * L), 0, None)
    lf[lf < 0.03] = 0
    # consistency: how well each clip's own average matches the overall loop
    D = limb_dirs(P)
    cons = [float(sim(np.median(fold(c["F"], L, c["shift"]), axis=0), D).mean()) for c in clips]
    # output: 12 frames per beat; phase 0 on a downbeat (the clips start on one; shift moved it by `shift`)
    step = SPB // OUT_PER_BEAT
    P_out, lf_out = P[::step], lf[::step]
    motion = 1 - np.linalg.norm(limb_dirs(P_out).mean(axis=0), axis=-1)
    # intensity: how far the hands, feet and hips travel per beat (metres), and the jump height
    key = [15, 16, 27, 28, 0]
    travel = np.linalg.norm(np.diff(np.concatenate([P, P[:1]]), axis=0)[:, key], axis=-1).sum(axis=0) / L
    hip_mid = np.median([np.percentile(c["hip_h"], 5) for c in clips])
    return {
        "beats": int(L), "frames": P_out, "lift": lf_out, "motion": motion, "consistency": cons,
        "cycle_scores": score, "bpms": sorted({round(c["bpm"]) for c in clips}), "shifts": [c["shift"] for c in clips],
        "travel_per_beat": {"hands": float(travel[:2].mean()), "feet": float(travel[2:4].mean()), "head": float(travel[4])},
        "low_hip": float(hip_mid), "max_lift": float(lf.max()), "clips": [c["name"] for c in clips],
    }


def group_paths(kp_dir):
    groups = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(kp_dir, "*_sBM_*.pkl"))):
        g, _, _, _, _, ch = os.path.basename(p)[:-4].split("_")
        groups[(g[1:], ch)].append(p)
    return groups


def draw_rows(path, rows, title):
    """One row of stick figures (front view, 12 per cycle) per move."""
    import cv2
    cell, n = 110, 12
    img = np.full((len(rows) * (cell + 18) + 26, cell * n + 260, 3), 255, np.uint8)
    cv2.putText(img, title, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
    bones = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
             (24, 26), (26, 28), (27, 31), (28, 32), (0, 11), (0, 12)]
    for r, (label, info) in enumerate(rows):
        P, lf = info["frames"], info["lift"]
        y0 = 26 + r * (cell + 18)
        for k in range(n):
            i = int(k * len(P) / n)
            f = P[i]
            ox, oy = k * cell + cell // 2, y0 + cell // 2 + 6
            s = 52
            for a, b in bones:
                col = (0, 0, 220) if (a % 2 == 1 and a > 10) else (220, 80, 0)
                cv2.line(img, (int(ox - f[a, 0] * s), int(oy - (f[a, 1] + lf[i]) * s)),
                         (int(ox - f[b, 0] * s), int(oy - (f[b, 1] + lf[i]) * s)), col, 2)
        txt = [label, f"{info['beats']} beats  cons {np.mean(info['consistency']):.2f}",
               f"hands {info['travel_per_beat']['hands']:.2f} feet {info['travel_per_beat']['feet']:.2f} m/beat",
               f"hip {info['low_hip']:.2f} m  jump {info['max_lift']:.2f}"]
        for j, t in enumerate(txt):
            cv2.putText(img, t, (cell * n + 6, y0 + 22 + 18 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
    cv2.imwrite(path, img)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--kp", required=True, help="AIST++ keypoints3d folder")
    ap.add_argument("--survey", action="store_true", help="build all 100 basic moves and print/draw a summary")
    ap.add_argument("--spec", help="JSON list of moves to build")
    ap.add_argument("--out")
    ap.add_argument("--sheet")
    args = ap.parse_args()
    groups = group_paths(args.kp)
    if args.survey:
        table = []
        by_genre = defaultdict(list)
        for (g, ch), paths in sorted(groups.items()):
            info = build(paths)
            tp = info["travel_per_beat"]
            table.append({"id": f"{g}_{ch}", "genre": GENRES[g], "beats": info["beats"],
                          "consistency": round(float(np.mean(info["consistency"])), 3), "hands": round(tp["hands"], 3),
                          "feet": round(tp["feet"], 3), "head": round(tp["head"], 3), "low_hip": round(info["low_hip"], 2),
                          "jump": round(info["max_lift"], 3), "bpms": info["bpms"], "shifts": info["shifts"],
                          "cycle_scores": {k: round(v, 3) for k, v in (info["cycle_scores"] or {}).items()}})
            print(json.dumps(table[-1]))
            by_genre[g].append((f"{g} {ch}", info))
        if args.sheet:
            os.makedirs(args.sheet, exist_ok=True)
            for g, rows in by_genre.items():
                draw_rows(os.path.join(args.sheet, f"aist_{g}.png"), rows, f"AIST++ basic moves: {GENRES[g]}")
        if args.out:
            json.dump(table, open(args.out, "w"), indent=1)
        return 0
    spec = json.load(open(args.spec, encoding="utf-8"))
    moves = []
    rows = []
    for m in spec["moves"]:
        g, ch = m["aist"].split("_")
        info = build(groups[(g, ch)], m)
        P, lf = info["frames"], info["lift"]
        if m.get("mirror"):
            P = P[:, SWAP] * np.array([-1, 1, 1])
        if m.get("phase"):                        # start the loop this many beats later (pick the first count)
            k = int(round(m["phase"] * OUT_PER_BEAT))
            P, lf = np.roll(P, -k, axis=0), np.roll(lf, -k)
        motion = 1 - np.linalg.norm(limb_dirs(P).mean(axis=0), axis=-1)
        moves.append({
            "id": m["id"], "label": m["label"], "beats": info["beats"], "natural_bpm": m.get("bpm", 100),
            "source": "aist", "aist": {"genre": GENRES[g], "move": f"g{g} {ch}", "clips": info["clips"],
                                       "consistency": round(float(np.mean(info["consistency"])), 3)},
            "cycles": len(info["clips"]) * (16 // info["beats"]), "regularity": round(float(np.mean(info["consistency"])), 3),
            "cues": m.get("cues", ""), "impact": m.get("impact", "medium"),
            "tier": m.get("tier", 3), "style": m.get("style", "hiphop"), "cats": m.get("cats", ["street"]),
            "ref": m.get("ref", f"AIST++ ({GENRES[g]} basic dance, real dancers; CC BY 4.0)"),
            "limb_motion": [round(float(v), 3) for v in motion], "vis": [1.0] * 33,
            "lift": [round(float(v), 3) for v in lf], "frames": np.round(P, 3).tolist(),
        })
        rows.append((m["id"], dict(info, frames=P, lift=lf)))
        print(f"{m['id']:22s} {GENRES[g]:15s} {ch}  beats {info['beats']}  consistency {np.mean(info['consistency']):.3f}"
              f"  hands {info['travel_per_beat']['hands']:.2f}  feet {info['travel_per_beat']['feet']:.2f} m/beat")
    if args.sheet:
        os.makedirs(args.sheet, exist_ok=True)
        draw_rows(os.path.join(args.sheet, "aist_selected.png"), rows, "AIST++ moves used in the game")
    json.dump({"moves": moves}, open(args.out, "w"), separators=(",", ":"))
    print(f"{len(moves)} moves -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
