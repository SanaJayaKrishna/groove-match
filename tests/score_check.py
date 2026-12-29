"""
Is the game's scoring fair on real MediaPipe poses? (Python copy of web/game/score.js.)

Plays raw video frames (tracks from tools/extract_poses.py) as the "player" against a move loop (web/game/moves.json)
as the "guide", the way the game does: every player pose is compared with the guide over EARLY_S..LATE_S around its
time and the best match counts; every 2 beats give one judgement. The player's own rhythm is followed (each of
their repetitions is mapped onto one guide cycle), as if they danced on the beat.

    python tests/score_check.py /src/cardio5min.npz /src/jumpingjacks_sandburg.npz web/game/moves.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import build_moves as bm  # noqa: E402

LIMBS = [(11, 13, 1.0), (13, 15, 0.8), (12, 14, 1.0), (14, 16, 0.8), (23, 25, 0.9), (25, 27, 0.7), (24, 26, 0.9),
         (26, 28, 0.7), (11, 12, 0.35), (23, 24, 0.25), ("torso", "torso", 0.5)]
Z_WEIGHT, TOL, RANGE, EARLY_S, LATE_S = 0.6, 15, 50, 0.35, 0.12
FLOOR, MOTION_FULL, DEV_FULL = 0.25, 0.1, 40     # as web/game/score.js
NEUTRAL = np.array([[0, -1, 0]] * 8 + [[-1, 0, 0], [-1, 0, 0], [0, 1, 0]], float)
LEVELS = [("PERFECT", 0.80, 100), ("GREAT", 0.68, 70), ("GOOD", 0.52, 40), ("OK", 0.34, 15), ("MISS", -1, 0)]


def dirs(P):
    out = []
    for a, b, _ in LIMBS:
        d = (P[11] + P[12] - P[23] - P[24]) / 2 if a == "torso" else P[b] - P[a]
        d = d * np.array([1, 1, Z_WEIGHT])
        out.append(d / (np.linalg.norm(d) or 1))
    return np.array(out)


def weights(move):
    lm = move["limb_motion"]
    mot = list(lm[:10]) + [max(lm[8], lm[9])]           # the torso moves with the shoulder and hip lines
    D = np.array([dirs(np.array(f)) for f in move["frames"]])
    dev = np.degrees(np.arccos(np.clip(np.sum(D * NEUTRAL[None], axis=-1), -1, 1))).mean(axis=0)
    return np.array([w * (FLOOR + (1 - FLOOR) * min(1, max(mot[i] / MOTION_FULL, dev[i] / DEV_FULL)))
                     for i, (_, _, w) in enumerate(LIMBS)])


def match_many(pd, gd, w, pv):
    cos = np.clip(np.sum(pd * gd, axis=-1), -1, 1)
    sc = np.clip(1 - (np.degrees(np.arccos(cos)) - TOL) / RANGE, 0, 1)
    ww = w[None] * np.where(pv >= 0.5, 1, 0.25)
    return np.sum(ww * sc, axis=1) / np.sum(ww, axis=1)


def spread(D, w):
    m = D.mean(axis=0)
    m /= np.maximum(np.linalg.norm(m, axis=-1, keepdims=True), 1e-9)
    ang = np.degrees(np.arccos(np.clip(np.sum(D * m[None], axis=-1), -1, 1))).mean(axis=0)
    return float(np.sum(w * ang) / np.sum(w))


def match(dp, dg, w, pv):
    return float(match_many(dp[None], dg[None], w, pv[None])[0])


def judge(best):
    best = np.sort(best)[int(len(best) * 0.2):]
    v = float(np.mean(best)) if len(best) else 0
    return next(l for l in LEVELS if v >= l[1]), v


def guide_pose(move, phase):
    F = np.array(move["frames"])
    n = len(F)
    f = (phase % 1) * n
    i = int(f) % n
    a = f - int(f)
    return F[i] * (1 - a) + F[(i + 1) % n] * a


def play(track, start, end, move, bpm=128, label="", static=False):
    t, image, world = track["t"], track["image"], track["world"]
    meta = json.loads(str(track["meta"]))
    ok, _ = bm.select_frames(t, image, world, start, end, (meta["width"], meta["height"]))
    Pv = bm.to_viewer(np.nan_to_num(world))
    Pv = bm.rot_y(Pv, bm.facing_turn(Pv[ok]))
    vis = np.nan_to_num(image[:, :, 3])
    fps = 1 / np.median(np.diff(t))
    spb = 60 / bpm
    cyc_s = move["beats"] * spb
    w = weights(move)
    idx = np.where(ok)[0]
    if static:                                   # one held pose for the whole time
        idx = idx[:1].repeat(int(20 * fps))
        phases = np.arange(len(idx)) / fps / cyc_s
    else:
        F = bm.limb_dirs(Pv)
        T, _, _, _ = bm.period_frames(F, ok, fps, 0.45, 3.6)
        cycles, _, _ = bm.find_cycles(F, ok, T)
        phase_of = np.full(len(t), np.nan)
        for p, L, _ in cycles:
            a, b = int(np.ceil(p)), int(np.floor(p + L))
            phase_of[a:b + 1] = (np.arange(a, b + 1) - p) / L
        idx = idx[~np.isnan(phase_of[idx])]
        # which guide phase lines up with the player's cycle start: the best constant offset
        offs = np.linspace(0, 1, 48, endpoint=False)
        sub = idx[::5]
        score = [np.mean([match(dirs(Pv[i]), dirs(guide_pose(move, phase_of[i] + o)), w, vis[i][[a if a != "torso" else 11 for a, _, _ in LIMBS]])
                          for i in sub]) for o in offs]
        off = offs[int(np.argmax(score))]
        # the player's repetitions span the guide cycle, at the song's tempo (as if on the beat)
        phases = phase_of[idx] + off
    # cumulative song time in cycles (cycle number + phase), so windows of 2 beats can be cut
    cum = np.zeros(len(idx))
    turns = 0
    for k in range(1, len(idx)):
        if phases[k] - phases[k - 1] < -0.5:
            turns += 1
        cum[k] = phases[k] + turns
    cum -= cum[0]
    song_beat = cum * move["beats"]
    win = np.floor(song_beat / 2).astype(int)
    G = 480                                       # guide directions on a fine grid of phases
    gdirs = np.array([dirs(guide_pose(move, g / G)) for g in range(G)])
    pdirs = np.array([dirs(Pv[i]) for i in idx])
    pvis = np.array([[min(vis[i][a], vis[i][b]) if a != "torso" else min(vis[i][[11, 12, 23, 24]]) for a, b, _ in LIMBS] for i in idx])
    lags = np.arange(-EARLY_S, LATE_S + 1e-6, 0.05)
    levels, accs, vals = {}, [], []
    for k in np.unique(win):
        sel = np.where(win == k)[0]
        best_v, best_gi = -1, None
        for dt in lags:
            gi = np.round(((phases[sel] + dt / cyc_s) % 1) * G).astype(int) % G
            m = np.sort(match_many(pdirs[sel], gdirs[gi], w, pvis[sel]))[int(len(sel) * 0.2):]
            if float(np.mean(m)) > best_v:
                best_v, best_gi = float(np.mean(m)), gi
        gs, ps = spread(gdirs[best_gi], w), spread(pdirs[sel], w)
        if gs > 8 and ps < 0.35 * gs:                     # the guide moves, the player does not
            best_v = min(best_v, 0.42)
        lv = next(l for l in LEVELS if best_v >= l[1])
        levels[lv[0]] = levels.get(lv[0], 0) + 1
        accs.append(lv[2] / 100)
        vals.append(best_v)
    best = np.array(vals)
    acc = float(np.mean(accs))
    print(f"{label:52s} window match median {np.median(best):.2f} (10% {np.percentile(best, 10):.2f})  "
          f"accuracy {100 * acc:5.1f}%  {levels}")
    return acc


def main():
    cardio, sandburg = np.load(sys.argv[1]), np.load(sys.argv[2])
    moves = {m["id"]: m for m in json.load(open(sys.argv[3], encoding="utf-8"))["moves"]}
    print("same move, same video (the loop vs. the raw repetitions it was made from):")
    play(cardio, 18, 62, moves["jacks"], label="  cardio jacks raw  vs  jacks")
    play(cardio, 74, 118, moves["cross_jacks"], label="  cardio crossover raw  vs  cross_jacks")
    play(cardio, 128, 184, moves["boxing_squat"], label="  cardio boxing squat raw  vs  boxing_squat")
    play(cardio, 202, 236, moves["skier_jacks"], label="  cardio skier raw  vs  skier_jacks")
    print("same move, another person and camera:")
    play(sandburg, 1, 38.5, moves["jacks"], label="  Sandburg jacks raw  vs  jacks (cardio instructor)")
    play(cardio, 18, 62, moves["jacks_paul"], label="  cardio jacks raw  vs  jacks_paul (Sandburg)")
    print("wrong move:")
    play(cardio, 74, 118, moves["jacks"], label="  cardio crossover raw  vs  jacks")
    play(cardio, 128, 184, moves["jacks"], label="  cardio boxing squat raw  vs  jacks")
    play(cardio, 18, 62, moves["skier_jacks"], label="  cardio jacks raw  vs  skier_jacks")
    play(cardio, 18, 62, moves["boxing_squat"], label="  cardio jacks raw  vs  boxing_squat")
    print("standing still:")
    play(cardio, 12, 17.5, moves["jacks"], label="  standing  vs  jacks", static=True)
    play(cardio, 12, 17.5, moves["cross_jacks"], label="  standing  vs  cross_jacks", static=True)
    play(cardio, 12, 17.5, moves["boxing_squat"], label="  standing (hands at the chest)  vs  boxing_squat", static=True)
    play(cardio, 18, 62, moves["boxing_squat"], label="  jumping jacks  vs  boxing_squat")


if __name__ == "__main__":
    main()
