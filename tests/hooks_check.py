"""
Is the scoring fair for the dance steps (web/game/hooks.json)? Python copy of web/game/score.js, as tests/score_check.py.

1. Street steps (AIST++): leave one dancer out. The guide loop is built from the other two dancers' clips; the held-out
   dancer's real motion (4 clips of 16 beats at 4 tempos) is the player. This is "the same step danced by someone
   else", with all their own timing and style.
2. Wrong step: a held-out dancer of one street step against the guide of other steps.
3. Standing still against every step (hand-made and street), by tier.

    python tests/hooks_check.py --kp /src/aist/keypoints3d --spec tools/aist_spec.json --hooks web/game/hooks.json
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
sys.path.insert(0, HERE)
import aist_moves as am  # noqa: E402
import author_moves as au  # noqa: E402
from score_check import dirs, weights, match_many, spread, LEVELS, EARLY_S, LATE_S  # noqa: E402

PV = np.ones(11)                       # keypoints from 9 cameras: every part counts as seen


def as_move(info, beats):
    from build_moves import limb_dirs
    P = info["frames"]
    motion = 1 - np.linalg.norm(limb_dirs(P).mean(axis=0), axis=-1)
    return {"frames": P.tolist(), "beats": beats, "limb_motion": motion.tolist()}


def guide_grid(move, G=480):
    F = np.array(move["frames"])
    n = len(F)
    out = []
    for g in range(G):
        f = g / G * n
        i = int(f) % n
        a = f - int(f)
        out.append(dirs(F[i] * (1 - a) + F[(i + 1) % n] * a))
    return np.array(out)


def score_player(P_grid_list, bpms, move, static=None):
    """P_grid_list: clips on the beat grid (16 beats x am.SPB); returns accuracy and level counts."""
    w = weights(move)
    beats = move["beats"]
    G = 480
    gd = guide_grid(move, G)
    clips = []
    for P, bpm in zip(P_grid_list, bpms):
        pd = np.array([dirs(p) for p in (P if static is None else [static] * len(P))])
        clips.append((pd, bpm))
    # the best constant phase offset (the player follows the guide on screen)
    offs = np.arange(0, beats * am.SPB, 2) / am.SPB
    best_off, best_s = 0, -1
    for o in offs:
        s = 0
        for pd, _ in clips:
            ph = ((np.arange(len(pd)) / am.SPB + o) / beats) % 1
            s += match_many(pd[::4], gd[(ph[::4] * G).astype(int) % G], w, np.tile(PV, (len(pd[::4]), 1))).mean()
        if s > best_s:
            best_s, best_off = s, o
    accs, levels = [], defaultdict(int)
    for pd, bpm in clips:
        spb = 60 / bpm
        n = len(pd)
        beat = np.arange(n) / am.SPB
        for k in range(int(beat[-1] // 2) + 1):
            sel = np.where((beat >= 2 * k) & (beat < 2 * k + 2))[0][::3]       # ~8 poses per beat, like a camera
            if len(sel) < 4:
                continue
            best_v, best_gi = -1, None
            for dt in np.arange(-EARLY_S, LATE_S + 1e-6, 0.05):
                ph = ((beat[sel] + best_off + dt / spb) / beats) % 1
                gi = (ph * G).astype(int) % G
                m = np.sort(match_many(pd[sel], gd[gi], w, np.tile(PV, (len(sel), 1))))[int(len(sel) * 0.2):]
                if m.mean() > best_v:
                    best_v, best_gi = float(m.mean()), gi
            if spread(gd[best_gi], w) > 8 and spread(pd[sel], w) < 0.35 * spread(gd[best_gi], w):
                best_v = min(best_v, 0.42)
            lv = next(l for l in LEVELS if best_v >= l[1])
            levels[lv[0]] += 1
            accs.append(lv[2] / 100)
    return float(np.mean(accs)), dict(levels)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--kp", required=True)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--hooks", required=True)
    args = ap.parse_args()
    spec = json.load(open(args.spec, encoding="utf-8"))["moves"]
    hooks = {m["id"]: m for m in json.load(open(args.hooks, encoding="utf-8"))["moves"]}
    groups = am.group_paths(args.kp)
    stand = au.solve(dict(au.DEFAULTS))
    stand = stand - (stand[23] + stand[24]) / 2
    print("1. same street step, a dancer the guide was not built from (leave one dancer out):")
    held = {}
    same = []
    for m in spec:
        g, ch = m["aist"].split("_")
        paths = groups[(g, ch)]
        dancers = sorted({os.path.basename(p).split("_")[3] for p in paths})
        res = []
        for d in dancers:
            train = [p for p in paths if f"_{d}_" not in p]
            test = [p for p in paths if f"_{d}_" in p]
            info = am.build(train, {"beats": hooks[m["id"]]["beats"]})
            mv = as_move(info, info["beats"])
            grids, bpms = [], []
            for p in test:
                P, _, _ = am.load_clip(p)
                Gd = am.to_grid(P)
                grids.append(Gd - ((Gd[:, 23] + Gd[:, 24]) / 2)[:, None])
                bpms.append(16 * 60 / (len(P) / 60))
            held.setdefault(m["id"], []).append((grids, bpms))
            acc, lv = score_player(grids, bpms, mv)
            res.append(acc)
        same.append(np.mean(res))
        print(f"   {m['id']:18s} tier {m['tier']}  " + "  ".join(f"{100 * a:5.1f}%" for a in res) + f"   mean {100 * np.mean(res):5.1f}%")
    print(f"   all street steps: mean {100 * np.mean(same):.1f}%, worst {100 * np.min(same):.1f}%")
    print("2. wrong step (a real dancer of one street step against other steps' guides):")
    ids = [m["id"] for m in spec]
    wrong = []
    rng = np.random.default_rng(1)
    for a in ids:
        others = rng.choice([b for b in ids if b != a], 3, replace=False)
        grids, bpms = held[a][0]
        row = []
        for b in others:
            acc, _ = score_player(grids, bpms, hooks[b])
            row.append((b, acc))
            wrong.append(acc)
        print(f"   {a:18s} vs " + ", ".join(f"{b} {100 * x:4.1f}%" for b, x in row))
    print(f"   wrong steps: mean {100 * np.mean(wrong):.1f}%, 90th percentile {100 * np.percentile(wrong, 90):.1f}%")
    print("3. standing still against every step:")
    by_tier = defaultdict(list)
    for mid, mv in sorted(hooks.items(), key=lambda kv: kv[1]["tier"]):
        acc, lv = score_player([np.zeros((16 * am.SPB, 33, 3))], [100], mv, static=stand)
        by_tier[mv["tier"]].append((mid, acc))
    for t, rows in sorted(by_tier.items()):
        print(f"   tier {t}: mean {100 * np.mean([a for _, a in rows]):4.1f}%  highest: " +
              ", ".join(f"{m} {100 * a:.0f}%" for m, a in sorted(rows, key=lambda r: -r[1])[:3]))


if __name__ == "__main__":
    main()
