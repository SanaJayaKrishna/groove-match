"""The dance guide's timeline: the step library (the game's hooks.json) and the round the game page is playing.

The page sends the steps ({id, start, len} in song beats) and its tempo map in the pose server's clock ({b, t, spb}:
song beat b falls at server time t, spb seconds per beat from there on). The stage runs on the same machine as the
pose server, so time.time() is that clock: beat(now + lead) gives the beat to draw, lead = how much later the video
reaches the player.
"""
import math

import numpy as np


class Guide:
    def __init__(self, lib):
        self.moves = {}
        for m in lib.get("moves", []):
            self.moves[m["id"]] = {"frames": np.asarray(m["frames"], float), "lift": np.asarray(m["lift"], float),
                                   "beats": m["beats"], "tier": m.get("tier", 1)}
        self.idle_id = next(iter(self.moves)) if self.moves else None
        self.hooks = []
        self.segs = []
        self.loop = None

    def set_round(self, hooks, segs, loop=None):
        self.hooks = [h for h in (hooks or []) if h.get("id") in self.moves]
        self.segs = sorted(segs or [], key=lambda s: s["b"])
        self.loop = loop

    def beat(self, s):
        if not self.segs:
            return s * 104 / 60
        seg = self.segs[0]
        for x in self.segs:
            if x["t"] <= s:
                seg = x
            else:
                break
        b = seg["b"] + (s - seg["t"]) / seg["spb"]
        if self.loop:
            b = b % self.loop
        return b

    def move_pose(self, mid, phase):
        m = self.moves[mid]
        F, L = m["frames"], m["lift"]
        n = len(F)
        f = (phase % 1.0) * n
        i = int(math.floor(f)) % n
        a = f - math.floor(f)
        j = (i + 1) % n
        return F[i] * (1 - a) + F[j] * a, float(L[i] * (1 - a) + L[j] * a)

    def hook_at(self, b):
        for h in self.hooks:
            if b < h["start"] + h["len"]:
                return h
        return self.hooks[-1] if self.hooks else None

    def pose(self, b):
        """(33, 3) landmarks (game axes = stage axes) and the lift, at song beat b."""
        if not self.hooks:
            if self.idle_id is None:
                return None, 0.0
            return self.move_pose(self.idle_id, b / self.moves[self.idle_id]["beats"])
        if b < 0:
            P, _ = self.move_pose(self.hooks[0]["id"], 0.0)
            return P, 0.025 * abs(math.sin(math.pi * b))
        h = self.hook_at(b)
        m = self.moves[h["id"]]
        P, lift = self.move_pose(h["id"], max(0.0, b - h["start"]) / m["beats"])
        left = h["start"] + h["len"] - b
        k = self.hooks.index(h)
        if 0 < left < 0.4 and k + 1 < len(self.hooks):
            Pn, ln = self.move_pose(self.hooks[k + 1]["id"], 0.0)
            t = 1 - left / 0.4
            P = P + (Pn - P) * t
            lift = lift + (ln - lift) * t
        return P, lift
