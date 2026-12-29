"""
Players of the dance game: accounts, round results, the leaderboard, and a video of every round.

Stored in <data>/players/players.json (one file, written atomically) and <data>/players/videos/<player>/: per round
<round>.webm (the camera), <round>.pose.webm (the camera with the estimated pose drawn on it), both written here
while the round runs, and <round>.avatar.webm (the avatar view, recorded and uploaded by the game page).
A player is a name (trimmed, case-insensitive: "Sana" and "sana" are the same player; the first spelling is kept).

Scoring rule for the account: a round with accuracy below 40 % is credited 90 % of its score (10 % deducted);
at 40 % or more the full score. The leaderboard ranks players by their total credited points.

Routes (pose_server.py; the GET ones and these POSTs also on the read-only ports, for the game page):
    GET  /game/players                     names, totals
    GET  /game/leaderboard[?n=10]          ranked players
    POST /game/result   {player, round_id, score, acc, grade, peak, secs, steps, cat}
                        -> {credited, deducted, before: [...], after: [...], rank_before, rank_after, player}
    POST /game/import   {player, rounds: [{score, acc, date, ts, cat, ...}], key}   one-time import (key: no repeats)
    POST /game/record   {action: "start", player, round_id} | {action: "stop", round_id}
    POST /game/upload?player=NAME&round_id=ID&kind=avatar   body: the WebM the page recorded (the avatar view)
    POST /game/video/delete {player, round_id[, kind]}      deletes the round's videos (or one kind); the score stays
    GET  /game/videos?player=NAME          that player's rounds with videos, newest first
    GET  /game/video/<player>/<file>.webm  a recording (HTTP Range supported, so the video can be seeked)
"""
import json
import os
import re
import threading
import time

import cv2
import numpy as np

PASS_ACC = 0.40          # below this accuracy, 10 % of the round's score is deducted
DEDUCT = 0.10
VIDEO_FPS = 15
VIDEO_MAX_S = 240
UPLOAD_MAX = 400 * 1024 * 1024
KINDS = {"original": "", "pose": ".pose", "avatar": ".avatar"}      # video kind -> file suffix before .webm
SOUND = ".audio"          # <round>.audio.webm: what the player heard (game music, clip songs, effects), from the page
# the body lines drawn on the pose video (MediaPipe's 33 points): torso, arms, legs, and the head as nose-to-ears
BODY = [(11, 12), (11, 23), (12, 24), (23, 24), (11, 13), (13, 15), (12, 14), (14, 16), (23, 25), (25, 27), (27, 31),
        (24, 26), (26, 28), (28, 32), (0, 7), (0, 8)]


def clean_name(name):
    name = re.sub(r"\s+", " ", str(name or "")).strip()[:24]
    if not name:
        raise ValueError("enter a player name")
    return name


def file_name(name):
    return re.sub(r"[^a-z0-9_-]+", "_", name.lower()).strip("_") or "player"


class Players:
    def __init__(self, data_dir, state, log, game_cam=lambda: 0):
        self.dir = os.path.join(data_dir, "players")
        self.vdir = os.path.join(self.dir, "videos")
        os.makedirs(self.vdir, exist_ok=True)
        self.path = os.path.join(self.dir, "players.json")
        self.state, self.log, self.game_cam = state, log, game_cam
        self.lock = threading.Lock()
        self.db = {"players": {}, "imports": []}
        if os.path.exists(self.path):
            try:
                with open(self.path, encoding="utf-8") as f:
                    self.db = json.load(f)
            except (OSError, ValueError) as e:
                log(f"players: could not read {self.path} ({e}); starting empty")
        self.db.setdefault("players", {})
        self.db.setdefault("imports", [])
        self.recordings = {}      # round_id -> Recorder
        for root, _, files in os.walk(self.vdir):       # pieces of recordings/uploads cut off by a restart
            for fn in files:
                if fn.endswith(".part") or fn.endswith(".part.webm"):
                    try:
                        os.remove(os.path.join(root, fn))
                    except OSError:
                        pass

    # ------------------------------------------------------------ storage
    def _save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.db, f, indent=1)
        os.replace(tmp, self.path)

    def _player(self, name, create=True):
        name = clean_name(name)
        key = name.lower()
        p = self.db["players"].get(key)
        if p is None and create:
            p = self.db["players"][key] = {"name": name, "created": time.time(), "rounds": [], "total": 0, "best": 0}
        return p

    @staticmethod
    def _totals(p):
        p["total"] = int(sum(r.get("credited", r.get("score", 0)) for r in p["rounds"]))
        p["best"] = int(max([r.get("score", 0) for r in p["rounds"]] or [0]))
        p["plays"] = len(p["rounds"])

    def board(self):
        rows = [{"name": p["name"], "total": p.get("total", 0), "best": p.get("best", 0), "plays": len(p["rounds"]),
                 "last": max([r.get("t", 0) for r in p["rounds"]] or [p.get("created", 0)])}
                for p in self.db["players"].values() if p["rounds"]]
        rows.sort(key=lambda r: (-r["total"], -r["best"], r["name"].lower()))
        for i, r in enumerate(rows):
            r["rank"] = i + 1
        return rows

    # ------------------------------------------------------------ API
    def players(self):
        with self.lock:
            return {"players": sorted(({"name": p["name"], "total": p.get("total", 0), "plays": len(p["rounds"])}
                                       for p in self.db["players"].values()), key=lambda x: x["name"].lower())}

    def leaderboard(self, n=10):
        with self.lock:
            return {"leaderboard": self.board()[:n], "rule": f"accuracy below {int(PASS_ACC * 100)} %: "
                                                              f"{int(DEDUCT * 100)} % of the score is deducted"}

    def result(self, body):
        score = max(0, int(body.get("score", 0)))
        acc = float(body.get("acc", 0.0))
        credited = score if acc >= PASS_ACC else int(round(score * (1 - DEDUCT)))
        with self.lock:
            before = self.board()
            p = self._player(body.get("player"))
            rid = str(body.get("round_id") or f"r{int(time.time() * 1000)}")
            if any(r.get("id") == rid for r in p["rounds"]):
                raise ValueError(f"round {rid} is already saved")
            rec = {"id": rid, "t": time.time(), "score": score, "credited": credited, "acc": round(acc, 3),
                   "grade": body.get("grade"), "peak": body.get("peak"), "secs": body.get("secs"), "cat": body.get("cat"),
                   "steps": body.get("steps"), "video": self._video_rel(p["name"], rid),
                   # the YouTube songs heard in the round, for playing them along with its videos:
                   # [{yt, title, at (s from the start of the recording), from (s into the video), until}]
                   "songs": body.get("songs") if isinstance(body.get("songs"), list) else None}
            p["rounds"].append(rec)
            self._totals(p)
            self._save()
            after = self.board()
        rb = next((r["rank"] for r in before if r["name"].lower() == p["name"].lower()), None)
        ra = next((r["rank"] for r in after if r["name"].lower() == p["name"].lower()), None)
        return {"credited": credited, "deducted": score - credited, "score": score, "acc": acc,
                "rule": {"pass_acc": PASS_ACC, "deduct": DEDUCT}, "before": before[:10], "after": after[:10],
                "rank_before": rb, "rank_after": ra, "player": {"name": p["name"], "total": p["total"],
                                                                 "best": p["best"], "plays": p["plays"]}}

    def import_rounds(self, body):
        key = str(body.get("key") or "")
        with self.lock:
            if key and key in self.db["imports"]:
                return {"ok": True, "imported": 0, "note": "already imported"}
            p = self._player(body.get("player") or "TEST")
            n = 0
            for i, r in enumerate(body.get("rounds") or []):
                score = max(0, int(r.get("score", 0)))
                acc = r.get("acc")
                credited = score if acc is None or float(acc) >= PASS_ACC else int(round(score * (1 - DEDUCT)))
                p["rounds"].append({"id": f"import-{key or 'x'}-{i}", "t": (r.get("ts") or time.time() * 1000) / 1000.0,
                                    "score": score, "credited": credited, "acc": acc, "cat": r.get("cat"),
                                    "stars": r.get("stars"), "peak": r.get("peak"), "imported": True})
                n += 1
            self._totals(p)
            if key:
                self.db["imports"].append(key)
            self._save()
        self.log(f"players: imported {n} rounds for {p['name']}")
        return {"ok": True, "imported": n, "player": p["name"]}

    # ------------------------------------------------------------ videos
    @staticmethod
    def _rid(rid):
        return re.sub(r"[^A-Za-z0-9_-]", "_", str(rid or ""))

    def _video_rel(self, name, rid, kind="original"):
        return f"/game/video/{file_name(name)}/{self._rid(rid)}{KINDS[kind]}.webm"

    def _videos_of(self, name, rid):
        """{kind: url} of the round's videos that exist."""
        out = {}
        for k in KINDS:
            rel = self._video_rel(name, rid, k)
            if os.path.exists(self.video_path(rel)):
                out[k] = rel
        return out

    def _sound_of(self, name, rid):
        rel = f"/game/video/{file_name(name)}/{self._rid(rid)}{SOUND}.webm"
        return rel if os.path.exists(self.video_path(rel)) else None

    def record(self, body):
        a = body.get("action")
        rid = self._rid(body.get("round_id"))
        if not rid:
            raise ValueError("round_id needed")
        if a == "start":
            name = clean_name(body.get("player"))
            d = os.path.join(self.vdir, file_name(name))
            os.makedirs(d, exist_ok=True)
            for other in list(self.recordings.values()):     # one recording at a time (one camera, one player)
                other.stop()
            rec = Recorder(self.state, self.game_cam(), os.path.join(d, rid), name, self.log)
            self.recordings = {rid: rec}
            rec.start()
            return {"ok": True, "video": self._video_rel(name, rid), "pose_video": self._video_rel(name, rid, "pose")}
        if a == "stop":
            rec = self.recordings.pop(rid, None)
            if rec:
                rec.stop()
                if body.get("discard"):                      # a round left before its end: no videos kept
                    for k in ("original", "pose"):
                        try:
                            os.remove(rec.base + KINDS[k] + ".webm")
                        except OSError:
                            pass
                    return {"ok": True, "discarded": True}
                return {"ok": True, "frames": rec.frames, "seconds": round(rec.frames / VIDEO_FPS, 1)}
            return {"ok": False, "note": "no such recording"}
        raise ValueError("action must be start or stop")

    def upload(self, query, rfile, length):
        """The avatar view of a round, recorded by the game page (MediaRecorder, WebM), for the player's library."""
        name = clean_name((query.get("player") or [""])[0])
        rid = self._rid((query.get("round_id") or [""])[0])
        kind = (query.get("kind") or ["avatar"])[0]
        if not rid or kind not in ("avatar", "audio"):
            raise ValueError("round_id and kind=avatar or kind=audio needed")
        if length <= 0 or length > UPLOAD_MAX:
            raise ValueError(f"upload size {length} bytes is not allowed (max {UPLOAD_MAX // 2**20} MB)")
        d = os.path.join(self.vdir, file_name(name))
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, rid + (SOUND if kind == "audio" else KINDS[kind]) + ".webm")
        left = length
        try:
            with open(path + ".part", "wb") as f:
                while left > 0:
                    chunk = rfile.read(min(left, 1 << 20))
                    if not chunk:
                        break
                    f.write(chunk)
                    left -= len(chunk)
        finally:
            if left > 0 and os.path.exists(path + ".part"):
                os.remove(path + ".part")
        if left > 0:
            raise ValueError("upload cut short")
        os.replace(path + ".part", path)
        self.log(f"players: {kind} video of {name} round {rid}: {length / 2**20:.1f} MB")
        rel = f"/game/video/{file_name(name)}/{rid}{SOUND}.webm" if kind == "audio" else self._video_rel(name, rid, kind)
        return {"ok": True, "video": rel, "bytes": length}

    def delete_video(self, body):
        """Delete a round's videos (all, or one kind). The round, its score and the leaderboard stay as they are."""
        kind = body.get("kind") or "all"
        if kind != "all" and kind not in KINDS:
            raise ValueError("kind must be all, original, pose or avatar")
        with self.lock:
            p = self._player(body.get("player"), create=False)
            if not p:
                raise ValueError("no such player")
            rid = self._rid(body.get("round_id"))
            removed = []
            for k in (KINDS if kind == "all" else [kind]):
                path = self.video_path(self._video_rel(p["name"], rid, k))
                if os.path.exists(path):
                    os.remove(path)
                    removed.append(k)
            if kind == "all" or not self._videos_of(p["name"], rid):   # no video left: its soundtrack goes too
                snd = self.video_path(f"/game/video/{file_name(p['name'])}/{rid}{SOUND}.webm")
                if os.path.exists(snd):
                    os.remove(snd)
            r = next((r for r in p["rounds"] if r.get("id") == rid), None)
            if r is not None and removed:
                r.setdefault("videos_deleted", []).extend(removed)
                r["videos_deleted_t"] = time.time()
                self._save()
        self.log(f"players: deleted {removed or 'no'} video(s) of {p['name']} round {rid}")
        return {"ok": True, "removed": removed, "round_kept": r is not None}

    def videos(self, name):
        p = self._player(name, create=False)
        if not p:
            return {"videos": []}
        out = []
        for r in sorted(p["rounds"], key=lambda r: -r.get("t", 0)):
            if r.get("imported"):
                continue
            vids = self._videos_of(p["name"], r["id"])
            if vids:
                out.append({"round_id": r["id"], "t": r["t"], "score": r["score"], "credited": r.get("credited"),
                            "acc": r.get("acc"), "grade": r.get("grade"), "cat": r.get("cat"), "secs": r.get("secs"),
                            "peak": r.get("peak"), "steps": r.get("steps"), "video": vids.get("original") or
                            next(iter(vids.values())), "videos": vids, "songs": r.get("songs"),
                            "sound": self._sound_of(p["name"], r["id"])})
        return {"player": p["name"], "videos": out}

    def video_path(self, rel):
        parts = [x for x in rel.split("/") if x]
        if len(parts) != 4 or parts[:2] != ["game", "video"] or not parts[3].endswith(".webm"):
            raise ValueError("bad video path")
        path = os.path.realpath(os.path.join(self.vdir, parts[2], parts[3]))
        if not path.startswith(os.path.realpath(self.vdir) + os.sep):
            raise ValueError("bad video path")
        return path


def draw_pose(img, pose):
    """The estimated pose on a picture: lines (left side cyan, right side pink, torso yellow) and joint dots."""
    h, w = img.shape[:2]
    pts = pose.get("image") or []
    if len(pts) < 33:
        return
    P = [(int(p[0] * w), int(p[1] * h), p[3] if len(p) > 3 else 1.0) for p in pts]
    for a, b in BODY:
        if P[a][2] < 0.35 or P[b][2] < 0.35:
            continue
        col = (60, 225, 255) if (a, b) in ((11, 12), (11, 23), (12, 24), (23, 24), (0, 7), (0, 8)) else \
            (255, 230, 70) if a % 2 == 1 else (210, 90, 255)            # BGR: yellow torso, cyan left, pink right
        cv2.line(img, P[a][:2], P[b][:2], (0, 0, 0), 6, cv2.LINE_AA)
        cv2.line(img, P[a][:2], P[b][:2], col, 3, cv2.LINE_AA)
    for i in (0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28):
        if P[i][2] >= 0.35:
            cv2.circle(img, P[i][:2], 5, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, P[i][:2], 5, (0, 0, 0), 1, cv2.LINE_AA)


class Recorder(threading.Thread):
    """The game camera to two VP8 WebMs (640 px wide, 15 frames/s), from start() until stop() (max 4 min): <base>.webm,
    the picture as it is, and <base>.pose.webm, the same picture with the estimated pose drawn on it. Takes the
    newest frame the pose engine finished with its result (the two match), decodes it at half size (cheap), stamps
    the player's name and the time, and writes both."""

    def __init__(self, state, cam, base, name, log):
        super().__init__(daemon=True, name="recorder")
        self.state, self.cam, self.base, self.name, self.log = state, cam, base, name, log
        self.stop_evt = threading.Event()
        self.frames = 0

    def stop(self):
        self.stop_evt.set()
        self.join(timeout=5)

    def _stamp(self, img, label):
        cv2.putText(img, label, (10, img.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, label, (10, img.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    def run(self):
        slot = self.state.slot(self.cam, create=False)
        writers, seen, t0 = None, None, time.time()
        next_t = t0
        label = f"{self.name}  {time.strftime('%d %b %Y %H:%M', time.localtime(t0))}"
        paths = [self.base + ".webm", self.base + ".pose.webm"]
        img = posed = None
        try:
            while not self.stop_evt.is_set() and time.time() - t0 < VIDEO_MAX_S:
                now = time.time()
                if now < next_t:
                    time.sleep(min(0.02, next_t - now))
                    continue
                next_t += 1.0 / VIDEO_FPS
                if slot is None:
                    slot = self.state.slot(self.cam, create=False)
                    continue
                with slot.lock:
                    jpeg, result, seq = slot.raw, slot.result, slot.result_seq
                    if jpeg is None and slot.frame is not None:      # no picture with the result: the camera frame
                        jpeg, seq = slot.frame[0], (slot.frame_seq, slot.result_seq)
                if jpeg is None:
                    continue
                if seq == seen and writers is not None:              # no new frame: repeat the last (keeps the timing)
                    writers[0].write(img)
                    writers[1].write(posed)
                    self.frames += 1
                    continue
                seen = seq
                img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
                if img is None:
                    continue
                if img.shape[1] != 640:
                    img = cv2.resize(img, (640, round(img.shape[0] * 640 / img.shape[1])), interpolation=cv2.INTER_AREA)
                posed = img.copy()
                for pose in (result or {}).get("poses", [])[:1]:
                    draw_pose(posed, pose)
                self._stamp(img, label)
                self._stamp(posed, label)
                if writers is None:
                    writers = [cv2.VideoWriter(p + ".part.webm", cv2.VideoWriter_fourcc(*"VP80"), VIDEO_FPS,
                                               (img.shape[1], img.shape[0])) for p in paths]
                    if not all(w.isOpened() for w in writers):
                        self.log(f"recorder: cannot write {self.base}.webm")
                        return
                writers[0].write(img)
                writers[1].write(posed)
                self.frames += 1
        finally:
            if writers is not None:
                for w, p in zip(writers, paths):
                    w.release()
                    if self.frames:
                        os.replace(p + ".part.webm", p)
                self.log(f"recorder: {self.frames} frames ({self.frames / VIDEO_FPS:.0f} s) -> {self.base}[.pose].webm")
