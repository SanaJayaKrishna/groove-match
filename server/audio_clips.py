"""
Audio clips for the dance game's steps: a song (or part of one) per step, played instead of the game's own music.

Put the files in <data>/audio/steps/ (in the container: /app/data/audio/steps/, on the data volume), one per step, named by the step's
id, for example  naatu_naatu.mp3  or  "naatu_naatu - Naatu Naatu (RRR).mp3"  (the part after " - " is shown as the
song's title). The step's label works too ("Naatu naatu.mp3"). Formats: mp3, m4a/aac, ogg/opus, wav, flac, webm.
README.txt in that folder lists every step id; it is written when the server starts.

Optional, in the same folder, clips.json with details per step (all fields optional):
    {"naatu_naatu": {"title": "Naatu Naatu", "artist": "Rahul Sipligunj, Kaala Bhairava",
                     "bpm": 149, "start": 12.4}}
  bpm    the song's tempo (the guide then dances the step at this tempo; without it the page measures the tempo)
  start  where in the file to start, in seconds (skip an intro; without it the page starts at the first strong beat)

Routes (pose_server.py, also on the read-only ports):
    GET /game/audio             {"dir", "count", "steps", "clips": {step_id: {url, file, title, artist, bpm, start}}}
    GET /game/audio/<file>      the file (HTTP Range supported)

YouTube songs (v2.0): web/game/songs.json has a song per step (the official upload: video id, tempo, the time of a
downbeat at the hook); changes made on the Song sync page (web/game/songs.html) are kept in <data>/audio/songs.json
and win over the defaults. A local clip (above) wins over both.
    GET  /game/songs            {"songs": {step_id: {yt, title, artist, channel, bpm, beat, ...}}, "changed": [ids]}
    POST /game/songs            {id, yt, bpm, beat, title, artist}  or  {id, off: true}  or  {id, reset: true}
"""
import json
import os
import re
import time
from urllib.parse import quote

TYPES = {".mp3": "audio/mpeg", ".m4a": "audio/mp4", ".aac": "audio/aac", ".ogg": "audio/ogg", ".opus": "audio/ogg",
         ".wav": "audio/wav", ".flac": "audio/flac", ".webm": "audio/webm"}


def norm(text):
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")


class Clips:
    def __init__(self, data_dir, hooks_json, log):
        self.dir = os.path.join(data_dir, "audio", "steps")
        self.log = log
        os.makedirs(self.dir, exist_ok=True)
        self.steps = []
        try:
            with open(hooks_json, encoding="utf-8") as f:
                lib = json.load(f)
            self.steps = [(m["id"], m.get("label", m["id"]), m.get("natural_bpm"), m.get("tier"))
                          for m in lib.get("moves", [])]
        except (OSError, ValueError, KeyError) as e:
            log(f"audio clips: cannot read the step list ({e})")
        self.by_name = {}
        for sid, label, _, _ in self.steps:
            self.by_name[norm(sid)] = sid
            self.by_name.setdefault(norm(label), sid)
        self._readme()
        self.cache = (0.0, None)

    def _readme(self):
        lines = ["Audio clips for the dance game: one file per step, named by the step id below.",
                 "Example: naatu_naatu.mp3   or   naatu_naatu - Naatu Naatu (RRR).mp3   (after ' - ': the song title)",
                 "Formats: " + ", ".join(sorted(TYPES)) + ".  Optional clips.json: see server/audio_clips.py.",
                 "The game picks the files up at the next round (no restart). Steps without a clip use the game's music.",
                 "", f"{'step id':<20} {'tier':<5} {'tempo':<10} name"]
        for sid, label, bpm, tier in self.steps:
            lines.append(f"{sid:<20} {tier or '':<5} {str(bpm or '') + ' BPM':<10} {label}")
        try:
            with open(os.path.join(self.dir, "README.txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
        except OSError as e:
            self.log(f"audio clips: cannot write README.txt ({e})")

    def _step_of(self, stem):
        head = stem.split(" - ")[0]
        return self.by_name.get(norm(head)) or self.by_name.get(norm(stem))

    def list(self):
        if time.time() - self.cache[0] < 2.0 and self.cache[1] is not None:
            return self.cache[1]
        meta = {}
        try:
            with open(os.path.join(self.dir, "clips.json"), encoding="utf-8") as f:
                meta = json.load(f)
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as e:
            self.log(f"audio clips: clips.json not read ({e})")
        clips, unknown = {}, []
        for fn in sorted(os.listdir(self.dir)):
            stem, ext = os.path.splitext(fn)
            if ext.lower() not in TYPES or fn.startswith("."):
                continue
            sid = self._step_of(stem)
            if not sid:
                unknown.append(fn)
                continue
            m = meta.get(sid) or {}
            title = m.get("title") or (stem.split(" - ", 1)[1].strip() if " - " in stem else None)
            clips[sid] = {"url": "/game/audio/" + quote(fn), "file": fn, "title": title, "artist": m.get("artist"),
                          "bpm": m.get("bpm"), "start": m.get("start"),
                          "bytes": os.path.getsize(os.path.join(self.dir, fn))}
        out = {"dir": self.dir, "count": len(clips), "steps": len(self.steps), "clips": clips, "unknown": unknown}
        self.cache = (time.time(), out)
        return out

    # ------------------------------------------------------------ YouTube songs
    def _overrides_path(self):
        return os.path.join(os.path.dirname(self.dir), "songs.json")

    def _overrides(self):
        try:
            with open(self._overrides_path(), encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as e:
            self.log(f"songs: {self._overrides_path()} not read ({e})")
            return {}

    def songs(self, defaults_json):
        try:
            with open(defaults_json, encoding="utf-8") as f:
                base = json.load(f).get("songs", {})
        except (OSError, ValueError) as e:
            self.log(f"songs: {defaults_json} not read ({e})")
            base = {}
        over = self._overrides()
        out = {k: dict(v) for k, v in base.items()}
        for k, v in over.items():
            if v.get("off"):
                out.pop(k, None)
            elif v.get("yt") != out.get(k, {}).get("yt"):     # another video: none of the default's details
                out[k] = {**v, "changed": True}
            else:
                out[k] = {**out.get(k, {}), **v, "changed": True}
        return {"songs": out, "changed": sorted(over)}

    def save_song(self, body):
        sid = str(body.get("id") or "")
        if sid not in {s[0] for s in self.steps}:
            raise ValueError(f"unknown step {sid!r}")
        over = self._overrides()
        if body.get("reset"):
            over.pop(sid, None)
        elif body.get("off"):
            over[sid] = {"off": True}
        else:
            yt = str(body.get("yt") or "")
            if not re.fullmatch(r"[A-Za-z0-9_-]{11}", yt):
                raise ValueError("yt must be an 11-character YouTube video id")
            bpm, beat = float(body.get("bpm") or 0), float(body.get("beat") or 0)
            if not (40 <= bpm <= 240) or beat < 0:
                raise ValueError("bpm must be 40-240 and beat (seconds) >= 0")
            over[sid] = {"yt": yt, "bpm": round(bpm, 3), "beat": round(beat, 3), "t": time.time(),
                         **{k: str(body[k])[:120] for k in ("title", "artist", "channel") if body.get(k)}}
        tmp = self._overrides_path() + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(over, f, indent=1)
        os.replace(tmp, self._overrides_path())
        self.log(f"songs: {sid} {'reset' if body.get('reset') else 'off' if body.get('off') else over[sid]}")
        return {"ok": True, "id": sid}

    def path(self, name):
        path = os.path.realpath(os.path.join(self.dir, name))
        ext = os.path.splitext(path)[1].lower()
        if not path.startswith(os.path.realpath(self.dir) + os.sep) or ext not in TYPES:
            raise ValueError("bad audio path")
        return path, TYPES[ext]
