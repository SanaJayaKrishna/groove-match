"""Groove Match stage: the Isaac Sim renderer of the dance game.

On start-up: a new Y-up stage with the concert stage, physics effects and the camera; the avatars (the guide = X Bot,
the player = the avatar the page asks for) are downloaded from the pose server and converted to USD once
(omni.kit.asset_converter, cached), or for the photoreal characters ("rtx:debra") referenced from the USD assets.
PhysX is stepped by this extension every frame with the timeline paused: a playing timeline made Kit re-evaluate the
whole stage every frame (render 36-39 fps; stepped by hand 43-48 fps, same physics). Every frame:
  - control messages from the game page (POST /state): round steps and tempo map, tier, combo energy, match, events
  - the player's avatar from the pose stream, smoothed, and interpolated between poses (the camera gives about 30
    a second, the stage draws more), half a pose interval behind; hands and feet drive kinematic spheres
  - the guide's pose at the beat the player will see when the video reaches them (stream_lead_s ahead)
  - the stage lights, LED wall and ring on the beat, coloured by the tier and the match
"""
import asyncio
import math
import os
import time
import traceback
import urllib.parse

import carb
import numpy as np
import omni.ext
import omni.kit.app
import omni.timeline
import omni.usd
from pxr import Gf, Sdf, UsdGeom, UsdShade

from .fx import PhysicsFX
from .guide import Guide
from .net import ControlServer, DevServer, PoseFeed, download, fetch_json
from .rig import OneEuro, SkelRig
from .sticks import Sticks
from .stage_builder import AUTO_VENUES, PODIUM_TOP, VENUES, ConcertStage, omni_pbr

VERSION = "0.3.0"
ASSETS = "/workspace/groove_assets"
# Photoreal characters (NVIDIA's Reallusion digital humans: skin with subsurface scattering, eyes, hair cards), used as
# USD directly (no conversion). The page asks for them as "rtx:<id>"; in the browser the game shows `fallback`.
CHARACTERS = {
    "debra": {"label": "Debra (photoreal)", "usd": f"{ASSETS}/Debra/Debra.usd", "fallback": "female_michelle.glb"},
    "worker": {"label": "Worker (photoreal)", "usd": f"{ASSETS}/Worker/Worker.usd", "fallback": "male_soldier.glb"},
}
S = "/exts/groove.stage"


def plausible(p):
    """A real dancer, not a false detection (a picture on a monitor, a poster): shoulders and hips clearly seen,
    shoulders above the hips, the torso within about 50 degrees of upright, and not tiny."""
    im = p["image"]
    if min(im[i][3] for i in (11, 12, 23, 24)) < 0.6:
        return False
    sx, sy = (im[11][0] + im[12][0]) / 2, (im[11][1] + im[12][1]) / 2
    hx, hy = (im[23][0] + im[24][0]) / 2, (im[23][1] + im[24][1]) / 2
    dy, dx = hy - sy, abs(hx - sx)
    return dy > 0 and dx < 1.2 * dy and math.hypot(dx, dy) > 0.06


class GrooveStageExtension(omni.ext.IExt):
    def on_startup(self, ext_id):
        st = carb.settings.get_settings()
        self.pose_base = st.get(f"{S}/pose_base") or "http://127.0.0.1:8522"
        self.cache = st.get(f"{S}/cache_dir") or "/tmp/groove_cache"
        self.lead = float(st.get(f"{S}/stream_lead_s") or 0.12)
        self.control_port = int(st.get(f"{S}/control_port") or 8640)
        self.dev_port = int(st.get(f"{S}/dev_port") or 0)
        os.makedirs(self.cache, exist_ok=True)
        self.errors = []
        self.ready = False
        self.state = {"phase": "menu", "layout": "ghost", "tier": 1, "energy": 0.15, "match": -1.0, "cam": 0,
                      "avatar": "robot_x_bot.glb", "venue": st.get(f"{S}/venue") or "auto"}
        self.p_prev = self.p_cur = None                 # (time, landmarks, visibility) of the last two poses
        self.phys_t = 0.0
        self.phys_last = None
        self.rigs = {}
        self.player_file = None
        self.frames = 0
        self.fps = 0.0
        self._fps_t = time.time()
        self.last_seq = None
        self.pose_t = 0.0
        self.poses = 0
        self.filters = [OneEuro() for _ in range(99)]
        self.control = None
        self.dev = None
        self.pose = None
        self.sub = None
        self.loading = None
        self.env = {"ext": self, "np": np, "omni": omni, "Gf": Gf, "UsdGeom": UsdGeom}
        asyncio.ensure_future(self._start())

    def on_shutdown(self):
        if self.sub:
            self.sub = None
        for s in (self.control, self.dev, self.pose):
            try:
                if s:
                    s.stop()
            except Exception:  # noqa: BLE001
                pass

    def log(self, msg):
        carb.log_warn(f"[groove] {msg}")

    def fail(self, where):
        tb = traceback.format_exc()
        self.errors = (self.errors + [f"{where}: {tb.strip().splitlines()[-1]}"])[-20:]
        carb.log_error(f"[groove] {where}\n{tb}")

    # ------------------------------------------------------------ start-up
    async def _start(self):
        app = omni.kit.app.get_app()
        try:
            for _ in range(5):
                await app.next_update_async()
            ctx = omni.usd.get_context()
            await ctx.new_stage_async()
            stage = ctx.get_stage()
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
            UsdGeom.SetStageMetersPerUnit(stage, 1.0)
            world = UsdGeom.Xform.Define(stage, "/World")
            stage.SetDefaultPrim(world.GetPrim())
            self.stage = stage
            self.concert = ConcertStage(stage)
            self.fx = PhysicsFX(stage)
            self.m_ghost, self.s_ghost = omni_pbr(stage, "/World/Looks/Ghost", color=(0.3, 0.9, 1.0), rough=0.3,
                                                  emissive=(0.45, 0.92, 1.0), intensity=900, opacity=0.42)
            st = carb.settings.get_settings()
            for k, v in (("/rtx/raytracing/fractionalCutoutOpacity", True), ("/rtx/translucency/enabled", True),
                         ("/rtx/reflections/enabled", True), ("/rtx/indirectDiffuse/enabled", True),
                         ("/rtx/post/aa/op", 3), ("/rtx/post/dlss/execMode", 2),   # DLSS Quality (the GPU has room)
                         ("/rtx/fog/enabled", True), ("/rtx/fog/fogColor", [0.02, 0.015, 0.04]),
                         ("/rtx/fog/fogColorIntensity", 1.0), ("/rtx/fog/fogStartDist", 6.0), ("/rtx/fog/fogEndDist", 30.0)):
                try:
                    st.set(k, v)
                except Exception:  # noqa: BLE001
                    pass
            await self._set_camera()
            self.control = ControlServer(self.control_port, self.status, self.snapshot_request)
            if self.dev_port:
                self.dev = DevServer(self.dev_port)
            self.pose = PoseFeed(self.pose_base)
            self.guide = Guide(fetch_json(f"{self.pose_base}/static/game/hooks.json?v={int(time.time())}"))
            self.sub = app.get_update_event_stream().create_subscription_to_pop(self._on_update, name="groove-stage")
            await self._load_avatar("guide", "robot_x_bot.glb", ghost=True)
            self.sticks = Sticks(stage)                 # stick lines along the guide's bones
            await self._load_avatar("player", self.state["avatar"])
            omni.timeline.get_timeline_interface().pause()     # PhysX is stepped by hand (see the module notes)
            from omni.physx import get_physx_interface    # (a plain "import omni.physx" here would shadow omni)
            self.physx = get_physx_interface()
            self.physx.start_simulation()
            self._venue()
            self.ready = True
            self.log(f"stage ready (control :{self.control_port}, dev :{self.dev_port})")
        except Exception:  # noqa: BLE001
            self.fail("start-up")

    async def _set_camera(self):
        try:
            from omni.kit.viewport.utility import get_active_viewport
            vp = get_active_viewport()
            if vp:
                vp.camera_path = self.concert.cam_path
                vp.resolution = (1920, 1080)
            st = carb.settings.get_settings()
            st.set("/persistent/app/viewport/Viewport/Viewport0/hud/visible", False)
            st.set("/persistent/app/viewport/Viewport/Viewport0/guide/grid/visible", False)   # no editor floor grid
            st.set("/app/viewport/defaults/fillViewport", True)
        except Exception:  # noqa: BLE001
            self.fail("camera")

    async def _convert(self, file):
        base = os.path.splitext(os.path.basename(file))[0]
        dst = os.path.join(self.cache, f"{base}.usd")
        if os.path.exists(dst):
            return dst
        src = os.path.join(self.cache, os.path.basename(file))
        if src.lower().endswith(".vrm"):                   # VRM is glTF binary: the converter knows it as .glb
            src = src[:-4] + ".vrm.glb"
        await asyncio.get_event_loop().run_in_executor(
            None, download, f"{self.pose_base}/static/avatars/{urllib.parse.quote(file)}", src)
        import omni.kit.asset_converter as ac
        c = ac.AssetConverterContext()
        c.ignore_animations = True
        c.ignore_camera = True
        c.ignore_light = True
        c.use_meter_as_world_unit = True
        c.embed_textures = True
        task = ac.get_instance().create_converter_task(src, dst, None, c)
        ok = await task.wait_until_finished()
        if not ok:
            raise RuntimeError(f"converting {file}: {task.get_status()} {task.get_error_message()}")
        return dst

    def _venue(self):
        v = self.state.get("venue", "auto")
        want = AUTO_VENUES.get(int(self.state.get("tier", 1)), "concert") if v == "auto" else v
        try:
            self.concert.set_venue(want)
        except Exception:  # noqa: BLE001
            self.fail(f"venue {want}")

    async def _load_avatar(self, name, file, ghost=False):
        try:
            zup = False
            if file.startswith("rtx:"):
                ch = CHARACTERS.get(file[4:])
                if not ch or not os.path.exists(ch["usd"]):
                    raise RuntimeError(f"photoreal character {file} is not installed in {ASSETS}")
                usd = ch["usd"]
                lay = Sdf.Layer.FindOrOpen(usd)
                zup = bool(lay) and str(lay.pseudoRoot.GetInfo("upAxis") if lay.pseudoRoot.HasInfo("upAxis") else "Y") == "Z"
            else:
                usd = await self._convert(file)
            path = f"/World/Avatars/{name}"
            old = self.rigs.pop(name, None)
            if self.stage.GetPrimAtPath(path):
                self.stage.RemovePrim(path)
            for _ in range(2):
                await omni.kit.app.get_app().next_update_async()
            UsdGeom.Xform.Define(self.stage, "/World/Avatars")
            UsdGeom.Xform.Define(self.stage, path)
            model = UsdGeom.Xform.Define(self.stage, f"{path}/Model")
            if zup:                                        # Z-up asset (centimetres are scaled by SkelRig's height fit)
                model.AddRotateXOp().Set(-90.0)
            model.GetPrim().GetReferences().AddReference(usd)
            rig = SkelRig(self.stage, path, floor_y=PODIUM_TOP)
            if ghost:
                api = UsdShade.MaterialBindingAPI.Apply(self.stage.GetPrimAtPath(f"{path}/Model"))
                api.Bind(self.m_ghost, bindingStrength=UsdShade.Tokens.strongerThanDescendants)
            self.rigs[name] = rig
            if name == "player":
                self.player_file = file
                rig.set_visible(False)
            self.log(f"avatar {name}: {file} ({len(rig.joints)} joints, scale {rig.scale:.3f}, missing {rig.missing})")
            del old
        except Exception:  # noqa: BLE001
            self.fail(f"avatar {name} ({file})")
            if name == "player" and file.startswith("rtx:"):
                fb = (CHARACTERS.get(file[4:]) or {}).get("fallback", "robot_x_bot.glb")
                self.log(f"photoreal {file} failed; the player is {fb}")
                await self._load_avatar("player", fb)
            elif name == "player" and file != "robot_x_bot.glb":   # this model cannot be rigged here: use X Bot
                self.log(f"avatar {file} cannot be used on the stage; the player is X Bot")
                await self._load_avatar("player", "robot_x_bot.glb")

    # ------------------------------------------------------------ status, snapshot (for tests)
    def status(self):
        try:
            from omni.kit.viewport.utility import get_active_viewport
            vfps = round(get_active_viewport().fps, 1)
        except Exception:  # noqa: BLE001
            vfps = None
        return {"service": "groove-stage", "version": VERSION, "ready": self.ready, "fps": round(self.fps, 1),
                "render_fps": vfps, "update_ms": round(getattr(self, "update_ms", 0.0), 2),
                "frame_ms": round(getattr(self, "frame_ms", 0.0), 2), "phys_ms": round(getattr(self, "phys_ms", 0.0), 2),
                "phase": self.state.get("phase"), "tier": self.state.get("tier"), "beat": round(getattr(self, "beat", 0.0), 2),
                "hooks": len(getattr(self, "guide", None).hooks) if getattr(self, "guide", None) else 0,
                "pose_connected": bool(self.pose and self.pose.connected), "poses": self.poses,
                "pose_age_s": round(time.time() - self.pose_t, 2) if self.pose_t else None,
                "avatars": {k: {"joints": len(r.joints), "missing": r.missing} for k, r in self.rigs.items()},
                "venue": getattr(self.concert, "venue", None) if hasattr(self, "concert") else None,
                "restreams": getattr(self, "restreams", 0), "restreaming": bool(getattr(self, "_restream", None)),
                "restream_skipped": getattr(self, "restream_skipped", 0), "avatar": self.state.get("avatar"),
                "player_shown": bool(getattr(self, "_seen", False)),
                "owner": self.control.owner if self.control else None,
                "venues": {k: v["label"] for k, v in VENUES.items()},
                "characters": {k: {"label": v["label"], "fallback": v["fallback"], "installed": os.path.exists(v["usd"])}
                               for k, v in CHARACTERS.items()},
                "player_file": self.player_file, "fx_fired": getattr(self, "fx", None) and self.fx.fired,
                "errors": self.errors[-8:], "time": time.time()}

    def snapshot_request(self):
        path = os.path.join(self.cache, f"snap_{int(time.time() * 1000)}.png")
        self._snap_path = path
        return path

    async def _snapshot(self, path):
        try:
            from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport
            cap = capture_viewport_to_file(get_active_viewport(), path)
            await cap.wait_for_result()
        except Exception:  # noqa: BLE001
            self.fail("snapshot")

    # ------------------------------------------------------------ control messages
    def _restream_step(self, now):
        """Restart WebRTC streaming (the stream server can stay busy after a viewer vanished), one step per frame, each
        call made directly in the update like a manual fix: webrtc off; 3 s later on; then the livestream app (which
        owns the ports) on again. The stage keeps rendering meanwhile. (From an asyncio task this stalled.)"""
        step, t0 = self._restream
        em = omni.kit.app.get_app().get_extension_manager()
        try:
            if step == 0:
                self.log("restarting the WebRTC stream")
                em.set_extension_enabled_immediate("omni.kit.livestream.webrtc", False)
                self._restream = (1, now)
            elif step == 1 and now - t0 > 3.0:
                em.set_extension_enabled_immediate("omni.kit.livestream.webrtc", True)
                self._restream = (2, now)
            elif step == 2 and now - t0 > 1.0:
                em.set_extension_enabled_immediate("omni.kit.livestream.app", True)
                self._restream = None
                self.restreams = getattr(self, "restreams", 0) + 1
                self.restream_t = now
        except Exception:  # noqa: BLE001
            self._restream = None
            self.fail("restream")

    def _apply_state(self, msg):
        if msg.get("_restream"):
            # at most one restart per 45 s: pages retrying at once must not keep the stream down (each restart drops
            # every viewer for about 5 s)
            if getattr(self, "_restream", None) or time.time() - getattr(self, "restream_t", 0.0) < 45.0:
                self.restream_skipped = getattr(self, "restream_skipped", 0) + 1
            else:
                self._restream = (0, time.time())
            return
        s = self.state
        for k in ("phase", "layout", "tier", "energy", "match", "combo", "cam"):
            if k in msg:
                s[k] = msg[k]
        if "hooks" in msg or "segs" in msg:
            self.guide.set_round(msg.get("hooks", self.guide.hooks), msg.get("segs", self.guide.segs), msg.get("loop"))
        if "cam" in msg and self.pose:
            self.pose.set_cam(int(msg["cam"]))
        if "tier" in msg:
            self.concert.set_tier(msg["tier"])
        if "venue" in msg:
            s["venue"] = str(msg["venue"])
        if "tier" in msg or "venue" in msg:
            self._venue()
        if msg.get("avatar") and msg["avatar"] != s.get("avatar") and self.ready:
            s["avatar"] = msg["avatar"]
            if msg["avatar"] == "none":                # no avatar (the page's split screen): only the guide, centred
                pl = self.rigs.get("player")
                if pl:
                    pl.set_visible(False)
                self._seen = False
            elif not self.loading or self.loading.done():
                self.loading = asyncio.ensure_future(self._load_avatar("player", msg["avatar"]))
        if msg.get("events"):
            self.phys_until = time.time() + 12.0
        for ev in msg.get("events", []):
            if ev == "perfect":
                self.concert.kick(0.6)
            elif ev in ("tierup", "star"):
                self.concert.kick(1.0)
                self.fx.confetti_burst(70, 1.0)
            elif ev == "fever":
                self.fx.confetti_burst(40, 0.9)
            elif ev == "results":
                self.concert.kick(1.0)
                self.fx.confetti_burst(160, 1.15)
                self.fx.balloon_drop(12)
            elif ev == "balloons":
                self.fx.balloon_drop(8)

    # ------------------------------------------------------------ every frame
    def _on_update(self, e):
        now = time.time()
        self.frames += 1
        if now - self._fps_t >= 1.0:
            self.fps = self.frames / (now - self._fps_t)
            self.frames, self._fps_t = 0, now
        try:
            if self.dev:
                self.dev.run_pending(self.env)
            if getattr(self, "_snap_path", None):
                p, self._snap_path = self._snap_path, None
                asyncio.ensure_future(self._snapshot(p))
            while self.control and not self.control.inbox.empty():
                self._apply_state(self.control.inbox.get_nowait())
            if getattr(self, "_restream", None):
                self._restream_step(now)
            if not self.ready:
                return
            t0 = time.perf_counter()
            with Sdf.ChangeBlock():                      # one change notice for all of this frame's writes
                self._frame(now)
            t1 = time.perf_counter()
            # PhysX by hand (the timeline stays paused), and only while something flies: for 12 s after a confetti burst
            # or a balloon drop. At rest the 220 pieces are parked or lying still; writing them back every frame cost
            # about 4 ms of the frame.
            if getattr(self, "physx", None) is not None and now < getattr(self, "phys_until", 0.0):
                dt = 1 / 60 if self.phys_last is None else min(1 / 30, max(1 / 240, now - self.phys_last))
                self.phys_last = now
                self.physx.update_simulation(dt, self.phys_t)
                # results to USD (a playing timeline does this itself): fast cache, USD, velocities, local space
                self.physx.update_transformations(False, True, False, False)
                self.phys_t += dt
            t2 = time.perf_counter()
            self.frame_ms = 1000 * (t1 - t0) if not hasattr(self, "frame_ms") else self.frame_ms * 0.95 + 50 * (t1 - t0)
            self.phys_ms = 1000 * (t2 - t1) if not hasattr(self, "phys_ms") else self.phys_ms * 0.95 + 50 * (t2 - t1)
            ms = 1000 * (time.perf_counter() - t0)
            self.update_ms = ms if not hasattr(self, "update_ms") else self.update_ms * 0.95 + ms * 0.05
        except Exception:  # noqa: BLE001
            if len(self.errors) < 200:
                self.fail("update")

    def _frame(self, now):
        if True:
            side = self.state.get("layout") == "side"
            gx, px = (0.62, -0.62) if side else (0.0, 0.0)
            # player
            pl = self.rigs.get("player")
            d = self.pose.latest.get() if self.pose else None
            if pl and d and d.get("seq") != self.last_seq:
                self.last_seq = d.get("seq")
                p = (d.get("poses") or [None])[0]
                if p and p.get("world") and len(p["world"]) == 33 and p.get("image") and plausible(p):
                    self.pose_t = now
                    self.poses += 1
                    W = np.array(p["world"], float) * np.array([1.0, -1.0, -1.0])
                    vis = [im[3] for im in p["image"]]
                    P = np.array([[self.filters[3 * i + c].filter(float(W[i, c]), now) for c in range(3)] for i in range(33)])
                    self.p_prev, self.p_cur = self.p_cur, (now, P, vis)
            if pl and self.p_cur is not None and now - self.p_cur[0] < 0.8 and self.state.get("avatar") != "none":
                # draw half a pose interval behind the newest pose, interpolating between the last two: smooth motion
                # at the stage's frame rate for about 15 ms of extra delay
                t1, P1, vis = self.p_cur
                if self.p_prev is not None and 0.0 < t1 - self.p_prev[0] < 0.25:
                    t0_, P0, _ = self.p_prev
                    dtp = t1 - t0_
                    f = min(1.0, max(0.0, (now - 0.5 * dtp - t0_) / dtp))
                    P = P0 + (P1 - P0) * f
                else:
                    P = P1
                pl.apply_pose(P, vis, 0.5)
                pl.place_floor(0.0, px, 0.0)
                self.fx.follow({k: pl.joint_stage(k) for k in ("LeftHand", "RightHand", "LeftFoot", "RightFoot")})
            if pl:
                seen = now - self.pose_t < 0.8 and self.state.get("avatar") != "none"
                if seen != getattr(self, "_seen", None):
                    pl.set_visible(seen)
                    self._seen = seen
                    if not seen:
                        self.fx.follow({})
            # guide
            g = self.rigs.get("guide")
            self.beat = self.guide.beat(now + self.lead)
            if g:
                P, lift = self.guide.pose(self.beat)
                if P is not None:
                    g.apply_pose(P, [1.0] * 33, 0.5)
                    g.place_floor(lift, gx, 0.0)
                    if getattr(self, "sticks", None):
                        self.sticks.update(g)
            # ghost colour from the match
            m = float(self.state.get("match", -1))
            col = (0.45, 0.92, 1.0) if m < 0 else (1.0, 0.88, 0.3) if m >= 0.8 else (0.45, 1.0, 0.6) if m >= 0.52 else (1.0, 0.5, 0.7)
            # lights and camera every frame; the emissive materials (wall, ring, beams, ghost) about 15 times a second
            self._tick = getattr(self, "_tick", 0) + 1
            mats = now - getattr(self, "_mat_t", 0) >= 1 / 15
            if mats:
                self._mat_t = now
                self.s_ghost.GetInput("emissive_color").Set(Gf.Vec3f(*col))
            if mats or self._tick % 2 == 0:              # lights and camera at half the frame rate (about 25-30 Hz)
                self.concert.update(now, self.beat, float(self.state.get("energy", 0.15)),
                                    m if self.state.get("phase") == "play" else -1.0, self.state.get("layout", "ghost"),
                                    materials=mats)
