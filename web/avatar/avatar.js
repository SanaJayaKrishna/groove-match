// Avatar view for the avatar POC (phase 2).
//
// Drives a rigged avatar from MediaPipe pose landmarks, in the browser, with three.js (the retargeting is in
// puppet.js, the surroundings in scenes.js). Two sources:
//   camera: ONE camera's landmarks (/events/<camera>): MediaPipe's own 3D estimate, depth guessed
//   3d:     the pose triangulated from all calibrated cameras (/events3d): world metres, y up, floor at 0;
//           the avatar also walks where the person walks and leaves the floor when they jump
// Landmarks arrive from the pose server about 30 a second (one camera: a WebSocket, posefeed.js; 3D: Server-Sent
// Events); the camera video comes from the server's video port (8523), so the page port stays free. MediaPipe's world landmarks
// (metres, origin between the hips) give the 3D directions; with one camera their depth is an estimate, so turning
// towards or away from the camera is the least accurate part.
//
// Views: "overlay" draws the avatar over the camera video (scaled and placed with the 2D landmarks),
// "avatar" shows the avatar alone in a scene (orbit with the mouse), "side" shows both next to each other.
// Scenes (cfg.scene): an id from scenes.js or "none"; cfg.sceneCycle > 0 changes the scene every that many seconds.

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { Puppet, OneEuro, HEAD_HEIGHT } from "./puppet.js";
import { Stage, SCENES, blobShadow } from "./scenes.js";
import { openPoseFeed, videoBase } from "./posefeed.js";

export { loadAvatar, findBones, standUp } from "./puppet.js";

const V3 = THREE.Vector3;

function el(tag, cls) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  return e;
}

export async function start(cfg) {
  window.__avatarStarted = true;
  const is3d = cfg.source === "3d";
  const S = window.__avatar = { state: "loading", avatar: cfg.file, camera: cfg.camera + 1, mode: cfg.mode,
    source: is3d ? "3d" : "camera", events: 0, updates: 0, updates_per_s: 0, people: 0, bones: 0, missing: [],
    error: "", scene: null, scenes_shown: [] };
  const msg = document.getElementById("msg");
  const root = document.getElementById("root");
  const say = (t) => { msg.textContent = t; };

  // ---------------------------------------------------------------- page layout
  const mode = cfg.mode;
  let imgW = 640, imgH = 480;
  let videoStage = null;
  if (mode !== "avatar") {
    videoStage = el("div", "stage");
    const img = el("img");
    img.alt = "camera video";
    img.src = `${videoBase(cfg.base)}/stream/${cfg.camera}${cfg.skeleton ? "" : "?raw=1"}`;
    img.onload = () => {
      if (img.naturalWidth && (img.naturalWidth !== imgW || img.naturalHeight !== imgH)) {
        imgW = img.naturalWidth; imgH = img.naturalHeight; layout();
      }
    };
    videoStage.appendChild(img);
    root.appendChild(videoStage);
  }
  const canvas = el("canvas");
  let avatarStage = videoStage;
  let fader = null;
  if (mode === "overlay") {
    videoStage.appendChild(canvas);
  } else {
    avatarStage = el("div", "stage");
    avatarStage.appendChild(canvas);
    fader = el("div");                                   // quick fade between scenes
    fader.style.cssText = "position:absolute;inset:0;background:#000;opacity:0;pointer-events:none;transition:opacity .35s";
    avatarStage.appendChild(fader);
    root.appendChild(avatarStage);
    if (cfg.mirror) canvas.style.transform = "scaleX(-1)";
  }

  const renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true });
  renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
  renderer.setClearColor(0x000000, 0);
  const scene = new THREE.Scene();
  // overlay: orthographic camera in image pixels (x right, y up, origin at the image's top-left corner)
  const ortho = new THREE.OrthographicCamera(0, imgW, 0, -imgH, -5000, 5000);
  ortho.position.set(0, 0, 1000);
  const persp = new THREE.PerspectiveCamera(30, 4 / 3, 0.02, 300);

  function layout() {
    const W = root.clientWidth, H = root.clientHeight, n = mode === "side" ? 2 : 1, gap = 10;
    let w = (W - gap * (n - 1)) / n, h = w * imgH / imgW;
    if (h > H) { h = H; w = h * imgW / imgH; }
    for (const s of root.querySelectorAll(".stage")) { s.style.width = `${w}px`; s.style.height = `${h}px`; }
    renderer.setSize(w, h, false);
    ortho.left = 0; ortho.right = imgW; ortho.top = 0; ortho.bottom = -imgH;
    ortho.updateProjectionMatrix();
    persp.aspect = w / h;
    persp.updateProjectionMatrix();
  }
  new ResizeObserver(layout).observe(root);
  layout();

  // ---------------------------------------------------------------- avatar
  say("Loading the avatar…");
  let stage = null;
  if (mode === "overlay") {                             // lights only; the video is the background
    scene.add(new THREE.HemisphereLight(0xffffff, 0x556070, 2.4));
    const sun = new THREE.DirectionalLight(0xffffff, 2.0);
    sun.position.set(0.6, 1.5, 2.0);
    scene.add(sun);
  }
  const puppet = await Puppet.load(cfg, { scene, renderer, say, headHeight: HEAD_HEIGHT });
  Object.assign(S, { kind: puppet.kind, constraints: puppet.constraints.length, missing: puppet.missing,
    bones: puppet.bones, scale: puppet.scale, costume: !!puppet.costume });
  const rig = puppet.rig;
  const { floorY, height, restHip } = puppet;

  if (mode !== "overlay") {                             // avatar alone: a scene, orbit camera
    stage = new Stage(scene, renderer, { floorY });
    const ids = SCENES.map((s) => s.id);
    let sceneIdx = Math.max(0, ids.indexOf(cfg.scene));
    const show = (id) => { stage.set(id); S.scene = id; S.scenes_shown.push(id); };
    show(cfg.scene && (ids.includes(cfg.scene) || cfg.scene === "none") ? cfg.scene : "none");
    if (!stage.current) {                               // plain look keeps the old grid
      const grid = new THREE.GridHelper(is3d ? 8 : height * 4, 16, 0x3a4250, 0x262c36);
      grid.position.y = floorY;
      scene.add(grid);
    } else {
      const shadow = blobShadow(0.5);
      shadow.position.y = floorY + 0.004;
      scene.add(shadow);
      puppet.shadow = shadow;
    }
    if (cfg.sceneCycle > 0 && stage.current) {
      setInterval(() => {
        sceneIdx = (sceneIdx + 1) % ids.length;
        fader.style.opacity = "1";
        setTimeout(() => { show(ids[sceneIdx]); fader.style.opacity = "0"; }, 380);
      }, cfg.sceneCycle * 1000);
    }
    const target = is3d ? new V3(0, floorY + height * 0.5, 0) : new V3(restHip.x, floorY + height * 0.55, restHip.z);
    if (is3d) persp.position.set(0, floorY + 2.0, 5.5);   // from the side of camera 1 (world z points to it)
    else persp.position.set(target.x, target.y + height * 0.05, target.z + height * 2.6);
    const controls = new OrbitControls(persp, canvas);
    controls.target.copy(target);
    controls.update();
  }

  // ---------------------------------------------------------------- landmarks from the pose server
  const fWorld = Array.from({ length: 99 }, () => new OneEuro());
  const fImage = Array.from({ length: 66 }, () => new OneEuro());
  const minCutoff = 4.0 + (0.3 - 4.0) * cfg.smoothing;   // smoothing 0: responsive ... 1: very smooth
  let latest = null;
  const onData = (data) => {
    latest = JSON.parse(data);
    S.events += 1;
    if (latest.w && (latest.w !== imgW || latest.h !== imgH) && mode !== "avatar") {
      imgW = latest.w; imgH = latest.h; layout();
    }
  };
  if (is3d) {
    const events = new EventSource(`${cfg.base}/events3d`);
    events.onmessage = (ev) => onData(ev.data);
    events.onerror = () => { S.error = "no connection to the pose events"; };
  } else {
    S.feed = openPoseFeed(cfg.base, cfg.camera, onData);
  }

  S.state = "running";
  const label = is3d ? `${cfg.avatarLabel} · 3D` : `${cfg.avatarLabel} · camera ${cfg.camera + 1}`;
  const minConf = Math.min(cfg.vis, 0.3);           // 3D: a joint seen well by one camera is still placed well
  let seenFrame = null, lastPose = 0, posed = false, counted = 0, tCount = performance.now();
  function tick() {
    requestAnimationFrame(tick);
    const now = performance.now() / 1000;
    const d = latest;
    // new result? The server's own counter (seq); the camera's frame_id can be the same on every frame
    const id = d ? (d.seq ?? d.frame_id) : null;
    if (d && id !== seenFrame && is3d) {
      seenFrame = id;
      S.people = d.person ? 1 : 0;
      if (d.person && d.joints && d.joints.length === 33) {
        const P = [], vis = [];
        for (let i = 0; i < 33; i++) {
          const j = d.joints[i];
          P.push(new V3(fWorld[3 * i].filter(j[0], now, minCutoff, 0.6), fWorld[3 * i + 1].filter(j[1], now, minCutoff, 0.6),
                        fWorld[3 * i + 2].filter(j[2], now, minCutoff, 0.6)));
          vis.push(j[3] >= minConf ? 1 : 0);
        }
        puppet.applyPose(P, vis, cfg.vis);
        puppet.placeWorld(P, d.joints.map((j) => j[3]));
        rig.visible = true;
        lastPose = now;
        posed = true;
        counted += 1;
        S.updates += 1;
        S.cams = d.cams;
      }
    } else if (d && id !== seenFrame) {
      seenFrame = id;
      S.people = d.poses ? d.poses.length : 0;
      const p = d.poses && d.poses[0];
      if (p && p.world && p.world.length === 33) {
        const P = [], uv = [], vis = [];
        for (let i = 0; i < 33; i++) {
          const w = p.world[i], im = p.image[i];
          // MediaPipe world (x right, y down, z away from the camera) -> three.js (x right, y up, z towards it)
          P.push(new V3(fWorld[3 * i].filter(w[0], now, minCutoff, 0.6),
                        -fWorld[3 * i + 1].filter(w[1], now, minCutoff, 0.6),
                        -fWorld[3 * i + 2].filter(w[2], now, minCutoff, 0.6)));
          uv.push([fImage[2 * i].filter(im[0], now, minCutoff, 0.3), fImage[2 * i + 1].filter(im[1], now, minCutoff, 0.3)]);
          vis.push(im[3]);
        }
        puppet.applyPose(P, vis, cfg.vis);
        if (mode === "overlay") puppet.placeOverlay(P, uv, imgW, imgH);
        else puppet.placeFloor();
        rig.visible = true;
        lastPose = now;
        posed = true;
        counted += 1;
        S.updates += 1;
      }
    }
    if (now - lastPose > 0.7) {                     // nobody in view
      if (mode === "overlay") rig.visible = false;
      else if (posed) {                             // back to the rest pose, once (also on slow devices)
        puppet.rest();
        puppet.placeFloor();
        posed = false;
      }
    }
    if (puppet.shadow) {
      const h = puppet.hipMid();
      puppet.shadow.position.x = h.x;
      puppet.shadow.position.z = h.z;
    }
    if (performance.now() - tCount >= 1000) {
      S.updates_per_s = counted;
      say(now - lastPose > 0.7 ? `${label} · no person in view` : `${label} · ${counted} pose updates/s`);
      counted = 0;
      tCount = performance.now();
    }
    puppet.update(now);
    if (stage) stage.update(now, (now * 2) % 1, 0.15);   // a slow ambient pulse (no music on this page)
    renderer.render(scene, mode === "overlay" ? ortho : persp);
  }
  say(`${label} · waiting for poses…`);
  tick();
}
