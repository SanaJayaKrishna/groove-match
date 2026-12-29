// Live 3D view of the multi-camera rig: floor, the calibrated cameras, and the triangulated skeleton.
// Data from the pose server's read-only port (same origin as this page): /rig (calibration) and /events3d.
// ?preview=1 shows a solved but not yet saved calibration (/rig/preview) instead of the live pose.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const params = new URLSearchParams(location.search);
const PREVIEW = params.get("preview") === "1";
const BONES = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24], [23, 25], [25, 27],
  [24, 26], [26, 28], [27, 29], [29, 31], [27, 31], [28, 30], [30, 32], [28, 32], [0, 7], [0, 8], [15, 19], [16, 20]];
const SHOWN = [0, 7, 8, 11, 12, 13, 14, 15, 16, 19, 20, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32];
const S = window.__view3d = { state: "loading", events: 0, updates: 0, cameras: 0, error: "", preview: PREVIEW };
const hud = document.getElementById("hud");

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
document.body.appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x12161d);
scene.add(new THREE.HemisphereLight(0xffffff, 0x445066, 2.2));
const sun = new THREE.DirectionalLight(0xffffff, 1.6);
sun.position.set(2, 5, 3);
scene.add(sun);
const camera = new THREE.PerspectiveCamera(45, 1, 0.05, 100);
camera.position.set(3.5, 3.2, 6.0);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 0.9, 0);
controls.update();
const grid = new THREE.GridHelper(8, 16, 0x4a5466, 0x2a313d);
scene.add(grid);
const axes = new THREE.AxesHelper(0.5);
axes.position.y = 0.002;
scene.add(axes);

function resize() {
  const w = window.innerWidth, h = window.innerHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / Math.max(1, h);
  camera.updateProjectionMatrix();
}
window.addEventListener("resize", resize);
resize();

function label(text, color = "#e8eaed") {
  const c = document.createElement("canvas");
  c.width = 256; c.height = 64;
  const g = c.getContext("2d");
  g.font = "bold 34px system-ui, sans-serif";
  g.fillStyle = color;
  g.textAlign = "center";
  g.textBaseline = "middle";
  g.shadowColor = "#000"; g.shadowBlur = 6;
  g.fillText(text, 128, 32);
  const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), depthTest: false }));
  sp.scale.set(0.5, 0.125, 1);
  return sp;
}

// ---------------------------------------------------------------- cameras
const camGroup = new THREE.Group();
scene.add(camGroup);
function drawCameras(cams) {
  camGroup.clear();
  for (const c of cams) {
    const R = c.R, C = new THREE.Vector3(...c.centre);
    const right = new THREE.Vector3(R[0][0], R[0][1], R[0][2]);
    const down = new THREE.Vector3(R[1][0], R[1][1], R[1][2]);
    const fwd = new THREE.Vector3(R[2][0], R[2][1], R[2][2]);
    // frustum from the pinhole part of the lens (the real image is wider: barrel distortion)
    const K = c.K || [[300, 0, 320], [0, 300, 240]], w = c.width || 640, h = c.height || 480, d = 0.35;
    const corner = (u, v) => C.clone().add(fwd.clone().multiplyScalar(d))
      .add(right.clone().multiplyScalar(d * (u - K[0][2]) / K[0][0]))
      .add(down.clone().multiplyScalar(d * (v - K[1][2]) / K[1][1]));
    const q = [corner(0, 0), corner(w, 0), corner(w, h), corner(0, h)];
    const pts = [C, q[0], C, q[1], C, q[2], C, q[3], q[0], q[1], q[1], q[2], q[2], q[3], q[3], q[0]];
    const geo = new THREE.BufferGeometry().setFromPoints(pts);
    camGroup.add(new THREE.LineSegments(geo, new THREE.LineBasicMaterial({ color: 0x6fb7ff })));
    const top = q[0].clone().add(q[1]).multiplyScalar(0.5);
    const tri = new THREE.BufferGeometry().setFromPoints([top.clone().sub(down.clone().multiplyScalar(0.06)), q[0], q[1]]);
    camGroup.add(new THREE.LineLoop(tri, new THREE.LineBasicMaterial({ color: 0x6fb7ff })));
    const body = new THREE.Mesh(new THREE.BoxGeometry(0.09, 0.07, 0.07), new THREE.MeshStandardMaterial({ color: 0x2b78c5 }));
    body.position.copy(C);
    body.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(right, down.clone().negate(), fwd.clone().negate()));
    camGroup.add(body);
    const lb = label(`Cam ${c.camera ?? (c.index ?? 0) + 1}`, "#9fd0ff");
    lb.position.copy(C).add(new THREE.Vector3(0, 0.16, 0));
    camGroup.add(lb);
    // where the camera stands on the floor
    const foot = new THREE.BufferGeometry().setFromPoints([C, new THREE.Vector3(C.x, 0, C.z)]);
    camGroup.add(new THREE.Line(foot, new THREE.LineDashedMaterial({ color: 0x3d5f80, dashSize: 0.05, gapSize: 0.05 })));
    camGroup.children[camGroup.children.length - 1].computeLineDistances();
  }
}

// ---------------------------------------------------------------- skeleton
function makeSkeleton(opacity = 1) {
  const g = new THREE.Group();
  const balls = [];
  const sphere = new THREE.SphereGeometry(0.025, 12, 8);
  for (let i = 0; i < 33; i++) {
    const m = new THREE.Mesh(sphere, new THREE.MeshStandardMaterial({ color: 0x4cd964, transparent: opacity < 1, opacity }));
    m.visible = SHOWN.includes(i);
    g.add(m);
    balls.push(m);
  }
  const lineGeo = new THREE.BufferGeometry();
  lineGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(BONES.length * 6), 3));
  lineGeo.setAttribute("color", new THREE.BufferAttribute(new Float32Array(BONES.length * 6), 3));
  const lines = new THREE.LineSegments(lineGeo, new THREE.LineBasicMaterial({ vertexColors: true, transparent: opacity < 1, opacity }));
  g.add(lines);
  scene.add(g);
  return { g, balls, lines };
}
const COLORS = { good: new THREE.Color(0x4cd964), one: new THREE.Color(0xffcc00), bad: new THREE.Color(0xff5a5a) };
function colorOf(c) { return c >= 0.7 ? COLORS.good : c >= 0.35 ? COLORS.one : COLORS.bad; }
function setSkeleton(sk, joints) {
  for (let i = 0; i < 33; i++) {
    const j = joints[i];
    sk.balls[i].position.set(j[0], j[1], j[2]);
    sk.balls[i].material.color.copy(colorOf(j[3]));
  }
  const pos = sk.lines.geometry.attributes.position, col = sk.lines.geometry.attributes.color;
  BONES.forEach(([a, b], k) => {
    const A = joints[a], B = joints[b], c = colorOf(Math.min(A[3], B[3]));
    pos.setXYZ(2 * k, A[0], A[1], A[2]); pos.setXYZ(2 * k + 1, B[0], B[1], B[2]);
    col.setXYZ(2 * k, c.r, c.g, c.b); col.setXYZ(2 * k + 1, c.r, c.g, c.b);
  });
  pos.needsUpdate = true; col.needsUpdate = true;
  sk.lines.geometry.computeBoundingSphere();
  sk.g.visible = true;
}

// trail of the hips on the floor (last ~6 s)
const TRAIL = 180;
const trailGeo = new THREE.BufferGeometry();
trailGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(TRAIL * 3), 3));
trailGeo.setDrawRange(0, 0);
scene.add(new THREE.Line(trailGeo, new THREE.LineBasicMaterial({ color: 0x8a6cff })));
const trail = [];

async function getJSON(path) {
  const r = await fetch(path, { cache: "no-store" });
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
  return r.json();
}

async function main() {
  if (PREVIEW) {
    const pv = await getJSON("../../rig/preview");
    drawCameras(pv.cameras.map((c, i) => ({ ...c, camera: i + 1 })));
    pv.skeletons.forEach((sk, i) => setSkeleton(makeSkeleton(0.85), sk));
    if (pv.hips && pv.hips.length) {
      const g = new THREE.BufferGeometry().setFromPoints(pv.hips.map((h) => new THREE.Vector3(h[0], 0.005, h[1])));
      scene.add(new THREE.Points(g, new THREE.PointsMaterial({ color: 0x8a6cff, size: 0.03 })));
    }
    S.cameras = pv.cameras.length;
    S.state = "preview";
    hud.innerHTML = `<b>Solved calibration (not saved yet)</b> · ${pv.cameras.length} cameras · ${pv.skeletons.length} moments of the walk · purple: where the hips went`;
    return;
  }
  const rig = await getJSON("../../rig");
  if (!rig.calibrated) {
    S.state = "not calibrated";
    hud.innerHTML = "<b>No room calibration yet.</b> Calibrate the lenses and the room on the 3D setup page first.";
    return;
  }
  drawCameras(rig.cameras);
  S.cameras = rig.cameras.length;
  const sk = makeSkeleton();
  sk.g.visible = false;
  let latest = null, seen = null, lastPose = 0, counted = 0, tCount = performance.now(), rate = 0;
  const es = new EventSource("../../events3d");
  es.onmessage = (ev) => { latest = JSON.parse(ev.data); S.events += 1; };
  es.onerror = () => { S.error = "no connection to /events3d"; };
  S.state = "running";
  function tick() {
    requestAnimationFrame(tick);
    const d = latest;
    if (d && d.seq !== seen) {
      seen = d.seq;
      if (d.person && d.joints) {
        setSkeleton(sk, d.joints);
        const hip = [(d.joints[23][0] + d.joints[24][0]) / 2, (d.joints[23][2] + d.joints[24][2]) / 2];
        trail.push(hip);
        if (trail.length > TRAIL) trail.shift();
        const p = trailGeo.attributes.position;
        trail.forEach((h, i) => p.setXYZ(i, h[0], 0.004, h[1]));
        p.needsUpdate = true;
        trailGeo.setDrawRange(0, trail.length);
        lastPose = performance.now();
        counted += 1;
        S.updates += 1;
      }
    }
    if (performance.now() - lastPose > 700) sk.g.visible = false;
    if (performance.now() - tCount >= 1000) {
      rate = counted; counted = 0; tCount = performance.now();
      if (!d) hud.innerHTML = `<b>${rig.cameras.length} calibrated cameras</b> · waiting for poses…`;
      else if (performance.now() - lastPose > 700) hud.innerHTML =
        `<b>No person seen by two cameras</b> · cameras streaming: ${d.n_cams ?? "?"}`;
      else {
        const ok = d.joints.filter((j) => j[3] >= 0.7).length;
        hud.innerHTML = `<b>${rate} poses/s</b> · latency ${Math.round(d.lat_ms)} ms · from cameras ${d.cams.join(", ")}` +
          ` · reprojection ${d.rms_px ?? "–"} px · ${ok}/33 joints seen by 2+ cameras` +
          (d.swaps ? ` · ${d.swaps} left/right fix${d.swaps > 1 ? "es" : ""}` : "");
      }
      S.rate = rate;
    }
    controls.update();
    renderer.render(scene, camera);
  }
  tick();
}

function loop() { requestAnimationFrame(loop); controls.update(); renderer.render(scene, camera); }
main().then(() => { if (S.state !== "running") loop(); }).catch((e) => {
  S.state = "error"; S.error = String(e);
  hud.textContent = "3D view failed: " + e.message;
  loop();
});
