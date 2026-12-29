// A rigged avatar driven by MediaPipe-style landmarks (shared by the avatar page and the dance game).
//
// Retargeting, every frame, starting from the avatar's rest pose (no particular rest pose is assumed):
//   1. hips:   rotate so the avatar's hip line and torso direction match the person's
//   2. spine:  rotate Spine, Spine1, Spine2 (a third each) so the shoulder line matches
//   3. head:   neck and head share the rotation that matches ears (left-right) and nose (forward)
//   4. limbs:  aim upper arm, forearm, hand, thigh, shin and foot along the person's segments (swing only)
// Limbs whose landmarks are not visible keep the rest pose.
//
// Landmarks P: 33 THREE.Vector3 in viewer axes (metres; x to the image's right, y up, z towards the camera), any
// origin. A person facing the camera has their left on +x; the avatar faces +z and does the same (like a video;
// mirror the canvas for a mirror view).
// Avatars: .glb (Draco allowed) or .fbx with Mixamo bone names, or .vrm (VRoid etc.) through its humanoid map.
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { DRACOLoader } from "three/addons/loaders/DRACOLoader.js";
import { FBXLoader } from "three/addons/loaders/FBXLoader.js";

const V3 = THREE.Vector3;
const Q = THREE.Quaternion;
const IDENTITY = new Q();
export const HEAD_HEIGHT = 1.55;     // every avatar is scaled so its head joint is this far (metres) above its feet

// aimed bone, bone at the end of the segment, landmark at the start, landmark (or midpoint of two) at the end
const LIMBS = [
  ["LeftArm", "LeftForeArm", 11, 13], ["LeftForeArm", "LeftHand", 13, 15], ["LeftHand", "LeftHandMiddle1", 15, [17, 19]],
  ["RightArm", "RightForeArm", 12, 14], ["RightForeArm", "RightHand", 14, 16], ["RightHand", "RightHandMiddle1", 16, [18, 20]],
  ["LeftUpLeg", "LeftLeg", 23, 25], ["LeftLeg", "LeftFoot", 25, 27], ["LeftFoot", "LeftToeBase", 27, 31],
  ["RightUpLeg", "RightLeg", 24, 26], ["RightLeg", "RightFoot", 26, 28], ["RightFoot", "RightToeBase", 28, 32],
];
const NEEDED = ["Hips", "Spine", "Spine1", "Spine2", "Neck", "Head", "LeftArm", "LeftForeArm", "LeftHand",
  "LeftHandMiddle1", "RightArm", "RightForeArm", "RightHand", "RightHandMiddle1", "LeftUpLeg", "LeftLeg",
  "LeftFoot", "LeftToeBase", "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase"];
const REQUIRED = ["Hips", "LeftArm", "RightArm", "LeftUpLeg", "RightUpLeg"];
const FEET = ["LeftToeBase", "RightToeBase", "LeftFoot", "RightFoot"];
const LOW = ["LeftToeBase", "RightToeBase", "LeftFoot", "RightFoot", "LeftLeg", "RightLeg"];
// VRM humanoid bone for each of the (Mixamo) names above
const VRM_NAMES = { Hips: "hips", Spine: "spine", Spine1: "chest", Spine2: "upperChest", Neck: "neck", Head: "head" };
for (const [side, s] of [["Left", "left"], ["Right", "right"]]) {
  Object.assign(VRM_NAMES, {
    [`${side}Arm`]: `${s}UpperArm`, [`${side}ForeArm`]: `${s}LowerArm`, [`${side}Hand`]: `${s}Hand`,
    [`${side}HandMiddle1`]: `${s}MiddleProximal`, [`${side}UpLeg`]: `${s}UpperLeg`, [`${side}Leg`]: `${s}LowerLeg`,
    [`${side}Foot`]: `${s}Foot`, [`${side}ToeBase`]: `${s}Toes`,
  });
}
const AXES = { PositiveX: [1, 0, 0], NegativeX: [-1, 0, 0], PositiveY: [0, 1, 0], NegativeY: [0, -1, 0],
  PositiveZ: [0, 0, 1], NegativeZ: [0, 0, -1], X: [1, 0, 0], Y: [0, 1, 0], Z: [0, 0, 1] };

// Load a .glb / .vrm (glTF, Draco allowed) or .fbx avatar. For VRM files also return the humanoid bones (by the
// names above) and the node constraints (helper bones that follow the body bones: twist, aim, robot arms).
export async function loadAvatar(cfg, say = () => {}) {
  const url = `${cfg.base}/static/avatars/${encodeURIComponent(cfg.file)}${cfg.version ? `?v=${cfg.version}` : ""}`;
  const progress = (e) => { if (e.total) say(`Loading the avatar… ${Math.round(100 * e.loaded / e.total)} %`); };
  if (/\.fbx$/i.test(cfg.file)) {
    return { model: await new FBXLoader().loadAsync(url, progress), human: null, constraints: [], kind: "fbx" };
  }
  const draco = new DRACOLoader().setDecoderPath(`${cfg.base}/static/vendor/three/addons/libs/draco/`);
  const gltf = await new GLTFLoader().setDRACOLoader(draco).loadAsync(url, progress);
  draco.dispose();
  const json = gltf.parser.json;
  const vrm = (json.extensions || {}).VRMC_vrm || (json.extensions || {}).VRM;
  if (!vrm || !vrm.humanoid || !vrm.humanoid.humanBones) return { model: gltf.scene, human: null, constraints: [], kind: "gltf" };

  const objOf = new Map();                         // glTF node index -> three.js object
  gltf.scene.traverse((o) => {
    const a = gltf.parser.associations.get(o);
    if (a && a.nodes !== undefined) objOf.set(a.nodes, o);
  });
  const hb = vrm.humanoid.humanBones;              // VRM 1.0: {bone: {node}}, VRM 0.x: [{bone, node}]
  const nodeOf = {};
  for (const [name, v] of Array.isArray(hb) ? hb.map((h) => [h.bone, h]) : Object.entries(hb)) nodeOf[name] = v.node;
  const human = {};
  for (const [ours, theirs] of Object.entries(VRM_NAMES)) {
    const o = objOf.get(nodeOf[theirs]);
    if (o) human[ours] = o;
  }
  const constraints = [];
  (json.nodes || []).forEach((n, i) => {
    const c = n.extensions && n.extensions.VRMC_node_constraint && n.extensions.VRMC_node_constraint.constraint;
    if (!c) return;
    const kind = ["aim", "roll", "rotation"].find((k) => c[k]);
    const dst = objOf.get(i), src = kind && objOf.get(c[kind].source);
    if (!dst || !src) return;
    constraints.push({ kind, dst, src, weight: c[kind].weight ?? 1, axis: new V3(...(AXES[c[kind].aimAxis || c[kind].rollAxis] || [1, 0, 0])),
      dstRest: dst.quaternion.clone(), srcRest: src.quaternion.clone() });
  });
  const depth = (o) => { let d = 0; for (; o.parent; o = o.parent) d++; return d; };
  constraints.sort((a, b) => depth(a.dst) - depth(b.dst));   // parents first
  return { model: gltf.scene, human, constraints, kind: Array.isArray(hb) ? "vrm0" : "vrm1" };
}

// The bones the retargeting needs, by the Mixamo names above (VRM: through the humanoid map).
export function findBones(model, human) {
  const allBones = [];
  model.traverse((o) => { if (o.isBone) allBones.push(o); });
  let B = {};
  if (human) {                                      // VRM: bones named by the humanoid map
    B = human;
  } else {                                          // Mixamo names with any prefix (mixamorig, mixamorig1, none)
    const hipsBone = allBones.find((b) => /Hips$/.test(b.name));
    if (!hipsBone) throw new Error("this model has no Hips bone (neither a Mixamo-style rig nor a VRM humanoid)");
    const prefix = hipsBone.name.slice(0, -4);
    const byName = {};                              // first bone of each name: FBX files repeat a bone, with the
    for (const b of allBones) if (!(b.name in byName)) byName[b.name] = b;   // same name, for each extra mesh
    for (const n of NEEDED) if (byName[prefix + n]) B[n] = byName[prefix + n];
  }
  const lacking = REQUIRED.filter((n) => !B[n]);
  if (lacking.length) throw new Error(`the avatar lacks bones: ${lacking.join(", ")}`);
  return { B, allBones, missing: NEEDED.filter((n) => !B[n]) };
}

// Face the model towards +z (the camera) and scale it so its head joint is `headHeight` above its feet.
export function standUp(rig, model, B, headHeight = HEAD_HEIGHT) {
  const wp = (b) => b.getWorldPosition(new V3());
  const hipMid = () => wp(B.LeftUpLeg).add(wp(B.RightUpLeg)).multiplyScalar(0.5);
  const shMid = () => wp(B.LeftArm).add(wp(B.RightArm)).multiplyScalar(0.5);
  rig.updateMatrixWorld(true);
  if (wp(B.LeftUpLeg).x < wp(B.RightUpLeg).x) {    // model faces away from the camera: turn it around
    model.rotation.y += Math.PI;
    rig.updateMatrixWorld(true);
  }
  const ys = FEET.filter((n) => B[n]).map((n) => wp(B[n]).y);
  const feet = ys.length ? Math.min(...ys) : hipMid().y - 1.1 * shMid().distanceTo(hipMid());
  const head = B.Head ? wp(B.Head).y : shMid().y + 0.2 * shMid().distanceTo(hipMid());
  // one size for all avatars (files come in metres or centimetres, small or tall)
  model.scale.multiplyScalar(headHeight / Math.max(1e-6, head - feet));
  rig.updateMatrixWorld(true);
  return +model.scale.x.toPrecision(3);
}

// VRMC_node_constraint 1.0 (aim, roll, rotation), applied after the body bones are posed
function solveConstraints(list) {
  for (const c of list) {
    const { dst, src, dstRest, srcRest } = c;
    let target;
    if (c.kind === "rotation") {
      target = dstRest.clone().multiply(srcRest.clone().invert().multiply(src.quaternion));
    } else if (c.kind === "roll") {
      const delta = srcRest.clone().invert().multiply(src.quaternion);
      const inParent = srcRest.clone().multiply(delta).multiply(srcRest.clone().invert());
      const inDst = dstRest.clone().invert().multiply(inParent).multiply(dstRest);
      const swing = new Q().setFromUnitVectors(c.axis, c.axis.clone().applyQuaternion(inDst));
      target = dstRest.clone().multiply(swing.invert().multiply(inDst));
    } else {
      dst.parent.updateWorldMatrix(true, false);
      const parentQ = dst.parent.getWorldQuaternion(new Q());
      const from = c.axis.clone().applyQuaternion(parentQ.clone().multiply(dstRest));
      const to = src.getWorldPosition(new V3()).sub(dst.position.clone().applyMatrix4(dst.parent.matrixWorld));
      if (to.lengthSq() < 1e-12) continue;
      const turn = new Q().setFromUnitVectors(from.normalize(), to.normalize());
      target = parentQ.clone().invert().multiply(turn).multiply(parentQ).multiply(dstRest);
    }
    dst.quaternion.copy(dstRest).slerp(target, c.weight);
    dst.updateMatrixWorld(true);
  }
}

export class OneEuro {
  constructor() { this.x = null; this.dx = 0; this.t = 0; }
  filter(v, t, minCutoff, beta) {
    if (this.x === null) { this.x = v; this.t = t; return v; }
    const dt = Math.max(1e-3, t - this.t);
    this.t = t;
    const alpha = (cutoff) => 1 / (1 + 1 / (2 * Math.PI * cutoff) / dt);
    this.dx += alpha(1.0) * ((v - this.x) / dt - this.dx);
    this.x += alpha(minCutoff + beta * Math.abs(this.dx)) * (v - this.x);
    return this.x;
  }
  reset() { this.x = null; this.dx = 0; }
}

const mid = (P, a, b) => P[a].clone().add(P[b]).multiplyScalar(0.5);
const point = (P, i) => (Array.isArray(i) ? mid(P, i[0], i[1]) : P[i]);

export class Puppet {
  // loaded: what loadAvatar returns. headHeight: the head joint's height above the feet, metres.
  constructor(loaded, { headHeight = HEAD_HEIGHT } = {}) {
    this.model = loaded.model;
    this.kind = loaded.kind;
    this.constraints = loaded.constraints || [];
    this.rig = new THREE.Group();
    this.rig.add(this.model);
    const { B, allBones, missing } = findBones(this.model, loaded.human);
    this.B = B;
    this.missing = missing;
    this.bones = Object.keys(B).length;
    this.restLocal = new Map(allBones.map((b) => [b, b.quaternion.clone()]));
    this.scale = standUp(this.rig, this.model, B, headHeight);
    this.costume = null;
    this.overlayScale = null;
    this.measure();
  }

  // Load the avatar of cfg ({base, file, version, costume, opacity}), add it to the scene, dress it.
  static async load(cfg, { scene, renderer, say = () => {}, headHeight = HEAD_HEIGHT } = {}) {
    const loaded = await loadAvatar(cfg, say);
    const p = new Puppet(loaded, { headHeight: headHeight * ((cfg.costume && cfg.costume.size) || 1) });
    scene.add(p.rig);
    p.model.traverse((o) => { if (o.isMesh || o.isSprite) o.frustumCulled = false; });  // posed meshes leave their bounds
    if (cfg.opacity !== undefined && cfg.opacity < 1) p.setOpacity(cfg.opacity);
    p.measure();
    return p;
  }

  wp(b) { return b.getWorldPosition(new V3()); }
  hipMid() { return this.wp(this.B.LeftUpLeg).add(this.wp(this.B.RightUpLeg)).multiplyScalar(0.5); }
  shMid() { return this.wp(this.B.LeftArm).add(this.wp(this.B.RightArm)).multiplyScalar(0.5); }
  headY() { return this.B.Head ? this.wp(this.B.Head).y : this.shMid().y + 0.2 * this.shMid().distanceTo(this.hipMid()); }
  feetY() {
    const ys = FEET.filter((n) => this.B[n]).map((n) => this.wp(this.B[n]).y);
    return ys.length ? Math.min(...ys) : this.hipMid().y - 1.1 * this.shMid().distanceTo(this.hipMid());
  }

  // rest-pose measurements (call again after moving or dressing the model)
  measure() {
    this.rig.updateMatrixWorld(true);
    this.torsoRest = this.shMid().distanceTo(this.hipMid());
    this.restHip = this.hipMid();
    this.headRestQ = this.B.Head ? this.B.Head.getWorldQuaternion(new Q()) : null;
    this.floorY = this.feetY();
    this.height = this.headY() - this.floorY;
  }

  setOpacity(opacity) {
    this.model.traverse((o) => {
      if (!o.isMesh && !o.isSprite) return;
      for (const m of [].concat(o.material)) {
        m.transparent = true;
        m.opacity = opacity * (m.userData.baseOpacity ?? m.opacity ?? 1);
      }
    });
  }

  // a see-through glowing "ghost" (the dance guide): one material for the whole body
  ghost({ color = 0x7fe9ff, opacity = 0.38 } = {}) {
    this.ghostMaterial = new THREE.MeshStandardMaterial({ color, emissive: color, emissiveIntensity: 0.55,
      transparent: true, opacity, depthWrite: false, roughness: 0.35, metalness: 0.0 });
    this.model.traverse((o) => {
      if (o.isMesh) { o.material = this.ghostMaterial; o.renderOrder = 2; o.castShadow = false; }
    });
    return this.ghostMaterial;
  }

  rest() {
    for (const [b, q] of this.restLocal) b.quaternion.copy(q);
    this.rig.updateMatrixWorld(true);
  }

  update(t) { if (this.costume) this.costume.update(t); }

  // ------------------------------------------------------------ retargeting
  rotateWorld(bone, q) {                              // rotate a bone about its own joint, in world space
    const parentQ = bone.parent.getWorldQuaternion(new Q());
    const boneQ = bone.getWorldQuaternion(new Q());
    bone.quaternion.copy(parentQ.invert().multiply(q.clone().multiply(boneQ)));
    bone.updateMatrixWorld(true);
  }
  static basis(x, up) {                               // x = character's left, up = character's up -> (left, up, forward)
    const X = x.clone().normalize();
    const Z = new V3().crossVectors(X, up);
    if (Z.lengthSq() < 1e-10) return null;
    Z.normalize();
    const Y = new V3().crossVectors(Z, X);
    return new THREE.Matrix4().makeBasis(X, Y, Z);
  }
  static between(xCur, upCur, xTgt, upTgt) {          // rotation taking the current frame onto the target frame
    const c = Puppet.basis(xCur, upCur), t = Puppet.basis(xTgt, upTgt);
    if (!c || !t) return null;
    return new Q().setFromRotationMatrix(t.multiply(c.transpose()));
  }
  aim(bone, child, from, to) {
    const cur = this.wp(child).sub(this.wp(bone));
    const tgt = to.clone().sub(from);
    if (cur.lengthSq() < 1e-12 || tgt.lengthSq() < 1e-10) return;
    this.rotateWorld(bone, new Q().setFromUnitVectors(cur.normalize(), tgt.normalize()));
  }

  // pose the bones from landmarks P (33 Vector3, viewer axes); vis[i] >= minVis counts as seen
  applyPose(P, vis, minVis = 0.5) {
    const B = this.B;
    this.rest();
    const seen = (...ids) => ids.flat().every((i) => vis[i] >= minVis);
    const torsoUp = mid(P, 11, 12).sub(mid(P, 23, 24));
    let q = Puppet.between(this.wp(B.LeftUpLeg).sub(this.wp(B.RightUpLeg)), this.shMid().sub(this.hipMid()),
      P[23].clone().sub(P[24]), torsoUp);
    if (q) this.rotateWorld(B.Hips, q);
    q = Puppet.between(this.wp(B.LeftArm).sub(this.wp(B.RightArm)), this.shMid().sub(this.hipMid()),
      P[11].clone().sub(P[12]), torsoUp);
    const spine = ["Spine", "Spine1", "Spine2"].filter((n) => B[n]);
    if (q && spine.length) {
      const part = IDENTITY.clone().slerp(q, 1 / spine.length);
      for (const n of spine) this.rotateWorld(B[n], part);
    }
    if (B.Neck && B.Head && this.headRestQ && seen(0, 7, 8)) {
      const x = P[7].clone().sub(P[8]);
      const forward = P[0].clone().sub(mid(P, 7, 8));
      const up = new V3().crossVectors(forward, x);
      const now = B.Head.getWorldQuaternion(new Q()).multiply(this.headRestQ.clone().invert());
      q = Puppet.between(new V3(1, 0, 0).applyQuaternion(now), new V3(0, 1, 0).applyQuaternion(now), x, up);
      if (q) {
        const half = IDENTITY.clone().slerp(q, 0.5);
        this.rotateWorld(B.Neck, half);
        this.rotateWorld(B.Head, half);
      }
    }
    for (const [bone, child, a, b] of LIMBS) {
      if (B[bone] && B[child] && seen(a, b)) this.aim(B[bone], B[child], point(P, a), point(P, b));
    }
    solveConstraints(this.constraints);
  }

  lowest() {
    const low = LOW.filter((n) => this.B[n]).map((n) => this.wp(this.B[n]).y);
    low.push(this.hipMid().y - 0.06 * this.height);   // the seat when sitting: about 6 % of the height below the hips
    return Math.min(...low);
  }

  // stand on the floor over (x, z) (default: where it stood at rest); `lift` metres above it for a jump
  placeFloor(lift = 0, x = null, z = null) {
    const rig = this.rig;
    rig.updateMatrixWorld(true);
    const h = this.hipMid();
    rig.position.x += (x ?? this.restHip.x) - h.x;
    rig.position.z += (z ?? this.restHip.z) - h.z;
    rig.updateMatrixWorld(true);
    rig.position.y += this.floorY + lift - this.lowest();
    rig.updateMatrixWorld(true);
  }

  // world metres (the multi-camera 3D pose): stand where the person stands; leave the floor in a jump
  placeWorld(P, vis) {
    const hp = mid(P, 23, 24);
    const feet = [27, 28, 29, 30, 31, 32].filter((i) => vis[i] >= 0.3).map((i) => P[i].y);
    const lift = feet.length >= 2 ? Math.max(0, Math.min(...feet) - 0.06) : 0;
    this.placeFloor(lift, hp.x, hp.z);
  }

  // over a camera image (orthographic camera in image pixels, y up, origin at the top-left corner): scale with
  // the torso (seen in 2D and in 3D) and put the hips on the person's hips
  placeOverlay(P, uv, imgW, imgH) {
    const rig = this.rig;
    const hip = [(uv[23][0] + uv[24][0]) / 2, (uv[23][1] + uv[24][1]) / 2];
    const sh = [(uv[11][0] + uv[12][0]) / 2, (uv[11][1] + uv[12][1]) / 2];
    const torsoPx = Math.hypot((sh[0] - hip[0]) * imgW, (sh[1] - hip[1]) * imgH);
    const torso = mid(P, 11, 12).sub(mid(P, 23, 24));
    const torsoXY = Math.hypot(torso.x, torso.y);
    if (torsoXY > 0.05 && torsoPx > 5) {
      // pixels per metre at the person's distance, from the same torso seen in 2D and in 3D
      const want = torso.length() * (torsoPx / torsoXY) / this.torsoRest;
      this.overlayScale = this.overlayScale === null ? want : this.overlayScale + 0.25 * (want - this.overlayScale);
      rig.scale.setScalar(this.overlayScale);
    }
    rig.updateMatrixWorld(true);
    const target = new V3(hip[0] * imgW, -hip[1] * imgH, 0);
    rig.position.add(target.sub(this.hipMid()));
    rig.updateMatrixWorld(true);
  }
}
