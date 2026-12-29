// Groove Match: Hook Rush. An adaptive dance game on one camera's live pose.
//
//   /static/game/index.html?cam=0&avatar=<catalog id>[&fan=1][&cat=mix|bollywood|south|global|reels|street]
//                          [&secs=48][&layout=ghost|side][&gfx=low][&render=isaac|browser][&autostart=1][&nogesture=1]
//   (hooks=N, from v0.8 links, means secs = N x 12)
//
// A round (about `secs` seconds) is a run of hook steps (hooks.json: hand-made loops of famous hook steps and social
// dances, plus street dance from AIST++), each up to 10-15 seconds at its own tempo and music style. Every round
// starts with an EASY step; a step the player matches well (PASS) brings a harder one next, a poor one (below DROP)
// an easier one, otherwise the same tier again. Four tiers: EASY x1, MEDIUM x1.5, HARD x2, HEAVY x3 points.
// Nail a step (MATCH_ACC over a full cycle) and it ends early: the next one comes at the next bar. The next step is
// always one not danced in this round, and steps never danced before come first, then the longest ago.
//
// A see-through guide (the X Bot mannequin) dances the step; the player's own avatar follows the player
// (MediaPipe on one camera, /events/<cam>). Every 2 beats the match is judged (score.js); music is made in the
// browser (music.js, one tempo/style segment per step). Then the results: score, stars, grade, the tier path, steps
// learned, personal best, XP and level, badges, confetti. Progress is kept in this browser (localStorage).
//
// Screens: gate (one click turns the sound on) -> menu -> ready (body check) -> count-in -> play -> results; the
// step book lists every step. Hands: both hands up = OK / start / play again; one hand = left or right.
//
// Renderer: the browser (three.js) or the RTX stage: Isaac Sim draws the avatars, the guide and a concert stage and
// streams it into the page (isaac.js); the page keeps the music, the scoring and the HUD and sends the stage the
// steps, the tempo map (in the pose server's clock), the tier, the match and events. "auto" uses the stage when it
// is running.
import * as THREE from "three";
import { Puppet, OneEuro } from "../avatar/puppet.js";
import { Stage, SCENES, blobShadow } from "../avatar/scenes.js";
import { Music } from "./music.js";
import * as SC from "./score.js";
import { Confetti } from "./confetti.js";
import { IsaacLink } from "./isaac.js";
import { Clips } from "./clips.js";
import { YtSongs } from "./youtube.js";
import { Replay } from "./replay.js";
import { openPoseFeed, videoBase } from "../avatar/posefeed.js";

const V3 = THREE.Vector3;
const $ = (id) => document.getElementById(id);
const q = new URLSearchParams(location.search);
const base = location.origin;
const CFG = {
  cam: +(q.get("cam") || 0), avatar: q.get("avatar") || "", fan: q.get("fan") === "1",
  cat: q.get("cat") || "", secs: +(q.get("secs") || 0) || 12 * +(q.get("hooks") || 0),
  layout: q.get("layout") === "side" ? "side" : "ghost",
  autostart: q.get("autostart") === "1", nogesture: q.get("nogesture") === "1", gfx: q.get("gfx") || "",
  norender: q.get("norender") === "1",            // tests: skip drawing (slow headless browsers)
  render: q.get("render") || "",                  // isaac | browser (default: the saved setting, else auto)
  rtxAvatar: q.get("rtxavatar") || "",            // RTX stage only: a photoreal character (debra, worker) instead of mine
  venue: q.get("venue") || "",                    // RTX stage only: auto (by tier) | concert | dancing_hall | ...
  launcher: q.get("from") === "play",            // opened from the Play page: its choices rule, no settings panel here
  player: (q.get("player") || "").replace(/\s+/g, " ").trim().slice(0, 24),   // whose account the rounds go to
  split: q.get("avatar") === "none",              // no avatar: the guide on the left third, the camera + pose on the right
  stagePorts: { signal: +(q.get("stagesignal") || 49300), media: +(q.get("stagemedia") || 48300),
                control: +(q.get("stagecontrol") || 8640) },   // tests: a second (dev) stage on other ports
};
const G = window.__game = { phase: "loading", errors: [], events: 0, judgements: [], score: 0, combo: 0,
  results: null, fps: 0, beat: null, hook: null, tier: null, hooks: [], scene: null, gesture: null, ghostMatch: 0 };
addEventListener("error", (e) => G.errors.push(String(e.message || e)));
addEventListener("unhandledrejection", (e) => G.errors.push(String(e.reason && e.reason.message || e.reason)));

const HOLD_S = 0.9;               // hold a hand up this long to choose
const LOCK_AFTER_RESULTS_S = 3.0; // no gestures right after a round (the last step may have the arms up)
const DECIDE_AHEAD = 6;           // beats before a step ends when the next one is chosen and announced
const MATCH_ACC = 0.75;           // a full cycle danced this well (mostly GREAT/PERFECT): the step ends early
const MIN_STEP_S = 7;             // a round ends rather than start a step shorter than this
const HOOK_S = [9.5, 12, 15];     // a step lasts about 12 s (whole cycles, at least 4 beats a cycle)
const MET = { high: 7.5, medium: 5.5, low: 4.0, none: 2.5 };
const TIER_SCENES = { 1: ["studio", "forest"], 2: ["beach", "city"], 3: ["neon", "snow"], 4: ["disco", "space"] };
const BADGES = {
  first: ["🎉", "First dance"], star3: ["⭐", "Triple star"], fullcombo: ["🔗", "Full combo"],
  onfire: ["🔥", "On fire: 8 perfects in a row"], streak3: ["📅", "3-day streak"], legend: ["👑", "Legend: S grade"],
  marathon: ["🏃", "10 rounds"], heavy: ["💥", "Reached HEAVY"], climber: ["🧗", "EASY to HEAVY in one round"],
  collector10: ["📒", "10 steps learned"], allcats: ["🌏", "Steps from every style"], kcal50: ["💪", "50 kcal burned"],
};

// ---------------------------------------------------------------- saved progress (this browser)
const esc = (t) => String(t).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
// progress is kept per player (this browser); the save from before players existed becomes player TEST's
const SAVE_KEY = `groovematch.v1:${(CFG.player || "TEST").toLowerCase()}`;
const OLD_KEY = "groovematch.v1";
try {
  if (localStorage.getItem(OLD_KEY) && !localStorage.getItem("groovematch.v1:test")) {
    localStorage.setItem("groovematch.v1:test", localStorage.getItem(OLD_KEY));
  }
} catch { /* private mode */ }
function freshSave() {
  return { bests: {}, xp: 0, plays: 0, kcal: 0, days: {}, badges: [], settings: {}, steps: {}, peakTier: 0, top: [],
    recent: [] };
}
function loadSave() {
  try { return Object.assign(freshSave(), JSON.parse(localStorage.getItem(SAVE_KEY)) || {}); } catch { return freshSave(); }
}
function storeSave() { try { localStorage.setItem(SAVE_KEY, JSON.stringify(save)); } catch { /* private mode */ } }
const save = loadSave();
const ymd = (d) => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
const today = () => ymd(new Date());   // local date (a day ends at local midnight)
function levelOf(xp) {
  let L = 1, need = 100;
  while (xp >= need) { xp -= need; L += 1; need = 100 + 50 * (L - 1); }
  return { level: L, into: xp, need };
}
function streak() {
  let n = 0;
  const d = new Date();
  if (!save.days[today()]) d.setDate(d.getDate() - 1);   // today not played yet: count up to yesterday
  for (;;) {
    if (!save.days[ymd(d)]) break;
    n += 1; d.setDate(d.getDate() - 1);
  }
  return n;
}
const learned = (id) => save.steps[id] && save.steps[id].best >= SC.PASS;
const mastered = (id) => save.steps[id] && save.steps[id].best >= SC.MASTER;

// ---------------------------------------------------------------- data
const lib = await fetch(`hooks.json?v=${Date.now()}`).then((r) => r.json());
const TIERS = lib.tiers, CATS = lib.categories;
const ALL = lib.moves;
const MOVES = {};
for (const m of ALL) {
  m.w = SC.weights(m);
  m.fpc = m.frames.length;
  MOVES[m.id] = m;
}
const tierOf = (n) => TIERS[n - 1];
const pool = (cat) => ALL.filter((m) => cat === "mix" || m.cats.includes(cat));
const catOf = (id) => CATS.find((c) => c.id === id) || CATS[0];
const catUnlocked = (c) => !c.unlock_tier || save.peakTier >= c.unlock_tier;
const refText = (m) => (!m.ref ? "" : m.source === "aist" ? `motion from ${m.ref}` : `inspired by ${m.ref}`);

function hookBeats(mv, bpm = mv.natural_bpm) {
  const unit = Math.max(4, mv.beats), spb = 60 / bpm;
  let best = unit, bd = Infinity;
  for (let n = unit; n <= 64; n += unit) {
    const s = n * spb;
    const d = (s < HOOK_S[0] ? 10 + HOOK_S[0] - s : s > HOOK_S[2] ? 10 + s - HOOK_S[2] : 0) + Math.abs(s - HOOK_S[1]);
    if (d < bd) { bd = d; best = n; }
  }
  return best;
}

async function avatarCfg() {
  const cat = await fetch(`${base}/static/avatars/catalog.json`).then((r) => r.json()).catch(() => ({ avatars: [] }));
  let list = cat.avatars || [];
  if (CFG.fan) {
    const fan = await fetch(`${base}/static/avatars/fan/costumes.json`).then((r) => r.json()).catch(() => ({ characters: [] }));
    list = list.concat((fan.characters || []).map((c) => ({ id: c.id, label: c.label, file: c.base || "robot_x_bot.glb", costume: c.costume })));
  }
  const a = list.find((x) => x.id === CFG.avatar) || list.find((x) => /x_bot/.test(x.file)) || list[0] ||
    { id: "x", label: "X Bot", file: "robot_x_bot.glb" };
  G.avatarFile = a.costume ? "robot_x_bot.glb" : a.file;
  return { base, file: a.file, costume: a.costume || null, label: a.label || a.id };
}

// ---------------------------------------------------------------- 3D
const canvas = $("scene");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
const pixelRatio = (gfx) => (gfx === "low" ? 0.5 : Math.min(2, window.devicePixelRatio || 1));
renderer.setPixelRatio(pixelRatio(CFG.gfx || save.settings.gfx));
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(32, 16 / 9, 0.05, 300);
if (CFG.split) { document.body.classList.add("split"); $("splitCam").classList.remove("hidden"); }
function fit() {                                      // the canvas fills the screen (split: the left third)
  const w = canvas.clientWidth || innerWidth, h = canvas.clientHeight || innerHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
addEventListener("resize", fit);
fit();
const stage = new Stage(scene, renderer, { floorY: 0 });
const confetti = new Confetti($("confetti"));
let music = null;
let clips = null;                                     // real songs for the steps (clips.js), once the sound is on
let yt = null;                                        // YouTube songs (youtube.js), once the sound is on
let SONGS = {};                                       // step id -> {yt, title, artist, channel, bpm, beat}
async function loadSongs() {
  try { SONGS = (await fetch(`${base}/game/songs`, { cache: "no-store" }).then((r) => r.json())).songs || {}; } catch { /* keep */ }
  G.songs = SONGS;
}
// a step's song: a local clip wins (clips.js), else its YouTube song when YouTube works here, else none (game music)
const songFor = (m) => (clips && clips.has(m.id) ? null : yt && yt.usable(SONGS[m.id]) ? SONGS[m.id] : null);
// a step's tempo: its song's (the guide then dances to the song), else the step's own. Of the song's tempo, half and
// double, the one nearest the step's own: still on the song's beats, without making a step frantic or sluggish
const nearTempo = (b, nat) => [b, b / 2, b * 2].reduce((x, y) => (Math.abs(Math.log2(y / nat)) < Math.abs(Math.log2(x / nat)) ? y : x));
const stepBpm = (m) => {
  const i = clips && clips.info(m.id);
  if (i && i.bpm) return nearTempo(i.bpm, m.natural_bpm);
  const sg = songFor(m);
  return sg && sg.bpm ? nearTempo(sg.bpm, m.natural_bpm) : m.natural_bpm;
};
// which songs to measure first: the chosen category's steps, easy ones first (a round starts EASY and climbs)
const songOrder = () => pool(state.cat).slice().sort((a, b) => a.tier - b.tier).map((m) => m.id)
  .concat(ALL.slice().sort((a, b) => a.tier - b.tier).map((m) => m.id));
// the song of a step for music.js: its details now, the decoded sound when it has loaded (music.js waits for it)
function clipFor(h) {
  if (!clips || !clips.has(h.move.id)) return null;
  const i = clips.info(h.move.id);
  const c = { id: h.move.id, buffer: null, start: i.start || 0, title: i.title, artist: i.artist, bpm: h.bpm };
  clips.load(h.move.id, h.move.natural_bpm).then((d) => { if (d) { c.buffer = d.buffer; if (i.start === null) c.start = d.start; } });
  return c;
}

// ---------------------------------------------------------------- the RTX stage (Isaac Sim, streamed)
const rtx = { link: null, active: false, off: null, rtt: Infinity, lastState: 0 };
async function syncClock() {                         // server clock -> audio clock, from the stage's /status
  if (!rtx.link || !music) return;
  for (let k = 0; k < 3; k++) {
    const t0 = music.now();
    const ok = await rtx.link.available(1500);
    const t1 = music.now();
    if (!ok || !rtx.link.stageStatus) return;
    const rtt = t1 - t0;
    if (rtt < rtx.rtt + 0.004 || rtx.off === null) { rtx.rtt = Math.min(rtt, rtx.rtt); rtx.off = (t0 + t1) / 2 - rtx.link.stageStatus.time; }
  }
}
const serverSegs = () => (music && rtx.off !== null ? music.segs.map((x) => ({ b: x.b, t: x.t - rtx.off, spb: x.spb })) : []);
function rtxRound(extra = {}) {                      // the full picture: what the stage must draw
  if (!rtx.active) return;
  const playing = state.phase === "play" && round;
  const hooks = playing ? round.hooks : preview || [];
  rtx.link.send(Object.assign({
    phase: state.phase, layout: CFG.split ? "ghost" : state.layout, cam: CFG.cam,
    avatar: CFG.split ? "none" : CFG.rtxAvatar ? `rtx:${CFG.rtxAvatar}` : G.avatarFile,
    ...(CFG.venue ? { venue: CFG.venue } : {}),
    hooks: hooks.map((h) => ({ id: h.move.id, start: h.start, len: h.len, tier: h.tier })),
    segs: serverSegs(), loop: playing ? null : (preview && preview.beats) || null, tier: playing ? G.tier || 1 : 1,
  }, extra));
}
function rtxEvent(name) { if (rtx.active) rtx.link.event(name); }
// only one window can show the stage: the newest window claims it (POST /claim); a window that sees another owner
// in the stage's status lets go and offers to take it back, so two windows do not take the stream off each other
const PAGE_ID = Math.random().toString(36).slice(2, 10);
G.pageId = PAGE_ID;
async function claimStage() {
  try {
    await fetch(rtx.link.url("/claim"), { method: "POST", body: JSON.stringify({ id: PAGE_ID }), headers: { "Content-Type": "text/plain" } });
  } catch { /* stage gone */ }
}
function takenBanner(on) {
  let b = $("rtxTaken");
  if (!b) {
    b = document.createElement("div");
    b.id = "rtxTaken";
    b.className = "glass";
    b.style.cssText = "position:fixed;top:14px;left:50%;transform:translateX(-50%);z-index:60;padding:10px 18px;cursor:pointer;font-size:15px";
    b.innerHTML = "The RTX stage is showing in another window. <b>Click here to bring it to this window.</b>";
    b.onclick = () => { rtx.taken = false; takenBanner(false); startRtx(true).then(() => { if (state.phase === "menu") renderMenu(); }); };
    document.body.appendChild(b);
  }
  b.style.display = on ? "block" : "none";
}
setInterval(async () => {                              // who owns the stage now?
  if (!rtx.link || state.render === "browser") return;
  const ok = await rtx.link.available(1500);
  const owner = ok && rtx.link.stageStatus ? rtx.link.stageStatus.owner : null;
  if (owner && owner !== PAGE_ID && (rtx.active || rtx.link.status === "connecting") && !rtx.claiming) {
    stopRtx(true);
    rtx.taken = true;
    rtx.status = "RTX stage in another window";
    takenBanner(true);
    if (state.phase === "menu") renderMenu();
  }
}, 2000);
// one start at a time: every caller (page open, the menu's retry, the taken banner, a shown tab) shares the running
// attempt, so two stream clients never race for the stage's single stream slot (that raced into a restream loop)
function startRtx(announce = false) {
  if (rtx.active) return Promise.resolve(true);
  if (rtx.starting) return rtx.starting;
  rtx.starting = startRtxOnce(announce).finally(() => { rtx.starting = null; rtx.lastEnd = Date.now(); });
  return rtx.starting;
}
async function startRtxOnce(announce) {
  rtx.link = rtx.link || new IsaacLink({ host: location.hostname, ...CFG.stagePorts });
  if (!(await rtx.link.available())) {
    rtx.status = "RTX stage not running: browser graphics";
    if (announce) toast("The RTX stage (Isaac Sim) is not running");
    return false;
  }
  rtx.claiming = true;
  await claimStage();
  setTimeout(() => { rtx.claiming = false; }, 4000);
  rtx.status = rtx.fails ? `RTX stage busy (the last window's stream is closing): trying again… (try ${rtx.fails + 1})` : "RTX stage: connecting…";
  if (state.phase === "menu") renderMenu();
  const ok = await rtx.link.connect($("isaacVideo"), $("isaacAudio"));
  if (!ok) {
    // the stage runs but will not stream yet. Usually the last window's stream is still closing (a window closed or
    // reloaded without saying goodbye keeps the stage's single stream "busy" for up to about a minute): the menu tries
    // again every 8 s, which gets through once it is released. No automatic restart of the stage's streaming: tests
    // showed a restart while it is busy keeps it busy longer (that looped). "Retry RTX" can restart it by hand.
    rtx.fails = (rtx.fails || 0) + 1;
    rtx.status = rtx.fails < 12 ? `RTX stage busy (the last window's stream is closing): retrying… (try ${rtx.fails})`
      : "RTX stream not available: browser graphics (retrying every minute)";
    if (announce && rtx.fails === 1) toast("The RTX stream is busy for a moment; retrying (browser graphics meanwhile)");
    return false;
  }
  rtx.status = "";
  rtx.fails = 0;
  rtx.active = true;
  G.renderer = "isaac";
  document.body.classList.add("rtx");
  await syncClock();
  rtxRound();
  if (announce) toast("RTX stage on");
  return true;
}
// the menu's "Retry RTX": try again now; after several failed tries, restart the stage's streaming first (the stage
// allows one restart per 45 s), then try again once it is back (about 15 s)
async function retryRtx() {
  rtx.taken = false;
  takenBanner(false);
  if ((rtx.fails || 0) >= 6 && rtx.link) {
    rtx.status = "restarting the RTX stream (about 15 s)…";
    if (state.phase === "menu") renderMenu();
    try { await fetch(rtx.link.url("/restream?force=1"), { method: "POST" }); } catch { /* stage gone */ }
    await new Promise((r) => setTimeout(r, 15000));
  }
  startRtx(true).then(() => { if (state.phase === "menu") renderMenu(); });
}
function stopRtx(release = false) {
  if (release && rtx.link) rtx.link.close();
  if (!rtx.active) return;
  rtx.active = false;
  G.renderer = "browser";
  document.body.classList.remove("rtx");
}
// only one window can show the stage stream: a hidden tab lets go of it after a few seconds and takes it back when
// it is shown again
document.addEventListener("visibilitychange", () => {
  clearTimeout(rtx.hideTimer);
  if (document.hidden) {
    if (rtx.active) rtx.hideTimer = setTimeout(() => { if (document.hidden) { stopRtx(true); rtx.released = true; } }, 4000);
  } else if (rtx.released && state.render !== "browser" && music) {
    rtx.released = false;
    startRtx(false).then((ok) => { if (ok && state.phase === "menu") renderMenu(); });
  }
});
addEventListener("pagehide", () => stopRtx(true));
// the next player (or other choices): back to the Play page, after closing the RTX stream properly, so the next game
// page gets the stream in a few seconds instead of waiting up to a minute for the old one to time out
async function leaveToPlay() {
  if (G.leaving) return;
  G.leaving = true;
  toast("Opening the Play page…", 3000);
  if (music) music.stop(0.4);
  if (state.phase === "play") abortRound();
  const link = rtx.link;
  stopRtx(false);
  if (link) { await link.close(); await new Promise((r) => setTimeout(r, 800)); }
  location.href = "../play/index.html";
}
G.leaveToPlay = leaveToPlay;
G.rtx = rtx;
G.renderer = "browser";

$("gateMsg").textContent = "Loading the dancers…";
const [player, guide] = await Promise.all([
  avatarCfg().then((cfg) => { G.avatar = cfg.label; return Puppet.load(cfg, { scene, renderer }); }),
  Puppet.load({ base, file: "robot_x_bot.glb" }, { scene, renderer }),
]);
for (const p of [player, guide]) {             // feet on y = 0
  p.rig.position.y -= p.floorY;
  p.measure();
  p.shadow = blobShadow(0.5);
  p.shadow.position.y = 0.004;
  scene.add(p.shadow);
}
const ghostMat = guide.ghost({ color: 0x7fe9ff, opacity: 0.4 });
// stick lines along the guide's bones (drawn on top), the same figure the RTX stage draws
const STICK_SEGS = [["LeftArm", "RightArm"], ["LeftArm", "LeftForeArm"], ["LeftForeArm", "LeftHand"], ["RightArm", "RightForeArm"],
  ["RightForeArm", "RightHand"], ["LeftUpLeg", "RightUpLeg"], ["LeftUpLeg", "LeftLeg"], ["LeftLeg", "LeftFoot"],
  ["RightUpLeg", "RightLeg"], ["RightLeg", "RightFoot"], ["hips", "neck"], ["neck", "Head"]];
const STICK_DOTS = ["LeftArm", "RightArm", "LeftForeArm", "RightForeArm", "LeftHand", "RightHand", "LeftUpLeg", "RightUpLeg",
  "LeftLeg", "RightLeg", "LeftFoot", "RightFoot"];
const stickMat = new THREE.MeshBasicMaterial({ color: 0xffdc5a, depthTest: false, transparent: true, opacity: 0.95 });
const stickGeo = new THREE.CylinderGeometry(0.018, 0.018, 1, 8);
const dotGeo = new THREE.SphereGeometry(0.03, 12, 8);
const sticks = STICK_SEGS.map(() => { const m = new THREE.Mesh(stickGeo, stickMat); m.renderOrder = 20; scene.add(m); return m; });
const dots = STICK_DOTS.concat(["head"]).map((n) => { const m = new THREE.Mesh(dotGeo, stickMat); m.renderOrder = 20; if (n === "head") m.scale.setScalar(2.6); scene.add(m); return m; });
const UPY = new THREE.Vector3(0, 1, 0);
function updateSticks(pup, visible) {
  for (const m of sticks.concat(dots)) m.visible = visible;
  if (!visible) return;
  const P = {};
  for (const n of STICK_DOTS.concat(["Head"])) if (pup.B[n]) P[n] = pup.B[n].getWorldPosition(new THREE.Vector3());
  if (!P.LeftArm || !P.RightArm || !P.LeftUpLeg || !P.RightUpLeg) return;
  P.hips = P.LeftUpLeg.clone().add(P.RightUpLeg).multiplyScalar(0.5);
  P.neck = P.LeftArm.clone().add(P.RightArm).multiplyScalar(0.5);
  STICK_SEGS.forEach(([a, b], i) => {
    const m = sticks[i];
    if (!P[a] || !P[b]) { m.visible = false; return; }
    const d = P[b].clone().sub(P[a]), len = d.length();
    m.position.copy(P[a]).add(P[b]).multiplyScalar(0.5);
    m.quaternion.setFromUnitVectors(UPY, d.normalize());
    m.scale.set(1, len, 1);
  });
  STICK_DOTS.forEach((n, i) => { if (P[n]) dots[i].position.copy(P[n]); });
  if (P.Head) dots[dots.length - 1].position.copy(P.Head).add(new THREE.Vector3(0, 0.08, 0));
}
const GHOST_COLORS = { idle: new THREE.Color(0x7fe9ff), good: new THREE.Color(0x7dff9a), great: new THREE.Color(0xffe14f), off: new THREE.Color(0xff7fb0) };

function applyLayout() {
  if (CFG.split) {                                    // only the guide (the shadow), centred in the tall left third
    ghostMat.depthTest = true; ghostMat.opacity = 0.7;
    state.guideX = 0; state.playerX = 0;
    camera.position.set(0, 1.0, 5.7);
    camera.lookAt(0, 0.92, 0);
    return;
  }
  const side = state.layout === "side";
  ghostMat.depthTest = side;
  ghostMat.opacity = side ? 0.55 : 0.4;
  state.guideX = side ? 0.62 : 0;               // the canvas is mirrored: +x is on the screen's left
  state.playerX = side ? -0.62 : 0;
  camera.position.set(0, 1.05, side ? 5.0 : 4.4);
  camera.lookAt(0, 0.78, 0);
}

// ---------------------------------------------------------------- the estimated pose over the camera pictures
// (the small picture at the bottom left, and the big one in the split screen): the camera's newest 2D pose
const POSE_LINES = [[11, 12], [11, 23], [12, 24], [23, 24], [11, 13], [13, 15], [12, 14], [14, 16], [23, 25], [25, 27], [27, 31],
  [24, 26], [26, 28], [28, 32], [0, 7], [0, 8]];
const TORSO = new Set(["11,12", "11,23", "12,24", "23,24", "0,7", "0,8"]);
function drawPose2d(cv, lw) {
  const g = cv.getContext("2d"), W = cv.width, H = cv.height, pose = G.pose2d;
  g.clearRect(0, 0, W, H);
  if (!pose || performance.now() / 1000 - pose.t > 0.6) return;
  const P = pose.uv, ok = (i) => (P[i][3] ?? 1) >= 0.35;
  g.lineCap = "round";
  for (const pass of [0, 1]) {
    for (const [a, b] of POSE_LINES) {
      if (!ok(a) || !ok(b)) continue;
      g.strokeStyle = pass === 0 ? "rgba(0,0,0,.55)" : TORSO.has(`${a},${b}`) ? "#ffe14f" : a % 2 ? "#3fe8ff" : "#ff5fd2";
      g.lineWidth = pass === 0 ? lw + 3 : lw;
      g.beginPath(); g.moveTo(P[a][0] * W, P[a][1] * H); g.lineTo(P[b][0] * W, P[b][1] * H); g.stroke();
    }
  }
  g.fillStyle = "#fff";
  for (const i of [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]) {
    if (!ok(i)) continue;
    g.beginPath(); g.arc(P[i][0] * W, P[i][1] * H, lw * 0.9, 0, 6.29); g.fill();
  }
}
const overlay = { pipKey: "", camKey: "" };
function drawOverlays() {
  const pipBox = $("pipBox");
  if (!pipBox.classList.contains("hidden") && !CFG.split) {
    const pip = $("pip"), cv = $("pipPose"), w = pip.clientWidth - 6, h = pip.clientHeight - 6, key = `${w}x${h}`;
    if (w > 0 && h > 0) {
      if (key !== overlay.pipKey) { cv.width = w; cv.height = h; overlay.pipKey = key; }
      drawPose2d(cv, 3);
    }
  }
  if (CFG.split) {                                    // keep the camera picture's aspect ratio in the right two thirds
    const img = $("camBig"), iw = img.naturalWidth, ih = img.naturalHeight;
    if (iw && ih) {
      const W = innerWidth * 2 / 3 - 2, H = innerHeight, k = Math.min(W / iw, H / ih);
      const key = `${iw}x${ih}@${W}x${H}`;
      if (key !== overlay.camKey) {
        const f = $("camFrame"), cv = $("camPose");
        f.style.width = `${Math.floor(iw * k)}px`; f.style.height = `${Math.floor(ih * k)}px`;
        cv.width = Math.floor(iw * k); cv.height = Math.floor(ih * k);
        overlay.camKey = key;
      }
      drawPose2d($("camPose"), Math.max(4, innerHeight / 140));
    }
  }
}

// ---------------------------------------------------------------- the music player (in the round)
const STYLE_NAMES = { house: "House", pop: "Pop", edm: "EDM", disco: "Disco", funk: "Funk", hiphop: "Hip-hop", latin: "Latin",
  bhangra: "Bhangra dhol", dhol: "Dhol", bollywood: "Bollywood", tollywood: "Tollywood", teenmaar: "Teenmaar", kuthu: "Kuthu",
  arabic: "Arabic", garba: "Garba" };
const np = { key: null, peaks: new Array(20).fill(0), grad: null, t: 0 };
function npTick(b) {
  const r = round, h = b < 0 ? r.hooks[0] : hookAt(r.hooks, b);
  const clip = h.clip || null;
  const song = h.ytCue && h.ytCue.state === "live" && h.song ? h.song : null;
  const key = `${h.i}:${clip ? clip.id : song ? song.yt : "synth"}`;
  if (key !== np.key) {                               // a new song: the old title fades out, the new one fades in
    const first = np.key === null;
    np.key = key;
    const title = clip ? `♪ ${clip.title || h.move.label}${clip.artist ? " — " + clip.artist : ""}`
      : song ? `♪ ${song.title || h.move.label}${song.artist ? " — " + song.artist : ""}`
      : `♪ Groove Match original · ${STYLE_NAMES[h.move.style] || h.move.style} groove`;
    const sub = `STEP ${h.i + 1} · ${h.move.label} · ${Math.round(h.bpm)} BPM${song ? " · on YouTube" : ""}${CFG.player ? " · 👤 " + CFG.player : ""}`;
    const cap = song ? `${song.title || ""}${song.channel ? " · " + song.channel : ""} · YouTube` : "";
    const set = () => { $("npTitle").textContent = title; $("npSub").textContent = sub; $("ytCap").textContent = cap; $("np").classList.remove("swap"); };
    if (first) set(); else { $("np").classList.add("swap"); clearTimeout(np.h); np.h = setTimeout(set, 450); }
  }
  $("npFill").style.width = `${100 * Math.max(0, Math.min(1, b < 0 ? 0 : (b - h.start) / h.len))}%`;
  drawEq(!!song, b);
}
// the bars: the game's sound (analyser); a YouTube song cannot be measured from the page, so its bars follow the beat
function drawEq(beatDriven = false, b = 0) {
  const cv = $("eq"), g = cv.getContext("2d"), W = cv.width, H = cv.height, lv = music.levels(np.peaks.length), n = lv.length;
  if (beatDriven) {
    const pulse = Math.pow(1 - (((b % 1) + 1) % 1), 2), half = Math.pow(1 - (((2 * b) % 1 + 1) % 1), 3);
    for (let i = 0; i < n; i++) {
      const low = 1 - i / n;
      lv[i] = Math.max(lv[i], Math.min(1, (0.22 + 0.7 * (low > 0.6 ? pulse : 0.5 * pulse + 0.5 * half)) * (0.55 + 0.45 * low) * (0.75 + 0.25 * Math.random())));
    }
  }
  if (!np.grad) {
    np.grad = g.createLinearGradient(0, H, 0, 0);
    np.grad.addColorStop(0, "#3fe8ff"); np.grad.addColorStop(0.55, "#9b6bff"); np.grad.addColorStop(1, "#ff3fd0");
  }
  g.clearRect(0, 0, W, H);
  const bw = W / n;
  for (let i = 0; i < n; i++) {
    const v = Math.pow(lv[i], 1.3), bh = Math.max(3, v * (H - 4));
    np.peaks[i] = Math.max(np.peaks[i] - 0.012 * H, bh);
    g.fillStyle = np.grad;
    g.fillRect(i * bw + 1.5, H - bh, bw - 3, bh);
    g.fillStyle = "rgba(255,255,255,.85)";
    g.fillRect(i * bw + 1.5, H - np.peaks[i] - 3, bw - 3, 2);
  }
}

// ---------------------------------------------------------------- the avatar video of a round (recorded here)
// what the screen's 3D view shows (the browser's avatar, or the RTX stage stream) at 960x540, 30 frames/s, to a WebM
// that goes to the player's library with the camera videos the server records (POST /game/upload)
const avatarRec = {
  rec: null, cv: null, g: null, rid: null,
  start() {
    this.cancel();
    if (CFG.split || !CFG.player || !window.MediaRecorder || CFG.norender) return;
    if (!this.cv) { this.cv = document.createElement("canvas"); this.cv.width = 960; this.cv.height = 540; this.g = this.cv.getContext("2d"); }
    const mime = ["video/webm;codecs=vp8,opus", "video/webm;codecs=vp9,opus", "video/webm"].find((m) => MediaRecorder.isTypeSupported(m));
    // the picture, with what the player hears (the game's music, local song clips, the effects)
    const tracks = this.cv.captureStream(30).getVideoTracks().concat(music && music.recDest ? music.recDest.stream.getAudioTracks() : []);
    try {
      this.rec = new MediaRecorder(new MediaStream(tracks), { mimeType: mime, videoBitsPerSecond: 3000000, audioBitsPerSecond: 128000 });
    } catch (e) { G.errors.push(`avatar recorder: ${e.message || e}`); this.rec = null; return; }
    // the pieces belong to this recording: the next round can start before the last one has finished writing
    // (Play again right away), and a shared list once handed the finished round an empty video
    const chunks = this.rec.chunks = [];
    this.rid = this.rec.rid = G.roundId;
    this.label = `${CFG.player}  ${new Date().toLocaleString([], { dateStyle: "medium", timeStyle: "short" })}`;
    this.rec.ondataavailable = (e) => { if (e.data && e.data.size) chunks.push(e.data); };
    this.rec.start(1000);
  },
  draw(src) {                                         // called on every frame while the round runs
    if (!this.rec || this.rec.state !== "recording") return;
    const sw = src.videoWidth || src.width, sh = src.videoHeight || src.height;
    if (!sw || !sh) return;
    const g = this.g, W = 960, H = 540, k = Math.max(W / sw, H / sh);
    g.fillStyle = "#000"; g.fillRect(0, 0, W, H);
    g.drawImage(src, (W - sw * k) / 2, (H - sh * k) / 2, sw * k, sh * k);
    g.font = "600 17px Segoe UI, system-ui, sans-serif"; g.lineWidth = 4; g.strokeStyle = "rgba(0,0,0,.7)"; g.fillStyle = "#fff";
    g.strokeText(this.label, 14, H - 16); g.fillText(this.label, 14, H - 16);
  },
  stop() {                                            // -> Promise of the uploaded video's URL (or null)
    const rec = this.rec, rid = rec && rec.rid;
    this.rec = null;
    if (!rec) return Promise.resolve(null);
    return finishRecording(rec, rid, "avatar", 20000);
  },
  cancel() {
    if (!this.rec) return;
    try { this.rec.onstop = null; this.rec.stop(); } catch { /* stopped */ }
    this.rec.chunks.length = 0;
    this.rec = null;
  },
};

// a finished MediaRecorder's pieces -> one WebM -> the player's library (POST /game/upload); -> Promise of its URL
function finishRecording(rec, rid, kind, minBytes) {
  return new Promise((resolve) => {
    rec.onstop = async () => {
      const blob = new Blob(rec.chunks, { type: kind === "audio" ? "audio/webm" : "video/webm" });
      rec.chunks.length = 0;
      if (blob.size < minBytes) { G.errors.push(`${kind} recording too short (${blob.size} bytes): not saved`); resolve(null); return; }
      try {
        const u = `${base}/game/upload?player=${encodeURIComponent(CFG.player)}&round_id=${encodeURIComponent(rid)}&kind=${kind}`;
        const j = await fetch(u, { method: "POST", body: blob, headers: { "Content-Type": blob.type } }).then((r) => r.json());
        resolve(j && j.ok ? `${base}${j.video}` : null);
      } catch (e) { G.errors.push(`${kind} recording not saved: ${e.message || e}`); resolve(null); }
    };
    try { rec.stop(); } catch { resolve(null); }
  });
}
// the round's sound (what the player heard from the game: its music, local song clips, the effects), for the camera
// videos, which the server records without sound: the library plays it along with them. YouTube songs cannot be
// recorded (they stay in YouTube's player); the library plays them along from YouTube instead (the round's song list).
const soundRec = {
  rec: null,
  start() {
    this.cancel();
    if (!CFG.player || !window.MediaRecorder || !music || !music.recDest) return;
    const mime = ["audio/webm;codecs=opus", "audio/webm"].find((m) => MediaRecorder.isTypeSupported(m));
    try { this.rec = new MediaRecorder(music.recDest.stream, { mimeType: mime, audioBitsPerSecond: 128000 }); }
    catch (e) { G.errors.push(`sound recorder: ${e.message || e}`); this.rec = null; return; }
    const chunks = this.rec.chunks = [];
    this.rec.rid = G.roundId;
    this.rec.ondataavailable = (e) => { if (e.data && e.data.size) chunks.push(e.data); };
    this.rec.start(1000);
  },
  stop() { const rec = this.rec; this.rec = null; return rec ? finishRecording(rec, rec.rid, "audio", 2000) : Promise.resolve(null); },
  cancel() {
    if (!this.rec) return;
    try { this.rec.onstop = null; this.rec.stop(); } catch { /* stopped */ }
    this.rec.chunks.length = 0;
    this.rec = null;
  },
};

// ---------------------------------------------------------------- steps -> poses
function movePose(mv, phase) {
  const n = mv.fpc, f = (((phase % 1) + 1) % 1) * n, i = Math.floor(f) % n, a = f - Math.floor(f), j = (i + 1) % n;
  const A = mv.frames[i], B = mv.frames[j];
  const P = new Array(33);
  for (let k = 0; k < 33; k++) P[k] = [A[k][0] + (B[k][0] - A[k][0]) * a, A[k][1] + (B[k][1] - A[k][1]) * a, A[k][2] + (B[k][2] - A[k][2]) * a];
  return { P, lift: mv.lift[i] * (1 - a) + mv.lift[j] * a };
}
function hookAt(hooks, b) {
  for (const h of hooks) if (b < h.start + h.len) return h;
  return hooks[hooks.length - 1];
}
// the guide's pose at song beat b (blends into the next step over the last 0.4 beat of a step)
function guideAt(hooks, b) {
  if (b < 0) {                                         // count-in: first pose of the first step, bouncing
    const r = movePose(hooks[0].move, 0);
    r.lift = 0;
    r.bounce = 0.025 * Math.abs(Math.sin(Math.PI * b));
    return r;
  }
  const h = hookAt(hooks, b);
  const r = movePose(h.move, (b - h.start) / h.move.beats);
  const left = h.start + h.len - b, nx = hooks[hooks.indexOf(h) + 1];
  if (left < 0.4 && nx) {
    const p = movePose(nx.move, 0), t = 1 - left / 0.4;
    for (let i = 0; i < 33; i++) for (let c = 0; c < 3; c++) r.P[i][c] += (p.P[i][c] - r.P[i][c]) * t;
    r.lift += (p.lift - r.lift) * t;
  }
  return r;
}
const ALL_VIS = new Array(33).fill(1);
const toV3 = (P) => P.map((p) => new V3(p[0], p[1], p[2]));

// stick-figure pictogram of a step (its most extreme pose, with the opposite one faint), mirrored like the view
const BONES = [[11, 12], [11, 23], [12, 24], [23, 24], [11, 13], [13, 15], [12, 14], [14, 16], [23, 25], [25, 27], [24, 26], [26, 28]];
function pictoFrames(mv) {
  const n = mv.fpc;
  const mean = [15, 16, 27, 28].map((k) => [0, 1, 2].map((c) => mv.frames.reduce((s, f) => s + f[k][c], 0) / n));
  let best = 0, bi = 0;
  mv.frames.forEach((f, i) => {
    const d = [15, 16, 27, 28].reduce((s, k, m) => s + Math.hypot(f[k][0] - mean[m][0], f[k][1] - mean[m][1]), 0);
    if (d > best) { best = d; bi = i; }
  });
  return [bi, (bi + Math.floor(n / 2)) % n];
}
function drawPicto(cv, mv, color = "#ffffff") {
  const g = cv.getContext("2d"), W = cv.width, H = cv.height;
  g.clearRect(0, 0, W, H);
  const [k1, k2] = pictoFrames(mv);
  const s = H / 2.05, cx = W / 2, cy = H * 0.47;
  const draw = (f, alpha, lw) => {
    g.globalAlpha = alpha; g.lineCap = "round"; g.lineWidth = lw;
    for (const [a, b] of BONES) {
      g.strokeStyle = a % 2 ? "#ff6fd8" : "#5ef0ff";
      if (a === 11 && b === 12 || a === 23 && b === 24 || a === 11 && b === 23 || a === 12 && b === 24) g.strokeStyle = color;
      g.beginPath();
      g.moveTo(cx - f[a][0] * s, cy - f[a][1] * s);
      g.lineTo(cx - f[b][0] * s, cy - f[b][1] * s);
      g.stroke();
    }
    const hx = cx - (f[7][0] + f[8][0]) / 2 * s, hy = cy - (f[7][1] + f[8][1]) / 2 * s;
    g.fillStyle = color; g.beginPath(); g.arc(hx, hy, lw * 1.25, 0, 6.29); g.fill();
  };
  draw(mv.frames[k2], 0.22, H / 22);
  draw(mv.frames[k1], 1, H / 18);
  g.globalAlpha = 1;
}
const pictoCache = {};
function picto(mv) {
  if (!pictoCache[mv.id]) {
    const c = document.createElement("canvas");
    c.width = 192; c.height = 184;
    drawPicto(c, mv);
    pictoCache[mv.id] = c;
  }
  return pictoCache[mv.id];
}
function pictoImg(mv, cls = "picto") {
  const c = document.createElement("canvas");
  c.width = 192; c.height = 184; c.className = cls;
  c.getContext("2d").drawImage(picto(mv), 0, 0);
  return c;
}

// ---------------------------------------------------------------- live pose from the camera
const state = {
  cat: CFG.cat || save.settings.cat || "mix", layout: save.settings.layout || CFG.layout,
  scene: save.settings.scene || "auto", pip: save.settings.pip !== false, weight: save.settings.weight || 65,
  gfx: CFG.gfx || save.settings.gfx || "high", secs: CFG.secs || save.settings.secs || 48,
  render: CFG.render || save.settings.render || "auto",
  guideX: 0, playerX: 0, phase: "gate",
};
if (q.get("layout")) state.layout = CFG.layout;
if (!CATS.find((c) => c.id === state.cat)) state.cat = "mix";
let latest = null, lastSeq = null, lastSeen = -9, poseCount = 0, lastSampleT = -Infinity;
const filt = Array.from({ length: 99 }, () => new OneEuro());
let playerView = null;
const VIDEO = videoBase(base, q);
const feed = G.feed = openPoseFeed(base, CFG.cam, (data) => {
  const d = JSON.parse(data);
  G.events += 1;
  if (d.seq === lastSeq) return;
  lastSeq = d.seq;
  const p = d.poses && d.poses[0];
  if (p && p.image && p.image.length === 33) G.pose2d = { uv: p.image, t: performance.now() / 1000 };   // overlays
  if (!p || !p.world || p.world.length !== 33 || !p.image || !plausible(p.image)) return;
  const t = performance.now() / 1000;
  lastSeen = t;
  poseCount += 1;
  const P = p.world.map((w) => [w[0], -w[1], -w[2]]);     // MediaPipe world -> viewer axes
  const vis = p.image.map((im) => im[3]);
  latest = { P, vis, uv: p.image.map((im) => [im[0], im[1]]), t };
  playerView = { P: P.map((w, i) => new V3(filt[3 * i].filter(w[0], t, 2.5, 0.6), filt[3 * i + 1].filter(w[1], t, 2.5, 0.6),
    filt[3 * i + 2].filter(w[2], t, 2.5, 0.6))), vis };
  if (state.phase === "play" && music) {
    const tc = captureTime(d) - 0.01;
    lastSampleT = Math.max(lastSampleT, tc);
    scoreSample(tc, P, vis);
  }
});
// when the camera took the picture, on the audio clock. Server time -> audio time by the smallest (audio now - server
// send time) of the last few seconds: a busy page that handles messages late only adds to it, so the minimum is the
// real offset (plus the network delay)
const clk = [];
function captureTime(d) {
  const now = music.now();
  if (!d.t) return now - 0.06;
  clk.push([now, now - d.t]);
  while (clk.length > 1 && now - clk[0][0] > 4) clk.shift();
  let off = Infinity;
  for (const c of clk) off = Math.min(off, c[1]);
  return (d.tc || d.t) + off;
}
const seen = () => performance.now() / 1000 - lastSeen < 0.8;
// a real dancer, not a false detection (a picture on a monitor, a poster): shoulders and hips clearly seen,
// shoulders above the hips, the torso within about 50 degrees of upright, and not tiny
function plausible(im) {
  if (Math.min(im[11][3], im[12][3], im[23][3], im[24][3]) < 0.6) return false;
  const dy = (im[23][1] + im[24][1] - im[11][1] - im[12][1]) / 2, dx = Math.abs(im[23][0] + im[24][0] - im[11][0] - im[12][0]) / 2;
  return dy > 0 && dx < 1.2 * dy && Math.hypot(dx, dy) > 0.06;
}
function bodyCheck() {
  if (!latest || !seen()) return { person: false, full: false, size: 0 };
  const { uv, vis } = latest;
  const need = [0, 11, 12, 15, 16, 23, 24, 27, 28];
  const full = need.every((i) => vis[i] >= 0.5) && uv[0][1] > 0.02 && Math.max(uv[27][1], uv[28][1]) < 0.985;
  const size = Math.max(uv[27][1], uv[28][1]) - uv[0][1];
  return { person: true, full, size };
}

// ---------------------------------------------------------------- hand gestures
const gest = { since: { both: null, left: null, right: null }, armed: true, lockUntil: 0 };
function hands() {
  // from the last pose; a short gap in poses (under a second) keeps the hold going
  if (!latest || performance.now() / 1000 - latest.t > 1.0) return null;
  const { uv, vis } = latest, nose = uv[0][1];
  const up = (w) => vis[w] >= 0.5 && uv[w][1] < nose - 0.03;
  return { left: up(15), right: up(16) };
}
// hold a hand (or both) up for HOLD_S to fire an action; then all hands must come down before the next one
function gestures(actions) {
  const h = hands() || { left: false, right: false };
  const now = performance.now() / 1000;
  const locked = now < gest.lockUntil;
  if (!h.left && !h.right) gest.armed = true;
  const want = { both: h.left && h.right, left: h.left && !h.right, right: h.right && !h.left };
  G.hands = { left: h.left, right: h.right, armed: gest.armed, locked };
  const held = {};
  for (const k of ["both", "left", "right"]) {
    const on = want[k] && gest.armed && !locked && !!actions[k];
    if (!on) gest.since[k] = null;
    else if (gest.since[k] === null) gest.since[k] = now;
    held[k] = gest.since[k] === null ? 0 : now - gest.since[k];
  }
  const meter = (id, v) => {
    const el = $(id);
    el.classList.toggle("hidden", v <= 0.05);
    el.querySelector(".arc").style.strokeDashoffset = String(276.5 * (1 - Math.min(1, v / HOLD_S)));
  };
  meter("handBoth", held.both); meter("handL", held.left); meter("handR", held.right);
  for (const k of ["both", "left", "right"]) {
    if (held[k] >= HOLD_S) {
      gest.since = { both: null, left: null, right: null };
      gest.armed = false; G.gesture = k;
      if (music) music.sfx("tick");
      actions[k]();
      break;
    }
  }
}
function hideMeters() { for (const id of ["handBoth", "handL", "handR"]) $(id).classList.add("hidden"); }

// ---------------------------------------------------------------- screens
function show(id) {
  for (const s of ["gate", "menu", "ready", "results", "book", "library"]) $(s).classList.toggle("hidden", s !== id);
  $("hud").classList.toggle("hidden", !(id === "hud"));
  document.body.classList.toggle("menuMode", id !== "hud");
}
function toast(msg, ms = 1800) {
  const t = $("toast");
  t.textContent = msg; t.classList.add("show");
  clearTimeout(toast.h); toast.h = setTimeout(() => t.classList.remove("show"), ms);
}
function setScene(id, flash = false) {
  if (state.scene !== "auto") id = state.scene;
  if (flash) { $("flash").style.opacity = "0.85"; setTimeout(() => { $("flash").style.opacity = "0"; }, 120); }
  if (G.scene !== id) stage.set(id);
  G.scene = id;
}
const GRADIENTS = { mix: "#ff3fd0,#3a0ca3", bollywood: "#ff9a3c,#c2185b", south: "#ffcc33,#2e7d32", global: "#3fe8ff,#3a2a8a",
  reels: "#ff5fa2,#7b2ff7", street: "#ff3f3f,#1a1a2e" };
const CAT_SCENE = { mix: "neon", bollywood: "disco", south: "city", global: "space", reels: "studio", street: "city" };
const catIdx = () => Math.max(0, CATS.findIndex((c) => c.id === state.cat));

function renderProfile() {
  const L = levelOf(save.xp), st = streak(), todayN = save.days[today()] || 0, goal = Math.min(1, todayN / 3);
  const nLearned = ALL.filter((m) => learned(m.id)).length;
  const peak = save.peakTier ? tierOf(save.peakTier) : null;
  $("profile").innerHTML = `
    <div class="stat"><b>👤 ${esc(CFG.player || "guest")}</b>${CFG.player ? "player" : "not saved"}<br>
      <button class="small" data-next-player style="margin-top:4px">Next player</button></div>
    <div><div class="lvl">LEVEL ${L.level}</div><div class="xp"><i style="width:${100 * L.into / L.need}%"></i></div>
      <div style="font-size:12px;color:var(--muted);margin-top:3px">${L.into} / ${L.need} XP</div></div>
    <div class="stat"><b>📒 ${nLearned}/${ALL.length}</b>steps learned</div>
    <div class="stat"><b style="color:${peak ? peak.color : "inherit"}">${peak ? peak.name : "—"}</b>top tier</div>
    <div class="stat"><b>${st ? "🔥 " + st : "—"}</b>day streak</div>
    <div class="stat"><b>${Math.round(save.kcal)}</b>kcal total</div>
    <div class="ring"><svg viewBox="0 0 100 100"><circle cx="50" cy="50" r="44" class="track"/><circle cx="50" cy="50" r="44" class="arc"
      style="stroke:var(--green);stroke-dashoffset:${276.5 * (1 - goal)}"/></svg><span>${Math.min(todayN, 3)}/3</span></div>
    <div class="stat" style="text-align:left">today's<br>goal</div>`;
}
document.addEventListener("click", (e) => { if (e.target.closest && e.target.closest("[data-next-player]")) leaveToPlay(); });
function catPicto(c) {
  const p = pool(c.id);
  const lrn = p.filter((m) => learned(m.id)).sort((a, b) => b.tier - a.tier);
  return lrn[0] || p.find((m) => m.tier === 2) || p[0];
}
function renderMenu() {
  renderProfile();
  const sel = catIdx();
  $("carousel").innerHTML = "";
  CATS.forEach((c, i) => {
    if (Math.abs(i - sel) > 2) return;
    const p = pool(c.id), nl = p.filter((m) => learned(m.id)).length, best = save.bests[c.id];
    const tiers = [1, 2, 3, 4].map((t) => `<i style="background:${tierOf(t).color};opacity:${p.some((m) => m.tier === t) ? 1 : 0.2}"></i>`).join("");
    const d = document.createElement("div");
    d.className = "card" + (i === sel ? " sel" : "");
    d.style.background = `linear-gradient(160deg, ${GRADIENTS[c.id] || "#444,#222"})`;
    const starHtml = [0, 1, 2].map((k) => `<span class="${best && best.stars > k ? "on" : ""}">★</span>`).join("");
    d.innerHTML = `<h3>${c.label}</h3><div class="tag">${c.about}</div>
      <div class="pictoSlot"></div>
      <div class="stars">${starHtml}</div>
      <div class="best">${best ? `Best ${best.score.toLocaleString()} · top tier <b style="color:${tierOf(best.peak || 1).color}">${tierOf(best.peak || 1).name}</b>` : "Not played yet"}</div>
      <div class="meta"><span>📒 ${nl}/${p.length} learned</span><span class="tiers">${tiers}</span></div>
      ${!best && catUnlocked(c) ? '<div class="new">NEW</div>' : ""}
      ${catUnlocked(c) ? "" : `<div class="lock"><big>🔒</big>Reach <b style="color:${tierOf(c.unlock_tier).color}">${tierOf(c.unlock_tier).name}</b> in any round to unlock</div>`}`;
    const pm = catPicto(c);
    if (pm) d.querySelector(".pictoSlot").appendChild(pictoImg(pm));
    d.onclick = () => { if (i === sel) chooseCat(); else selectCat(i); };
    $("carousel").appendChild(d);
  });
  $("menuHint").innerHTML = `Raise your <b>left</b> or <b>right</b> hand to browse · <b>both hands</b> to play<br>
    or use ← → and Enter · <b>B</b> step book`;
  const sceneOpts = ['<option value="auto">Auto (climbs with the tier)</option>'].concat(SCENES.map((s) => `<option value="${s.id}">${s.label}</option>`)).join("");
  if (CFG.launcher) {                                  // the Play page chose everything: show it, do not ask again
    const gfx = rtx.active ? `RTX stage${CFG.rtxAvatar ? " · " + CFG.rtxAvatar[0].toUpperCase() + CFG.rtxAvatar.slice(1) + " (photoreal)" : ""}`
      : state.render === "browser" ? "browser graphics" : (rtx.status || "RTX stage: connecting…");
    const retry = state.render !== "browser" && !rtx.active && !rtx.starting && !rtx.taken;
    $("settings").innerHTML = `
      <div class="launchInfo"><b>${gfx}</b>${retry ? ' <button id="rtxRetry" class="small">↻ Retry RTX</button>' : ""}<br>
      Camera ${CFG.cam + 1} · round ${state.secs} s · ${CFG.split ? "no avatar: split screen" : `guide ${state.layout === "side" ? "beside you" : "over you"}`}
      ${CFG.venue ? " · " + CFG.venue.replace(/_/g, " ") : ""}<br>
      🎵 ${!yt ? "" : yt.ok ? `YouTube songs for ${ALL.filter((m) => yt.usable(SONGS[m.id])).length} of ${ALL.length} steps`
        : G.ytOk === false ? "YouTube not reachable from this browser: the game's music" : "YouTube: loading…"}${clips && clips.count ? ` · ${clips.count} local clips` : ""}
      ${/^\d+\.\d+\.\d+\.\d+$/.test(location.hostname) ? '<br><b style="color:#ffb37a">Opened by IP: most YouTube songs will not play. Open the game by the server's name instead (README: Songs).</b>' : ""}
      · <a href="songs.html" target="_blank" style="color:var(--accent,#7fe0ff)">Song sync</a><br>
      <a id="toPlay" href="../play/index.html" style="color:var(--accent,#7fe0ff)">Change on the Play page</a> ·
      <button id="bookBtn" class="small">📒 Step book</button></div>`;
    $("bookBtn").onclick = openBook;
    $("toPlay").onclick = (e) => { e.preventDefault(); leaveToPlay(); };
    if (retry) $("rtxRetry").onclick = retryRtx;
    return;
  }
  $("settings").innerHTML = `
    <label>Round length <select id="setSecs">${[35, 50, 75, 100, state.secs].filter((v, i, a) => a.indexOf(v) === i).sort((a, b) => a - b)
      .map((v) => `<option value="${v}">${v} s</option>`).join("")}</select></label>
    <label>Guide <select id="setLayout"><option value="ghost">Overlaid on you</option><option value="side">Side by side</option></select></label>
    <label>Scene <select id="setScene">${sceneOpts}</select></label>
    <label>Graphics <select id="setGfx"><option value="rtx">RTX stage (Isaac Sim)</option><option value="high">Browser, high</option><option value="low">Browser, low (faster)</option></select></label>
    <label>Camera picture <input type="checkbox" id="setPip"></label>
    <label>Body weight (kg) <input type="number" id="setKg" min="30" max="200" style="width:64px"></label>
    <label><button id="bookBtn" class="small">📒 Step book</button><span style="color:var(--muted)">Camera ${CFG.cam + 1} · ${G.avatar || ""}</span></label>`;
  $("setSecs").value = String(state.secs);
  $("setLayout").value = state.layout; $("setScene").value = state.scene; $("setPip").checked = state.pip; $("setKg").value = state.weight;
  $("setSecs").onchange = (e) => { state.secs = +e.target.value; persistSettings(); };
  $("setLayout").onchange = (e) => { state.layout = e.target.value; applyLayout(); persistSettings(); };
  $("setScene").onchange = (e) => { state.scene = e.target.value; setScene(CAT_SCENE[state.cat]); persistSettings(); };
  $("setPip").onchange = (e) => { state.pip = e.target.checked; updatePip(); persistSettings(); };
  $("setGfx").value = rtx.active ? "rtx" : state.gfx;
  $("setGfx").onchange = async (e) => {
    const v = e.target.value;
    if (v === "rtx") { state.render = "isaac"; persistSettings(); if (!rtx.active && !(await startRtx(true))) $("setGfx").value = state.gfx; return; }
    state.render = "browser"; state.gfx = v; stopRtx();
    renderer.setPixelRatio(pixelRatio(state.gfx)); fit(); persistSettings();
  };
  $("setKg").onchange = (e) => { state.weight = Math.max(30, Math.min(200, +e.target.value || 65)); persistSettings(); };
  $("bookBtn").onclick = openBook;
}
function persistSettings() {
  save.settings = { cat: state.cat, layout: state.layout, scene: state.scene, pip: state.pip, weight: state.weight,
    gfx: state.gfx, secs: state.secs, render: CFG.render ? save.settings.render : state.render };
  storeSave();
}
function updatePip() {
  const pip = $("pip");
  $("pipBox").classList.toggle("hidden", !state.pip || CFG.split);
  if (state.pip && !CFG.split && !pip.src) pip.src = `${VIDEO}/stream/${CFG.cam}`;
  if (CFG.split && !$("camBig").src) $("camBig").src = `${VIDEO}/stream/${CFG.cam}?raw=1`;   // full size for the big view
}
function selectCat(i) {
  const n = CATS.length;
  state.cat = CATS[(i + n) % n].id;
  persistSettings();
  if (music) music.sfx("whoosh");
  setScene(CAT_SCENE[state.cat]);
  renderMenu();
  startPreview();
  if (clips) clips.first = songOrder();
}
function chooseCat() {
  const c = catOf(state.cat);
  if (!catUnlocked(c)) {
    toast(`Reach ${tierOf(c.unlock_tier).name} in any round to unlock ${c.label}`);
    if (music) music.sfx("miss");
    return;
  }
  goReady();
}
// the menu: the guide shows steps of the chosen style, 8 beats each, to a preview of the music
let preview = null;
function startPreview() {
  if (!music) return;
  const p = pool(state.cat).slice().sort((a, b) => a.tier - b.tier || a.id.localeCompare(b.id));
  const pick = p.filter((m, i) => i % Math.max(1, Math.floor(p.length / 6)) === 0).slice(0, 6);
  const bpm = 104;
  let start = 0;
  preview = pick.map((m) => { const h = { move: m, start, len: 8, tier: m.tier }; start += 8; return h; });
  preview.beats = start;
  music.setVolume(0.35);
  music.setEnergy(0.25);
  music.play({ bpm, style: pick[0] ? pick[0].style : "house", seed: state.cat, countIn: 0 });
  rtxRound();
}

function goMenu() {
  state.phase = "menu"; G.phase = "menu";
  if (rtx.active) syncClock();
  document.body.classList.remove("fever");
  show("menu");
  hideMeters();
  setScene(CAT_SCENE[state.cat]);
  renderMenu();
  startPreview();
  loadLibrary();
}
function goReady() {
  loadSongs();                                        // changes from the Song sync page
  if (clips) clips.list().then(() => clips.analyseAll((id) => (MOVES[id] ? MOVES[id].natural_bpm : 110), songOrder()));   // new songs
  state.phase = "ready"; G.phase = "ready";
  const c = catOf(state.cat);
  $("readyTitle").textContent = c.label;
  $("readyRoutine").innerHTML = `About ${state.secs} seconds · a new step every 10-15 s, sooner when you nail it<br>
    <span class="tierLine">${TIERS.map((t) => `<b style="color:${t.color}">${t.name} ×${t.mult}</b>`).join(" → ")}</span><br>
    You start EASY. Nail a step and the next one is harder (more points); miss it and the next is easier.`;
  show("ready");
  setScene(TIER_SCENES[1][0]);
  rtxRound();
  if (CFG.nogesture) setTimeout(startRound, 300);
}

// ---------------------------------------------------------------- the round
let round = null;
function pickStep(cat, tier, used) {
  // a step not danced in this round: the wanted tier of this style first, then a guest step of that tier from
  // another style, then the nearest tiers (this style, then any); a repeat only when everything has been danced
  const near = [tier - 1, tier + 1, tier - 2, tier + 2, tier - 3, tier + 3].filter((t) => t >= 1 && t <= 4);
  const tries = [[pool(cat), [tier]], [ALL, [tier]], [pool(cat), near], [ALL, near]];
  let p = [];
  for (const [src, tiers] of tries) {
    for (const t of tiers) {
      p = src.filter((m) => m.tier === t && !used.has(m.id));
      if (p.length) break;
    }
    if (p.length) break;
  }
  if (!p.length) p = ALL.filter((m) => m.tier === tier);
  // never danced before first (any order), then the one danced longest ago
  const never = p.filter((m) => !save.steps[m.id]);
  const last = (m) => (save.steps[m.id] && save.steps[m.id].last) || 0;
  const move = never.length ? never[Math.floor(Math.random() * never.length)] : p.slice().sort((a, b) => last(a) - last(b))[0];
  save.steps[move.id] = Object.assign({ best: 0, plays: 0 }, save.steps[move.id], { last: Date.now() });
  storeSave();
  return { move, guest: !(cat === "mix" || move.cats.includes(cat)) };
}
function makeHook(i, start, tier, pick, maxBeats = Infinity) {
  const m = pick.move, unit = Math.max(4, m.beats), bpm = stepBpm(m);
  const len = Math.max(2 * unit, Math.min(hookBeats(m, bpm), Math.floor(maxBeats / unit) * unit));
  return { i, move: m, start, len, bpm, spb: 60 / bpm, tier: m.tier,
    want: tier, guest: pick.guest, pts: 0, judged: 0, seen: 0, wins: [], decided: false, early: false, acc: null };
}
// seconds of song from the round's first beat to beat b
const songTime = (b) => music.timeOfBeat(b) - music.timeOfBeat(0);
// a full cycle (and at least 8 beats) danced at MATCH_ACC: the step is nailed
function nailed(h) {
  const need = Math.max(4, Math.ceil(Math.max(8, h.move.beats) / SC.JUDGE_BEATS));
  if (h.wins.length < need) return false;
  return h.wins.slice(-need).reduce((a, b) => a + b, 0) / (100 * need) >= MATCH_ACC;
}
function publishHooks() {
  G.hooks = round.hooks.map((h) => ({ id: h.move.id, start: h.start, len: h.len, tier: h.tier, bpm: h.bpm, acc: h.acc, early: h.early }));
}
// the round's camera video, recorded by the server for the player's account
function recordCall(body) {
  return fetch(`${base}/game/record`, { method: "POST", body: JSON.stringify(body), headers: { "Content-Type": "application/json" }, keepalive: true })
    .then((r) => r.json()).catch(() => null);
}
addEventListener("pagehide", () => { if (G.roundId && state.phase === "play") recordCall({ action: "stop", round_id: G.roundId }); });
function startRound() {
  G.roundId = `${Date.now()}`;
  G.video = null;
  G.poseVideo = null;
  if (CFG.player) recordCall({ action: "start", player: CFG.player, round_id: G.roundId }).then((r) => { if (r && r.video) { G.video = r.video; G.poseVideo = r.pose_video; } });
  const used = new Set();
  const first = makeHook(0, 0, 1, pickStep(state.cat, 1, used));
  used.add(first.move.id);
  round = { cat: state.cat, budget: state.secs, hooks: [first], used, buckets: {}, next: 0, score: 0, combo: 0, maxCombo: 0,
    perfectRun: 0, maxPerfectRun: 0, accPts: 0, accN: 0, counts: { PERFECT: 0, GREAT: 0, GOOD: 0, OK: 0, MISS: 0 },
    starsLit: 0, judgements: [], seenWins: 0, lastBeat: -99, lastHook: null, peak: 1, ended: false, endBeat: null, ready: false };
  G.judgements = round.judgements; G.score = 0; G.combo = 0; G.results = null;
  publishHooks();
  state.phase = "play"; G.phase = "play";
  show("hud");
  hideMeters();
  $("cards").innerHTML = "";
  addCard(first);
  $("score").textContent = "0"; $("comboN").textContent = "0"; $("combo").classList.remove("hot");
  setMult(1, false);
  setTier(1, false);
  $("starfill").style.width = "0%";
  document.querySelectorAll("#starbar .mk").forEach((m) => m.classList.remove("on"));
  $("tierBanner").className = "hidden";
  setScene(TIER_SCENES[1][0]);
  music.setVolume(0.8);
  music.setEnergy(0.35);
  first.clip = clipFor(first);
  first.song = first.clip ? null : songFor(first.move);
  np.key = null;
  G.recT0 = music.now();                              // the recordings start now (server camera, avatar, sound)
  if (yt) yt.log = [];
  avatarRec.start();
  soundRec.start();
  if (first.song) startWithSong(first);
  else {
    music.play({ bpm: first.bpm, style: first.move.style, seed: first.move.id, countIn: 8, clip: first.clip });
    first.seg = music.segs[0];
    round.ready = true;
  }
  rtxRound({ tier: 1 });
}
// the first step has a YouTube song: start it, measure when its downbeat comes, and put the round's first beat there
// (the 8-beat count-in runs over the song's lead-in). No steady song within 7 s: the game's music.
async function startWithSong(h) {
  const r = round, cin = 8 * (60 / h.bpm);
  music.stop(0.3);
  $("bigCount").className = "";
  $("bigCount").innerHTML = `<small>♪ ${esc(h.song.title || "the song")}…</small>`;
  const c = yt.cue(h.song, music.now() + cin + 1.6);
  let arr = null;
  const t0 = performance.now();
  while (c && performance.now() - t0 < 7000 && round === r && c.state === "cueing") {
    await new Promise((res) => setTimeout(res, 100));
    arr = yt.arrival(c);
    if (arr !== null && c.arrivals.length >= 9 && (c.steady = (c.steady || 0) + 1) >= 10) break;   // ~1 s of steady play
    if (!c.deck.playing()) c.steady = 0;
  }
  if (round !== r) { if (c) yt.cancel(c); return; }
  if (!c || arr === null || c.state !== "cueing") {
    if (c) yt.cancel(c);
    G.errors.push(`song for ${h.move.id} did not start: game music`);
    h.song = null;
    music.play({ bpm: h.bpm, style: h.move.style, seed: h.move.id, countIn: 8, clip: h.clip });
  } else {
    let beat0 = arr;
    if (beat0 - cin < music.now() + 0.15) {           // the song came late: count in from now, move the song to it
      beat0 = music.now() + 0.15 + cin;
      c.deck.seek(h.song.beat - (beat0 - music.now()));
    }
    music.play({ bpm: h.bpm, style: h.move.style, seed: h.move.id, countIn: 8, yt: h.song, t0: beat0 - cin });
    h.ytCue = c;
    yt.go(c, beat0, { audibleAt: beat0 - cin });
  }
  h.seg = music.segs[0];
  r.ready = true;
  rtxRound({ tier: 1 });
}
// every 100 ms: the YouTube players (fades, drift), and each coming step's song lined up with its first beat
let ytSent = 0;
setInterval(() => {
  if (!yt || !yt.ok || !music) return;
  yt.tick(0.1);
  const r = round;
  if (!r || !r.ready || r.ended) return;
  const now = music.now();
  r.hooks.forEach((h, i) => {
    const c = h.ytCue;
    if (!c || !h.seg) return;
    if (c.state === "live") {
      // about a second in: put the step's beats exactly on the song (a short stall after the line-up leaves it a little
      // behind); once, and only while the step is young, so the guide hardly moves
      const since = now - Math.max(c.start, c.joinedLate || 0);
      if (!h.reanchored && since > 0.7 && since < 2.5) {
        const off = yt.offset(c);
        if (off !== null) {
          h.reanchored = true;
          if (Math.abs(off) > 0.05 && Math.abs(off) < 0.6) {
            const before = h.seg.t;
            music.shiftSegment(h.seg, h.seg.t - off);
            yt.moved(c, h.seg.t - before);
            h.shift = +((h.shift || 0) + h.seg.t - before).toFixed(3);
            rtxRound();
          }
        }
      }
      // the next step has no song (or its song failed): this one fades out over the change
      const nx = r.hooks[i + 1];
      if (nx && !c.releasing && !(nx.ytCue && nx.ytCue.state !== "failed" && nx.ytCue.state !== "done")) {
        c.releasing = true;
        yt.release(c, music.timeOfBeat(nx.start));
        if (yt.cur === c) yt.cur = null;
      }
      return;
    }
    if (c.state !== "cueing") return;
    const prev = music.segs[music.segs.indexOf(h.seg) - 1];
    const natural = prev ? prev.t + (h.seg.b - prev.b) * prev.spb : h.seg.t;
    const arr = yt.arrival(c);
    if (arr !== null && now < natural - 0.3) {
      if (Math.abs(arr - natural) > 0.6 && !c.seekedOnce) {     // far off: move the video, then measure again
        c.deck.seek(h.song.beat - (natural - now)); c.arrivals.length = 0; c.seekedOnce = true;
      } else {
        music.shiftSegment(h.seg, arr);                         // near: move the step's first beat onto the song's
        h.shift = +(h.seg.t - natural).toFixed(3);
        if (Math.abs(h.seg.t - ytSent) > 0.02) { ytSent = h.seg.t; rtxRound(); }
      }
    }
    if (now >= h.seg.t - 0.04) {
      // only a song that is really playing (and was measured) goes live. Not ready yet: the step starts with the game's
      // music and the song joins in step as soon as it plays (within 6 s and with 4 s of the step left), else never
      const T = h.lateT ?? h.seg.t, left = music.timeOfBeat(h.start + h.len) - now;
      if (c.deck.playing() && c.arrivals.length >= 3 && h.lateT === undefined) yt.go(c, h.seg.t);
      else if (c.deck.playing() && h.lateT !== undefined && left > 4) {
        yt.join(c, T); h.seg.yt = h.song; h.joined = true;
      } else if (h.lateT === undefined) {
        h.lateT = h.seg.t; h.seg.yt = null;                     // the game's music for now
        if (yt.cur && yt.cur !== c && yt.cur.state === "live") { yt.release(yt.cur, now + 0.3, 0.6); yt.cur = null; }
      }
      else if (now - T > 6 || left <= 4) {
        yt.cancel(c); h.song = null; G.errors.push(`song for ${h.move.id} not ready: game music`);
      }
    }
  });
}, 100);
function ytStalled(c, why) {                         // the live song stalled: the game's music takes over this step
  const h = round && round.hooks.find((x) => x.ytCue === c);
  if (h) { if (h.seg) h.seg.yt = null; h.song = null; }
  G.errors.push(`youtube ${c.song.yt}: ${why}`);
}
function ytFailed(c, err) {                           // not embeddable, removed, blocked: this step gets the game's music
  const h = round && round.hooks.find((x) => x.ytCue === c);
  if (h) { if (h.seg) h.seg.yt = null; h.song = null; }
  G.errors.push(`youtube ${err.id}: error ${err.code}`);
  if (state.phase === "play") toast(`That song cannot play here (YouTube error ${err.code}): the game's music instead`, 2600);
}

function addCard(h) {
  const d = document.createElement("div");
  d.className = "pcard";
  d.style.borderColor = tierOf(h.tier).color;
  d.appendChild(pictoImg(h.move, ""));
  const lab = document.createElement("div");
  lab.innerHTML = `<b style="color:${tierOf(h.tier).color}">${tierOf(h.tier).name}</b><br>${h.move.label}`;
  d.appendChild(lab);
  $("cards").appendChild(d);
  h.card = d;
}

// the next step: chosen DECIDE_AHEAD beats before the current one ends (or as soon as it is nailed), from how the
// player did so far; the round ends instead when too little of its time is left for another step
function decide(h, early = false) {
  h.decided = true;
  const r = round;
  const unit = Math.max(4, h.move.beats), bNow = music.beat();
  if (h.start + h.len < bNow + 3) {                   // decided late (a busy page): keep dancing this step a bit longer
    h.len = Math.ceil((bNow + 3 - h.start) / unit) * unit;
    publishHooks();
  }
  const acc = h.judged ? h.pts / (100 * h.judged) : 0;
  h.accAtDecision = acc;
  const left = r.budget - songTime(h.start + h.len);
  if (left < MIN_STEP_S) {                            // that was the last one
    r.endBeat = h.start + h.len;
    music.setEnd(r.endBeat);
    rtxRound();
    announce(early ? "nailedLast" : "final", h, null);
    return;
  }
  const want = SC.nextTier(h.tier, acc);
  const pick = pickStep(r.cat, want, r.used);
  const maxBeats = left / (60 / stepBpm(pick.move));
  const nh = makeHook(r.hooks.length, h.start + h.len, want, pick, maxBeats);
  r.used.add(nh.move.id);
  r.hooks.push(nh);
  nh.clip = clipFor(nh);
  nh.song = nh.clip ? null : songFor(nh.move);
  nh.seg = music.addSegment({ beat: nh.start, bpm: nh.bpm, style: nh.move.style, seed: nh.move.id, clip: nh.clip, yt: nh.song });
  if (nh.song) {                                      // pre-roll its YouTube song (muted) to land on the step's first beat
    nh.ytCue = yt.cue(nh.song, nh.seg.t);
    if (!nh.ytCue) { nh.seg.yt = null; nh.song = null; }
  }
  addCard(nh);
  publishHooks();
  rtxRound();
  announce(nh.tier > h.tier ? "up" : nh.tier < h.tier ? "down" : "stay", h, nh, early);
}
function announce(kind, h, nh, early = false) {
  const el = $("tierBanner");
  const t = nh ? tierOf(nh.tier) : null;
  let head = { up: "▲ LEVEL UP!", stay: nh && nh.tier === 4 ? "💥 STAY HEAVY!" : "● KEEP IT UP", down: "▼ EASIER ONE",
    final: "LAST ONE, FINISH STRONG!", nailedLast: "✔ NAILED IT! LAST BARS" }[kind];
  if (early && nh) head = `✔ NAILED IT! ${nh.tier > h.tier ? "▲ " : ""}NEXT STEP`;
  el.innerHTML = `<div class="h">${head}</div>` + (nh ? `<div class="t" style="color:${t.color}">${t.name} ×${t.mult}</div>
    <div class="m">next: <b>${nh.move.label}</b>${nh.guest ? " <small>(guest step)</small>" : ""}</div>` : "");
  el.className = `show ${kind === "nailedLast" ? "up" : kind}${early ? " up" : ""}`;
  clearTimeout(announce.h);
  announce.h = setTimeout(() => { el.className = "hidden"; }, 2600);
  if (kind === "up" || early) { music.sfx("tierup", nh ? nh.tier : 4); confetti.burst(innerWidth / 2, innerHeight * 0.35, 40 + 20 * (nh ? nh.tier : 4), { power: 11 }); rtxEvent("tierup"); }
  else if (kind === "down") music.sfx("tierdown");
  else music.sfx("tierstay");
}

// guide directions at song beat b, for scoring
function guideDirs(b) { return SC.dirs(guideAt(round.hooks, b).P); }

function scoreSample(tc, P, vis) {
  const r = round;
  if (!r || r.ended) return;
  const b = music.beat(tc);
  if (b < 0 || (r.endBeat !== null && b >= r.endBeat)) return;
  const h = hookAt(r.hooks, b);
  if (b >= h.start + h.len) return;                       // past the last known step (should not happen)
  const win = Math.floor(b / SC.JUDGE_BEATS);
  if (win < r.next) return;                               // already judged
  const dp = SC.dirs(P), pv = SC.partVis(vis);
  (r.buckets[win] || (r.buckets[win] = [])).push({ b, dp, pv });
  // live match for the guide's colour: against the guide a moment earlier (typical reaction + camera delay)
  const m = SC.match(dp, guideDirs(b - 0.15 / h.spb), h.move.w, pv);
  G.ghostMatch = G.ghostMatch * 0.75 + m * 0.25;
}

function setMult(m, animate = true) {
  const el = $("mult");
  el.textContent = `×${m}`;
  el.className = `mult m${m}`;
  if (animate) { el.classList.remove("bump"); void el.offsetWidth; el.classList.add("bump"); }
}
function setTier(n, animate = true) {
  const t = tierOf(n);
  const chip = $("tierChip");
  chip.textContent = `${t.name} ×${t.mult}`;
  chip.style.background = t.color;
  if (animate) { chip.classList.remove("bump"); void chip.offsetWidth; chip.classList.add("bump"); }
  document.querySelectorAll("#ladder .rung").forEach((el) => {
    const k = +el.dataset.t;
    el.classList.toggle("on", k === n);
    el.classList.toggle("peak", round && k === round.peak && k !== n);
  });
  G.tier = n;
}
function floatText(html, cls = "judge", color = null) {
  const d = document.createElement("div");
  d.className = cls;
  d.innerHTML = html;
  if (color) d.style.color = color;
  $("judges").appendChild(d);
  setTimeout(() => d.remove(), 1500);
}
function estWindows() {                               // judgements in the whole round (the rest estimated)
  const r = round, last = r.hooks[r.hooks.length - 1];
  const known = r.hooks.reduce((s, h) => s + h.len / SC.JUDGE_BEATS, 0);
  if (r.endBeat !== null) return known;
  return known + Math.max(0, r.budget - songTime(last.start + last.len)) / last.spb / SC.JUDGE_BEATS;
}

function finalize(k) {
  const r = round;
  const h = hookAt(r.hooks, k * SC.JUDGE_BEATS);
  const bucket = r.buckets[k] || [];
  delete r.buckets[k];
  const j = SC.judge(bucket, h.move.w, (beat) => guideDirs(beat), h.spb);
  const [name, , pts, color] = j.level;
  if (j.seen) { r.seenWins += 1; h.seen += 1; }
  const good = ["PERFECT", "GREAT", "GOOD"].includes(name);
  r.combo = good ? r.combo + 1 : 0;
  r.maxCombo = Math.max(r.maxCombo, r.combo);
  r.perfectRun = name === "PERFECT" ? r.perfectRun + 1 : 0;
  r.maxPerfectRun = Math.max(r.maxPerfectRun, r.perfectRun);
  const prevMult = r.mult || 1, mult = SC.multiplier(r.combo), tm = tierOf(h.tier).mult;
  r.mult = mult;
  r.score += Math.round(pts * tm * mult);
  r.accPts += pts; r.accN += 1;
  h.pts += pts; h.judged += 1; h.wins.push(pts);
  r.counts[name] += 1;
  const rec = { k, name, value: +j.value.toFixed(3), seen: j.seen, still: !!j.still, lag: j.lag, samples: bucket.length,
    move: h.move.id, tier: h.tier };
  r.judgements.push(rec);
  // feedback
  const sub = !j.seen ? "<small>can't see you</small>" : j.still ? "<small>keep moving!</small>" : "";
  floatText(`${name}${name === "PERFECT" || name === "GREAT" ? "!" : ""}${sub}`, "judge", color);
  music.sfx(name.toLowerCase());
  if (name === "PERFECT") { confetti.burst(innerWidth / 2, innerHeight * 0.3, 14 + 6 * h.tier, { power: 9, spread: 1.4 }); rtxEvent("perfect"); }
  const sc = $("score");
  sc.textContent = r.score.toLocaleString();
  sc.classList.remove("bump"); void sc.offsetWidth; sc.classList.add("bump");
  $("comboN").textContent = r.combo;
  $("combo").classList.toggle("hot", r.combo >= 8);
  if (mult !== prevMult) {
    setMult(mult, true);
    if (mult > prevMult) { floatText(`×${mult} MULTIPLIER!`, "pop"); music.sfx("combo", mult); }
  }
  if (r.combo > 0 && r.combo % 10 === 0) { floatText(`${r.combo} COMBO!`, "pop"); music.sfx("combo", r.combo / 10); }
  if (r.combo === 8) rtxEvent("fever");
  document.body.classList.toggle("fever", r.combo >= 8);
  music.setEnergy(0.35 + 0.65 * Math.min(1, r.combo / 12));
  // the star bar fills with the points over the whole round
  const fill = r.accPts / (100 * estWindows());
  $("starfill").style.width = `${Math.min(100, 100 * fill)}%`;
  const lit = SC.stars(fill);
  while (r.starsLit < lit) {
    const mk = document.querySelectorAll("#starbar .mk")[r.starsLit];
    mk.classList.add("on");
    r.starsLit += 1;
    music.sfx("star", r.starsLit - 1);
    const box = mk.getBoundingClientRect();
    confetti.burst(box.left + box.width / 2, box.top + 10, 40, { power: 10 });
    floatText(`${"★".repeat(r.starsLit)} STAR!`, "pop");
    rtxEvent("star");
  }
  G.score = r.score; G.combo = r.combo;
  // nailed: end the step at the next whole cycle that leaves time to announce the next one
  if (!h.decided && j.seen && nailed(h)) {
    const unit = Math.max(4, h.move.beats), b = music.beat();
    const len = Math.ceil((b + DECIDE_AHEAD - h.start) / unit) * unit;
    const early = len < h.len;
    if (early) { h.len = len; h.early = true; }
    decide(h, early);
  }
  // a step whose last window is judged: its accuracy is final
  if ((k + 1) * SC.JUDGE_BEATS >= h.start + h.len) {
    h.acc = h.judged ? h.pts / (100 * h.judged) : 0;
    publishHooks();
  }
}

function hudTick(b) {
  const r = round, hooks = r.hooks;
  const h = b < 0 ? hooks[0] : hookAt(hooks, b);
  if (b >= 0 && h !== r.lastHook && b < h.start + h.len) {
    r.lastHook = h;
    G.hook = h.i;
    $("moveName").textContent = h.move.label;
    $("moveName").classList.remove("bump"); void $("moveName").offsetWidth; $("moveName").classList.add("bump");
    $("moveRef").textContent = refText(h.move);
    $("moveCue").textContent = h.move.cues || "";
    $("hookNo").textContent = `STEP ${h.i + 1}`;
    if (h.tier !== G.tier) setTier(h.tier, true);
    if (h.tier > r.peak) r.peak = h.tier;
    if (h.i > 0) {
      const opts = TIER_SCENES[h.tier] || TIER_SCENES[1];
      setScene(opts[h.i % opts.length], true);
      music.sfx("whoosh");
    }
    hooks.forEach((x, i) => x.card && x.card.classList.toggle("done", i < h.i));
  } else if (b < 0) {
    $("moveName").textContent = `First: ${hooks[0].move.label}`;
    $("moveRef").textContent = refText(hooks[0].move);
    $("moveCue").textContent = hooks[0].move.cues || "";
    $("hookNo").textContent = "STEP 1";
  }
  const into = Math.max(0, Math.min(1, (b - h.start) / h.len));
  $("hookFill").style.width = `${100 * into}%`;
  $("hookFill").style.background = tierOf(h.tier).color;
  const nx = hooks[hooks.indexOf(h) + 1];
  const left = h.start + h.len - b;
  $("nextMove").innerHTML = nx && left <= DECIDE_AHEAD ? `next: <b style="color:${tierOf(nx.tier).color}">${nx.move.label}</b> in ${Math.ceil(left)}` :
    !nx && h.decided && left <= DECIDE_AHEAD ? `last step: ${Math.ceil(left)}` : "";
  // decide the next step a few beats before this one ends
  if (b >= 0 && !h.decided && left <= DECIDE_AHEAD) decide(h);
  // big count-in numbers: 3, 2, 1, GO
  const bc = $("bigCount");
  if (b < -3) bc.innerHTML = b < -7.5 ? "" : `<small>Get ready…</small>`;
  else if (b < 0) { bc.className = ""; bc.textContent = String(Math.ceil(-b)); }
  else if (b < 1) { bc.className = "go"; bc.textContent = "GO!"; }
  else bc.textContent = "";
  if (Math.floor(b) !== Math.floor(r.lastBeat) && b < 1 && b >= -3) music.sfx(b >= 0 ? "go" : "tick");
  r.lastBeat = b;
  // time left in the round
  const lastH = hooks[hooks.length - 1];
  const known = r.endBeat !== null ? songTime(r.endBeat) : Math.max(r.budget, songTime(lastH.start + lastH.len));
  const tleft = Math.max(0, known - (b > 0 ? songTime(b) : 0));
  $("timerTxt").textContent = Math.ceil(tleft);
  $("timerArc").style.strokeDashoffset = String(276.5 * (1 - tleft / Math.max(1, known)));
  $("timer").classList.toggle("low", tleft <= 5);
  // lane of pictograms: the current step in the NOW box, the next one coming in
  const nowX = innerWidth * 0.22, step = 140, ppb = 18;
  hooks.forEach((x) => {
    const s0 = x.start, e0 = x.start + x.len;
    let px;
    if (b >= e0) px = nowX - step - (b - e0) * ppb;
    else if (b >= e0 - 0.5) px = nowX - step * (b - (e0 - 0.5)) / 0.5;
    else if (b >= s0) px = nowX;
    else if (b >= s0 - 0.5) px = nowX + step * (s0 - b) / 0.5;
    else px = nowX + step + (s0 - 0.5 - b) * ppb;
    if (!x.card) return;
    x.card.style.left = `${px}px`;
    x.card.style.display = px < -80 || px > innerWidth + 80 ? "none" : "";
  });
  $("lost").classList.toggle("hidden", performance.now() / 1000 - lastSeen < 1.2 || b < 0);
}

function endRound() {
  const r = round;
  r.ended = true;
  state.phase = "results"; G.phase = "results";
  document.body.classList.remove("fever");
  music.stop(1.2);
  if (yt) yt.stop(1.2);
  // the YouTube songs heard, on the recordings' clock: played along when the round's videos are watched
  const songLog = (yt ? yt.log : []).map((e) => ({ yt: e.yt, title: e.title, at: +(e.at - G.recT0).toFixed(3),
    from: +e.from.toFixed(3), until: +((e.until ?? music.now()) - G.recT0).toFixed(3) }));
  G.songLog = songLog;
  for (const h of r.hooks) if (h.acc === null) h.acc = h.judged ? h.pts / (100 * h.judged) : 0;
  const acc = r.accN ? r.accPts / (100 * r.accN) : 0;
  const stars = SC.stars(acc), grade = SC.grade(acc);
  const prev = save.bests[r.cat];
  const pb = !prev || r.score > prev.score;
  const seconds = songTime(r.endBeat !== null ? r.endBeat : r.hooks[r.hooks.length - 1].start + r.hooks[r.hooks.length - 1].len);
  const effort = Math.min(1, 0.35 + acc);
  const kcal = r.hooks.reduce((s, h) => s + MET[h.move.impact || "low"] * 3.5 * state.weight / 200 * (h.len * h.spb / 60), 0) * effort;
  // steps learned / mastered
  const newLearned = [], newMastered = [];
  for (const h of r.hooks) {
    const id = h.move.id, st = save.steps[id] || { best: 0, plays: 0 };
    st.last = Date.now();
    const was = st.best;
    st.plays += 1;
    st.best = Math.max(st.best, +h.acc.toFixed(3));
    save.steps[id] = st;
    if (was < SC.PASS && st.best >= SC.PASS) newLearned.push(h.move);
    if (was < SC.MASTER && st.best >= SC.MASTER) newMastered.push(h.move);
    save.recent = (save.recent || []).filter((x) => x !== id).concat([id]).slice(-30);
  }
  // progress
  const lvBefore = levelOf(save.xp);
  const peakBefore = save.peakTier || 0;
  const xpGain = 20 + stars * 25 + Math.floor(r.score / 150) + (pb ? 25 : 0) + 10 * newLearned.length + 10 * (r.peak - 1);
  save.xp += xpGain;
  save.plays += 1;
  save.kcal += kcal;
  save.peakTier = Math.max(peakBefore, r.peak);
  save.days[today()] = (save.days[today()] || 0) + 1;
  if (pb) save.bests[r.cat] = { score: r.score, stars: Math.max(stars, prev ? prev.stars : 0), acc: +acc.toFixed(3), peak: Math.max(r.peak, prev ? prev.peak || 1 : 1), date: today() };
  else { prev.stars = Math.max(prev.stars, stars); prev.peak = Math.max(prev.peak || 1, r.peak); }
  save.top = (save.top || []).concat([{ cat: r.cat, score: r.score, stars, peak: r.peak, date: today(), ts: Date.now() }])
    .sort((a, b) => b.score - a.score).slice(0, 20);
  const lvAfter = levelOf(save.xp);
  const newBadges = [];
  const award = (id, cond) => { if (cond && !save.badges.includes(id)) { save.badges.push(id); newBadges.push(id); } };
  const catsLearned = new Set(ALL.filter((m) => learned(m.id)).flatMap((m) => m.cats));
  award("first", true);
  award("star3", stars === 3);
  award("fullcombo", r.counts.OK + r.counts.MISS === 0);
  award("onfire", r.maxPerfectRun >= 8);
  award("streak3", streak() >= 3);
  award("legend", grade === "S");
  award("marathon", save.plays >= 10);
  award("heavy", r.peak >= 4);
  award("climber", r.hooks[0].tier === 1 && r.hooks.some((h) => h.tier === 4));
  award("collector10", ALL.filter((m) => learned(m.id)).length >= 10);
  award("allcats", ["bollywood", "south", "global", "reels", "street"].every((c) => catsLearned.has(c)));
  award("kcal50", save.kcal >= 50);
  storeSave();
  const unlockedNow = CATS.filter((c) => c.unlock_tier && peakBefore < c.unlock_tier && save.peakTier >= c.unlock_tier);
  const rank = save.top.filter((x) => x.cat === r.cat).findIndex((x) => x.score === r.score && x.date === today()) + 1;
  const res = { cat: r.cat, score: r.score, acc: +acc.toFixed(3), stars, grade, pb, maxCombo: r.maxCombo, counts: r.counts,
    kcal: +kcal.toFixed(1), xpGain, level: lvAfter.level, levelUp: lvAfter.level > lvBefore.level, badges: newBadges,
    unlocked: unlockedNow.map((c) => c.id), seenWins: r.seenWins, windows: r.accN, peak: r.peak, seconds: +seconds.toFixed(1),
    hooks: r.hooks.map((h) => ({ id: h.move.id, tier: h.tier, acc: +h.acc.toFixed(3), want: h.want, guest: h.guest, early: h.early, beats: h.len,
      song: h.song ? h.song.yt : h.clip ? "clip" : null, bpm: +h.bpm.toFixed(2), shift: h.shift || 0 })),
    learned: newLearned.map((m) => m.id), mastered: newMastered.map((m) => m.id), rank };
  G.results = res;
  rtxRound({ events: ["results"] });
  // the account: accuracy below 40 % credits 90 % of the score; then the leaderboard, then the round's video
  res.credited = res.acc < 0.40 ? Math.round(res.score * 0.9) : res.score;
  G.account = null;
  const rid = G.roundId;
  G.avatarUp = avatarRec.stop();                      // the avatar view: uploaded in the background
  G.soundUp = soundRec.stop();                        // what the player heard (the camera videos play it along)
  G.accountDone = (async () => {
    const stop = CFG.player ? await recordCall({ action: "stop", round_id: rid }) : null;
    if (!CFG.player) return null;
    try {
      const r2 = await fetch(`${base}/game/result`, { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ player: CFG.player, round_id: rid, score: res.score, acc: res.acc, grade: res.grade, peak: res.peak,
          secs: res.seconds, cat: res.cat, steps: res.hooks.map((h) => h.id), songs: G.songLog }) });
      const a = await r2.json();
      a.videos = {};
      if (stop && stop.frames > 0 && G.video) { a.videoUrl = `${base}${G.video}`; a.videos.original = a.videoUrl; }
      if (stop && stop.frames > 0 && G.poseVideo) a.videos.pose = `${base}${G.poseVideo}`;
      G.account = a;
      return a;
    } catch (e) { G.errors.push(`result not saved: ${e.message || e}`); return null; }
  })();
  showResults(res, r, lvBefore, lvAfter);
}

function showResults(res, r, lvBefore, lvAfter) {
  show("results");
  gest.lockUntil = performance.now() / 1000 + LOCK_AFTER_RESULTS_S;
  const msg = { S: "LEGENDARY!", A: "AMAZING!", B: "GREAT JOB!", C: "NICE WORK!", D: "GOOD START!" }[res.grade];
  $("resBanner").textContent = res.peak === 4 && res.grade !== "S" ? "HEAVY HITTER!" : msg;
  $("resRoutine").textContent = `${catOf(res.cat).label} · ${r.hooks.length} steps · ${Math.round(res.seconds)} s`;
  $("resStars").querySelectorAll("i").forEach((s) => s.classList.remove("on"));
  $("resGrade").innerHTML = "";
  $("resBest").classList.add("hidden");
  $("resButtons").classList.add("hidden");
  $("resBadges").innerHTML = "";
  $("resGoal").innerHTML = "";
  $("resSteps").innerHTML = "";
  $("resCredit").innerHTML = "";
  $("resBoard").innerHTML = "";
  $("resVideo").classList.add("hidden");
  $("resVideo").removeAttribute("src");
  $("resTabs").innerHTML = "";
  $("resVideoCap").textContent = "";
  $("resXpFill").style.transition = "none";
  $("resXpFill").style.width = `${100 * lvBefore.into / lvBefore.need}%`;
  $("resLevel").textContent = `LEVEL ${lvBefore.level}`;
  $("resXpTxt").textContent = `+${res.xpGain} XP`;
  const peak = tierOf(res.peak);
  $("resStats").innerHTML = `<div><b>${Math.round(100 * res.acc)}%</b>accuracy</div><div><b style="color:${peak.color}">${peak.name}</b>top tier</div>
    <div><b>${res.maxCombo}</b>best combo</div><div><b>${res.counts.PERFECT}</b>perfect</div><div><b>≈ ${res.kcal}</b>kcal</div>`;
  // the tier path: one chip per step, arrows for up/down
  $("resPath").innerHTML = r.hooks.map((h, i) => {
    const t = tierOf(h.tier), prevT = i ? r.hooks[i - 1].tier : null;
    const arrow = i === 0 ? "" : `<span class="arr">${h.tier > prevT ? "▲" : h.tier < prevT ? "▼" : "▶"}</span>`;
    return `${arrow}<span class="chip" style="border-color:${t.color}"><i style="background:${t.color}">${t.name}</i>${h.move.label}<b>${Math.round(100 * h.acc)}%${h.early ? " ✔" : ""}</b></span>`;
  }).join("");
  music.sfx("cheer");
  confetti.cannons(60 + 50 * res.stars + 30 * (res.peak - 1));
  const t0 = performance.now(), dur = 1300;
  const count = () => {
    const f = Math.min(1, (performance.now() - t0) / dur), e = 1 - Math.pow(1 - f, 3);
    $("resScore").textContent = Math.round(res.score * e).toLocaleString();
    if (f < 1) { if (Math.random() < 0.4) music.sfx("count", Math.floor(f * 10)); requestAnimationFrame(count); }
  };
  setTimeout(count, 400);
  const T = (ms_, fn) => setTimeout(() => { if (state.phase === "results") fn(); }, ms_);
  const starEls = $("resStars").querySelectorAll("i");
  for (let s = 0; s < res.stars; s++) {
    T(1900 + s * 480, () => {
      starEls[s].classList.add("on");
      music.sfx("star", s);
      const b = starEls[s].getBoundingClientRect();
      confetti.burst(b.left + b.width / 2, b.top + b.height / 2, 50 + 25 * s, { power: 12 });
    });
  }
  const tGrade = 2100 + res.stars * 480;
  T(tGrade, () => { $("resGrade").innerHTML = `<b>${res.grade}</b>${Math.round(100 * res.acc)}% accuracy`; music.sfx("pop"); });
  if (res.pb) T(tGrade + 450, () => { $("resBest").classList.remove("hidden"); music.sfx("best"); confetti.rain(2.5, 5); });
  T(tGrade + 900, () => {
    $("resXpFill").style.transition = "width 1s ease-out";
    if (res.levelUp) {
      $("resXpFill").style.width = "100%";
      setTimeout(() => {
        $("resXpFill").style.transition = "none"; $("resXpFill").style.width = "0%";
        $("resLevel").textContent = `LEVEL ${lvAfter.level} 🎉`;
        music.sfx("levelup"); confetti.cannons(120);
        floatText(`LEVEL UP! ${lvAfter.level}`, "pop");
        setTimeout(() => { $("resXpFill").style.transition = "width .8s ease-out"; $("resXpFill").style.width = `${100 * lvAfter.into / lvAfter.need}%`; }, 60);
      }, 1050);
    } else $("resXpFill").style.width = `${100 * lvAfter.into / lvAfter.need}%`;
  });
  T(tGrade + 1300, () => {
    const parts = [];
    if (res.learned.length) parts.push(`📒 New step${res.learned.length > 1 ? "s" : ""} learned: ${res.learned.map((id) => `<b>${MOVES[id].label}</b>`).join(", ")}`);
    if (res.mastered.length) parts.push(`⭐ Mastered: ${res.mastered.map((id) => `<b>${MOVES[id].label}</b>`).join(", ")}`);
    if (res.rank && res.rank <= 3) parts.push(`🏆 #${res.rank} in your ${catOf(res.cat).label} top scores`);
    $("resSteps").innerHTML = parts.join("<br>");
    if (parts.length) music.sfx("star", 2);
  });
  T(tGrade + 1600, () => {
    $("resBadges").innerHTML = res.badges.map((b) => `<span class="badge">${BADGES[b][0]} ${BADGES[b][1]}</span>`).join("") +
      res.unlocked.map((id) => `<span class="badge">🔓 Unlocked: ${catOf(id).label}</span>`).join("");
    if (res.badges.length || res.unlocked.length) music.sfx("star", 3);
    $("resGoal").innerHTML = nextGoal(res);
  });
  T(tGrade + 1900, async () => {
    $("resCredit").innerHTML = res.acc < 0.40
      ? `Accuracy ${Math.round(100 * res.acc)}% is below 40%: <b class="minus">−10%</b> · ${res.score.toLocaleString()} → <b>${res.credited.toLocaleString()}</b> points for ${esc(CFG.player || "you")}`
      : `Accuracy ${Math.round(100 * res.acc)}% (40% or more): the full <b>${res.score.toLocaleString()}</b> points go to ${esc(CFG.player || "you")}`;
    const a = await G.accountDone;
    if (state.phase !== "results" || !a || a.error) return;
    showBoard(a);
    showResVideos(a.videos || {});
    if (G.avatarUp) G.avatarUp.then((u) => { if (u && state.phase === "results" && G.account === a) { a.videos.avatar = u; showResVideos(a.videos, true); } });
  });
  T(tGrade + 2000, () => { $("resButtons").classList.remove("hidden"); });
}
// the round's videos on the results screen: tabs for the camera, the camera with the pose and the avatar view
function showResVideos(vids, keep = false) {
  const kinds = Object.keys(KIND_NAMES).filter((k) => vids[k]);
  if (!kinds.length) return;
  const v = $("resVideo");
  let cur = keep && G.resKind && vids[G.resKind] ? G.resKind : vids.pose ? "pose" : kinds[0];
  const play = (k) => {
    G.resKind = cur = k;
    $("resTabs").querySelectorAll("button").forEach((b) => b.classList.toggle("on", b.dataset.k === k));
    if (v.getAttribute("src") !== vids[k]) { v.src = vids[k]; v.play().catch(() => {}); }
  };
  $("resTabs").innerHTML = kinds.map((k) => `<button data-k="${k}">${KIND_NAMES[k]}</button>`).join("");
  $("resTabs").querySelectorAll("button").forEach((b) => { b.onclick = () => play(b.dataset.k); });
  v.onclick = () => (v.requestFullscreen ? v.requestFullscreen() : null);
  v.classList.remove("hidden");
  play(cur);
  $("resVideoCap").textContent = "Your dance · click for full screen · all videos are in My dances on the menu";
}
// leaderboard: rows start where they were before this round and slide to their new places (FLIP)
function showBoard(a) {
  const box = $("resBoard");
  const me = (a.player && a.player.name || CFG.player).toLowerCase();
  const before = new Map((a.before || []).map((r) => [r.name.toLowerCase(), r]));
  const rows = a.after || [];
  const H = 34;
  box.innerHTML = `<div class="lbTitle">LEADERBOARD</div><div class="lbRows" style="height:${rows.length * H}px"></div>`;
  const wrap = box.querySelector(".lbRows");
  rows.forEach((r, i) => {
    const key = r.name.toLowerCase(), prev = before.get(key);
    const el = document.createElement("div");
    el.className = "lbRow" + (key === me ? " me" : "");
    const moved = prev ? prev.rank - r.rank : null;
    const tag = key !== me ? "" : prev === undefined ? '<span class="lbTag new">NEW</span>' :
      moved > 0 ? `<span class="lbTag up">▲ ${moved}</span>` : moved < 0 ? `<span class="lbTag down">▼ ${-moved}</span>` : '<span class="lbTag same">=</span>';
    el.innerHTML = `<span class="lbRank">${r.rank}</span><span class="lbName">${esc(r.name)}</span>${tag}<span class="lbPts" data-to="${r.total}" data-from="${prev ? prev.total : 0}">${(prev ? prev.total : r.total).toLocaleString()}</span>`;
    const fromIdx = prev ? Math.min(prev.rank - 1, rows.length) : rows.length;
    el.style.transform = `translateY(${fromIdx * H}px)`;
    el.style.opacity = prev ? "1" : "0";
    wrap.appendChild(el);
    requestAnimationFrame(() => requestAnimationFrame(() => {
      el.style.transition = "transform 1.1s cubic-bezier(.2,.8,.2,1), opacity .6s";
      el.style.transform = `translateY(${i * H}px)`;
      el.style.opacity = "1";
    }));
    if (key === me) {                                   // count the player's total up to the new one
      const pts = el.querySelector(".lbPts"), from = prev ? prev.total : 0, to = r.total, t0 = performance.now();
      const tick = () => { const f = Math.min(1, (performance.now() - t0) / 1200); pts.textContent = Math.round(from + (to - from) * f).toLocaleString(); if (f < 1) requestAnimationFrame(tick); };
      setTimeout(tick, 300);
      if (moved > 0) setTimeout(() => music.sfx("best"), 700);
    }
  });
  if (a.rank_after && a.rank_after > rows.length) {
    const el = document.createElement("div");
    el.className = "lbRow me";
    el.style.position = "relative";
    el.innerHTML = `<span class="lbRank">${a.rank_after}</span><span class="lbName">${esc(a.player.name)}</span><span class="lbPts">${a.player.total.toLocaleString()}</span>`;
    box.appendChild(el);
  }
}

function nextGoal(res) {
  const parts = [];
  const nextStar = SC.STAR_AT.find((a) => res.acc < a);
  if (nextStar !== undefined && nextStar - res.acc <= 0.08) parts.push(`So close! <b>${Math.ceil(100 * (nextStar - res.acc))}%</b> more for ${"★".repeat(SC.STAR_AT.indexOf(nextStar) + 1)}`);
  if (res.peak < 4) parts.push(`nail every step to climb to <b style="color:${tierOf(4).color}">HEAVY ×3</b>`);
  const locked = CATS.find((c) => !catUnlocked(c));
  if (locked) parts.push(`reach <b>${tierOf(locked.unlock_tier).name}</b> to unlock <b>${locked.label}</b>`);
  const nl = ALL.filter((m) => learned(m.id)).length;
  parts.push(`📒 ${nl}/${ALL.length} steps learned`);
  const n = save.days[today()] || 0;
  if (n < 3) parts.push(`today's goal: <b>${n}/3</b> rounds`);
  else if (n === 3) parts.push("🎯 today's goal done!");
  const st = streak();
  if (st >= 2) parts.push(`🔥 ${st}-day streak`);
  return parts.join(" · ");
}

// ---------------------------------------------------------------- the player's dance library
// every round of this player that still has videos: the camera, the camera with the estimated pose, the avatar view.
// Deleting removes videos only: the round's score stays in the account and on the leaderboard.
const KIND_NAMES = { original: "🎥 Camera", pose: "🦴 Camera + pose", avatar: "🧍 Avatar" };
const libState = { items: [], sel: null, kind: "original" };
let replay = null;                                    // the library's player: the round's sound and YouTube songs along
async function loadLibrary() {
  if (!CFG.player) { $("libStrip").classList.add("hidden"); return; }
  try {
    const d = await fetch(`${base}/game/videos?player=${encodeURIComponent(CFG.player)}`, { cache: "no-store" }).then((r) => r.json());
    libState.items = d.videos || [];
  } catch { libState.items = []; }
  renderLibStrip();
  if (state.phase === "library") renderLibrary();
}
const fmtWhen = (t) => new Date(t * 1000).toLocaleString([], { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
const kindIcons = (v) => Object.keys(KIND_NAMES).filter((k) => v.videos[k]).map((k) => KIND_NAMES[k].split(" ")[0]).join(" ");
function renderLibStrip() {
  const box = $("libStrip"), items = libState.items;
  box.classList.toggle("hidden", !CFG.player || state.phase !== "menu");
  box.innerHTML = `<div class="lsHead"><span><b>🎬 ${esc(CFG.player)}'s dances</b> · ${items.length} round${items.length === 1 ? "" : "s"} with videos</span>
    ${items.length ? '<button id="libAll" class="small">Open the library ▸</button>' : ""}</div><div class="lsRow"></div>`;
  const row = box.querySelector(".lsRow");
  if (!items.length) {
    row.innerHTML = `<div style="font-size:12px;color:var(--muted);padding:4px 2px">No videos yet. Every round is recorded here: the camera,
      the camera with your pose${CFG.split ? "" : " and your avatar"}.</div>`;
  }
  for (const v of items.slice(0, 8)) {
    const c = document.createElement("div");
    c.className = "lsCard";
    c.title = "Play";
    c.innerHTML = `<video src="${esc(v.videos.pose || v.video)}#t=0.5" preload="auto" muted playsinline></video>
      <span class="kinds">${kindIcons(v)}</span><button class="del" title="Delete these videos (the score stays)">🗑</button>
      <div class="cap">${fmtWhen(v.t)} · <b>${(v.credited ?? v.score).toLocaleString()}</b> · ${Math.round(100 * (v.acc || 0))}%</div>`;
    c.onclick = () => openLibrary(v.round_id);
    c.querySelector(".del").onclick = (e) => { e.stopPropagation(); deleteVideos(v, "all"); };
    row.appendChild(c);
  }
  if (items.length) $("libAll").onclick = () => openLibrary();
}
function openLibrary(rid = null) {
  if (state.phase !== "menu" && state.phase !== "library") return;
  state.phase = "library"; G.phase = "library";
  confetti.parts.length = 0;                          // the results' confetti does not rain on the library
  if (music) music.setVolume(0.12);
  show("library");
  $("libStrip").classList.add("hidden");
  libState.sel = rid || (libState.items[0] && libState.items[0].round_id) || null;
  renderLibrary();
}
function closeLibrary() {
  if (state.phase !== "library") return;
  if (replay) replay.stop();
  $("libVideo").pause();
  $("libVideo").removeAttribute("src");
  goMenu();
}
function renderLibrary() {
  const items = libState.items;
  $("libSub").innerHTML = `${esc(CFG.player)} · ${items.length} round${items.length === 1 ? "" : "s"} with videos · deleting a video keeps the round's score`;
  const list = $("libList");
  list.innerHTML = items.length ? "" : `<div style="color:var(--muted);padding:10px">No videos left.</div>`;
  for (const v of items) {
    const d = document.createElement("div");
    d.className = "libItem" + (v.round_id === libState.sel ? " sel" : "");
    d.innerHTML = `<video src="${esc(v.videos.pose || v.video)}#t=0.5" preload="auto" muted playsinline></video>
      <div class="t"><b>${(v.credited ?? v.score).toLocaleString()}</b> pts · ${Math.round(100 * (v.acc || 0))}%${v.grade ? " · " + v.grade : ""}<br>
      <small>${fmtWhen(v.t)}${v.cat ? " · " + esc(catOf(v.cat).label) : ""}<br>${kindIcons(v)}</small></div>
      <button class="del" title="Delete all videos of this round (the score stays)">🗑</button>`;
    d.onclick = () => { libState.sel = v.round_id; renderLibrary(); };
    d.querySelector(".del").onclick = (e) => { e.stopPropagation(); deleteVideos(v, "all"); };
    list.appendChild(d);
  }
  const v = items.find((x) => x.round_id === libState.sel) || items[0];
  const vid = $("libVideo");
  if (!v) { $("libTabs").innerHTML = ""; $("libInfo").innerHTML = ""; vid.removeAttribute("src"); return; }
  libState.sel = v.round_id;
  if (!v.videos[libState.kind]) libState.kind = Object.keys(KIND_NAMES).find((k) => v.videos[k]);
  $("libTabs").innerHTML = Object.keys(KIND_NAMES).filter((k) => v.videos[k])
    .map((k) => `<button data-k="${k}" class="${k === libState.kind ? "on" : ""}">${KIND_NAMES[k]}</button>`).join("");
  $("libTabs").querySelectorAll("button").forEach((b) => { b.onclick = () => { libState.kind = b.dataset.k; renderLibrary(); }; });
  const src = v.videos[libState.kind];
  if (vid.getAttribute("src") !== src) {
    vid.src = src;
    replay = replay || new Replay(vid, $("libYt"));
    replay.set({ sound: v.sound, songs: v.songs, ownSound: libState.kind === "avatar" });
    vid.play().catch(() => {});
  }
  const pts = v.credited !== undefined && v.credited !== null && v.credited !== v.score
    ? `<b>${v.score.toLocaleString()}</b> pts (credited ${v.credited.toLocaleString()})` : `<b>${v.score.toLocaleString()}</b> pts`;
  const along = [v.sound && libState.kind !== "avatar" ? "the round's sound" : "", v.songs && v.songs.length ? `${v.songs.length} YouTube song${v.songs.length > 1 ? "s" : ""}` : ""].filter(Boolean).join(" and ");
  $("libInfo").innerHTML = `<span>${fmtWhen(v.t)}${v.cat ? " · " + esc(catOf(v.cat).label) : ""} · ${pts} · ${Math.round(100 * (v.acc || 0))}% accuracy${along ? `<br><small>🎵 plays along: ${along}</small>` : ""}</span>
    <span><button id="libDelOne">🗑 Delete this video</button> <button id="libDelAll">🗑 Delete all videos of this round</button></span>`;
  $("libDelOne").onclick = () => deleteVideos(v, libState.kind);
  $("libDelAll").onclick = () => deleteVideos(v, "all");
}
async function deleteVideos(v, kind) {
  const what = kind === "all" ? `all videos of the round of ${fmtWhen(v.t)}` : `the ${KIND_NAMES[kind].replace(/^\S+ /, "")} video of ${fmtWhen(v.t)}`;
  if (!confirm(`Delete ${what}?\nThe score stays in ${CFG.player}'s account and on the leaderboard.`)) return;
  try {
    const r = await fetch(`${base}/game/video/delete`, { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ player: CFG.player, round_id: v.round_id, kind }) }).then((x) => x.json());
    toast(r.ok ? "Deleted; the score is kept" : `Not deleted: ${r.error || "?"}`);
  } catch (e) { toast(`Not deleted: ${e.message || e}`); }
  if (state.phase === "library") { if (replay) replay.stop(); $("libVideo").pause(); $("libVideo").removeAttribute("src"); }
  await loadLibrary();
}
$("libClose").onclick = closeLibrary;

// ---------------------------------------------------------------- step book
function openBook() {
  state.prevPhase = state.phase === "book" ? state.prevPhase : state.phase;
  state.phase = "book"; G.phase = "book";
  show("book");
  const list = $("bookList");
  list.innerHTML = "";
  for (const t of TIERS) {
    const row = document.createElement("div");
    row.className = "bookTier";
    row.innerHTML = `<h4 style="color:${t.color}">${t.name} ×${t.mult}</h4>`;
    const grid = document.createElement("div");
    grid.className = "bookGrid";
    for (const m of ALL.filter((x) => x.tier === t.n)) {
      const st = save.steps[m.id];
      const c = document.createElement("div");
      c.className = "bookCard" + (learned(m.id) ? " learned" : "") + (mastered(m.id) ? " mastered" : "");
      c.style.borderColor = t.color;
      c.appendChild(pictoImg(m, ""));
      const info = document.createElement("div");
      info.innerHTML = `<b>${m.label}</b>${mastered(m.id) ? " ⭐" : learned(m.id) ? " ✔" : ""}
        <small>${m.cats.map((x) => catOf(x).label).join(" · ")}${st ? ` · best ${Math.round(100 * st.best)}%` : " · not danced yet"}</small>
        <small class="ref">${refText(m)}</small>`;
      c.appendChild(info);
      c.title = m.cues || "";
      grid.appendChild(c);
    }
    row.appendChild(grid);
    list.appendChild(row);
  }
}
function closeBook() {
  if (state.phase !== "book") return;
  const back = state.prevPhase === "results" ? "results" : "menu";
  if (back === "results") { state.phase = "results"; G.phase = "results"; show("results"); }
  else goMenu();
}
$("bookClose").onclick = closeBook;

// ---------------------------------------------------------------- input
addEventListener("keydown", (e) => {
  if (e.key === "m" || e.key === "M") { if (music) { state.muted = !state.muted; music.setVolume(state.muted ? 0 : 0.8); if (yt) yt.setMuted(state.muted); toast(state.muted ? "Sound off" : "Sound on"); } return; }
  if (e.key === "g" || e.key === "G") { state.layout = state.layout === "ghost" ? "side" : "ghost"; applyLayout(); persistSettings(); toast(state.layout === "ghost" ? "Guide overlaid on you" : "Guide beside you"); return; }
  if ((e.key === "b" || e.key === "B") && (state.phase === "menu" || state.phase === "results")) { openBook(); return; }
  if (state.phase === "book") { if (e.key === "Escape" || e.key === "b" || e.key === "B" || e.key === "Enter") closeBook(); return; }
  if (state.phase === "library") { if (e.key === "Escape") closeLibrary(); return; }
  if (state.phase === "menu") {
    if (e.key === "ArrowLeft") selectCat(catIdx() - 1);
    else if (e.key === "ArrowRight") selectCat(catIdx() + 1);
    else if (e.key === "Enter" || e.key === " ") chooseCat();
  } else if (state.phase === "ready") {
    if (e.key === "Enter" || e.key === " ") startRound();
    else if (e.key === "Escape") goMenu();
  } else if (state.phase === "play") {
    if (e.key === "Escape") { music.stop(0.3); abortRound(); goMenu(); }
  } else if (state.phase === "results") {
    if (e.key === "Enter" || e.key === " ") goReady();
    else if (e.key === "ArrowLeft" || e.key === "Escape") goMenu();
    else if (e.key === "ArrowRight") nextCat();
  }
});
// a round left before its end: no score, and its recordings are thrown away
function abortRound() {
  if (G.roundId && CFG.player) recordCall({ action: "stop", round_id: G.roundId, discard: true });
  avatarRec.cancel();
  soundRec.cancel();
  if (yt) yt.stop(0.3);
  round = null;
}
function nextCat() {
  const i = catIdx();
  const nx = CATS.slice(i + 1).concat(CATS.slice(0, i + 1)).find(catUnlocked) || CATS[i];
  state.cat = nx.id;
  persistSettings();
  goReady();
}
$("btnAgain").onclick = () => goReady();
$("btnMenu").onclick = () => goMenu();
$("btnNext").onclick = () => nextCat();

// ---------------------------------------------------------------- start
applyLayout();
updatePip();
setScene(CAT_SCENE[state.cat]);
async function openGate() {
  if (state.phase !== "gate") return;
  state.phase = "opening";
  music = window.__music = music || new Music();
  await music.resume();
  yt = G.yt = new YtSongs($("ytDecks"), () => music.now());   // YouTube songs: needs the internet in this browser
  yt.onFail = ytFailed;
  yt.onStall = ytStalled;
  loadSongs();
  yt.init().then((ok) => { G.ytOk = ok; if (state.phase === "menu") renderMenu(); });
  clips = G.clips = new Clips(base, music.ctx);      // the steps' songs: listed now, measured in the background
  clips.list().then(() => { if (state.phase === "menu") renderMenu(); return clips.analyseAll((id) => (MOVES[id] ? MOVES[id].natural_bpm : 110), songOrder()); });
  goMenu();
  if (state.render !== "browser") startRtx(state.render === "isaac").then((ok) => { if (state.phase === "menu") renderMenu(); });
  if (state.render === "isaac") {                    // keep trying in the menu (busy for a moment, or starting up)
    setInterval(() => {                               // 8 s after the last try; every minute after 12 failed tries
      if (rtx.active || rtx.starting || rtx.taken || state.phase !== "menu") return;
      if (Date.now() - (rtx.lastEnd || 0) < ((rtx.fails || 0) < 12 ? 8000 : 60000)) return;
      startRtx(false).then(() => { if (state.phase === "menu") renderMenu(); });
    }, 2000);
  }
  if (CFG.autostart) chooseCat();
}
function askName() {                              // no player yet: ask for the name, then reload with it
  $("gateMsg").innerHTML = `<form id="nameForm" style="font-size:20px">Who is dancing?<br>
    <input id="nameIn" list="nameList" maxlength="24" autocomplete="off" placeholder="your name"
      style="font-size:24px;padding:8px 14px;border-radius:10px;border:1px solid #fff4;background:#0008;color:#fff;margin:12px 0;width:300px">
    <datalist id="nameList"></datalist><br><button class="primary" style="font-size:20px;padding:8px 28px">Start ▶</button></form>`;
  fetch(`${base}/game/players`).then((r) => r.json()).then((d) => {
    $("nameList").innerHTML = (d.players || []).map((p) => `<option value="${esc(p.name)}">`).join("");
  }).catch(() => {});
  setTimeout(() => $("nameIn").focus(), 50);
  $("nameForm").onsubmit = (e) => {
    e.preventDefault();
    const n = $("nameIn").value.replace(/\s+/g, " ").trim();
    if (!n) return;
    const u = new URL(location.href);
    u.searchParams.set("player", n);
    location.href = u.toString();
  };
}
if (!CFG.player && !CFG.autostart) askName();
else {
  $("gate").onclick = openGate;
  addEventListener("keydown", () => { if (state.phase === "gate") openGate(); });
  $("gateMsg").innerHTML = `${CFG.player ? `<b>${esc(CFG.player)}</b>, click` : "Click"} anywhere (or press a key) to start<br><small style='font-size:15px;color:var(--muted)'>the sound needs one click</small>`;
  // from the Play page (PLAY was the click): straight to the categories when the browser lets the sound start
  if (CFG.launcher && !CFG.autostart) {
    (async () => {
      try {
        const m = new Music();
        await Promise.race([m.resume(), new Promise((r) => setTimeout(r, 600))]);
        if (m.ctx.state === "running" && state.phase === "gate") { music = window.__music = m; G.autoGate = true; openGate(); }
        else m.ctx.close();
      } catch { /* the click it is */ }
    })();
  }
}
// once per browser: the scores from before players existed go to player TEST on the server
(async () => {
  try {
    const old = localStorage.getItem(OLD_KEY);
    if (!old || localStorage.getItem("groovematch.imported")) return;
    const top = (JSON.parse(old).top || []).map((t) => ({ cat: t.cat, score: t.score, stars: t.stars, peak: t.peak, date: t.date, ts: t.ts }));
    const key = "local-" + top.map((t) => `${t.ts}:${t.score}`).join(",").split("").reduce((h, c) => (h * 31 + c.charCodeAt(0)) >>> 0, 7);
    const r = await fetch(`${base}/game/import`, { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ player: "TEST", key, rounds: top }) });
    if (r.ok) localStorage.setItem("groovematch.imported", "1");
  } catch { /* try again next time */ }
})();
G.phase = "gate";
if (CFG.autostart) openGate();

// ---------------------------------------------------------------- frame loop
let lastT = performance.now(), frames = 0, fpsT = performance.now();
const ghostCol = new THREE.Color();
const now = () => performance.now() / 1000;
let lastFrameT = 0;
// the round's logic: HUD, judging the windows, choosing the next step, the end. Runs in the frame loop, and from a
// timer when frames are late (a busy computer), so the decisions keep pace with the music.
function playLogic(b) {
  hudTick(b);
  const lastWin = round.endBeat !== null ? round.endBeat / SC.JUDGE_BEATS : Infinity;
  // judge a window 0.45 s after it ends, once the poses of that window have arrived (the camera stream may run late;
  // after 1.5 s it is judged with what there is)
  for (;;) {
    if (round.next >= lastWin) break;
    const endT = music.timeOfBeat((round.next + 1) * SC.JUDGE_BEATS), t = music.now();
    if (t > endT + 0.45 && (lastSampleT >= endT || t > endT + 1.5)) finalize(round.next++);
    else break;
  }
  if (round.endBeat !== null && round.next >= lastWin && b >= round.endBeat + 0.5) endRound();
}
setInterval(() => {
  if (state.phase === "play" && round && round.ready && music && now() - lastFrameT > 0.1) playLogic(music.beat());
}, 50);
function frame() {
  requestAnimationFrame(frame);
  const nowMs = performance.now();
  lastT = nowMs;
  lastFrameT = nowMs / 1000;
  const t = nowMs / 1000;
  const playing = state.phase === "play" && round;
  // song beat (menu: the preview music, or a clock)
  let b;
  if (playing && !round.ready) b = -8;                       // the first song is starting: hold the count-in pose
  else if (music && (music.playing || playing)) b = music.beat();
  else b = t * 104 / 60;
  G.beat = playing ? b : null;
  if (rtx.active && now() - rtx.lastState > 0.25) {           // the stage: energy, match, combo 4 times a second
    rtx.lastState = now();
    rtx.link.send({ phase: state.phase, energy: playing ? Math.min(1, round.combo / 12 + 0.15 * (G.tier || 1)) : 0.15,
      match: playing && seen() ? +G.ghostMatch.toFixed(3) : -1, combo: playing ? round.combo : 0, tier: playing ? G.tier || 1 : 1 });
    if (rtx.link.status === "stopped" || rtx.link.status === "terminated" || rtx.link.status === "error") { stopRtx(true); toast("RTX stream lost; using the browser"); }
  }
  if (rtx.active && now() - (rtx.lastSync || 0) > 10 && state.phase !== "play") { rtx.lastSync = now(); syncClock(); }
  // guide: the round's steps, or the menu preview of the chosen style
  let gp;
  if (playing) gp = guideAt(round.hooks, b);
  else if (preview && preview.length) gp = guideAt(preview, ((b % preview.beats) + preview.beats) % preview.beats);
  else gp = movePose(ALL[0], 0);
  guide.applyPose(toV3(gp.P), ALL_VIS, 0.5);
  guide.placeFloor(gp.lift + (gp.bounce || 0), state.guideX, 0);
  updateSticks(guide, !rtx.active);
  // player: shown while the camera sees someone (no T-pose dummy when nobody is there)
  const here = !!playerView && seen() && !CFG.split;
  player.rig.visible = here;
  player.shadow.visible = here;
  if (here) {
    player.applyPose(playerView.P, playerView.vis, 0.5);
    player.placeFloor(0, state.playerX, 0);
  }
  for (const p of [player, guide]) { const h = p.hipMid(); p.shadow.position.x = h.x; p.shadow.position.z = h.z; }
  player.update(t);
  // ghost colour: how well the player matches right now
  const m = playing && seen() ? G.ghostMatch : -1;
  const target = m < 0 ? GHOST_COLORS.idle : m >= SC.LEVELS[0][1] ? GHOST_COLORS.great : m >= SC.LEVELS[2][1] ? GHOST_COLORS.good : GHOST_COLORS.off;
  ghostCol.copy(ghostMat.color).lerp(target, 0.12);
  ghostMat.color.copy(ghostCol); ghostMat.emissive.copy(ghostCol);
  // beat pulse for the scene and the page
  const beatPhase = ((b % 1) + 1) % 1;
  const energy = playing ? Math.min(1, round.combo / 12 + 0.15 * (G.tier || 1)) : 0.15;
  stage.update(t, beatPhase, energy);
  document.documentElement.style.setProperty("--pulse", (Math.pow(1 - beatPhase, 3)).toFixed(3));
  // screens
  if (playing && round.ready) {
    playLogic(b);
  } else if (state.phase === "menu") {
    gestures({ left: () => selectCat(catIdx() - 1), right: () => selectCat(catIdx() + 1), both: chooseCat });
  } else if (state.phase === "ready") {
    const bc = bodyCheck();
    const items = [[bc.person, bc.person ? "I can see you" : "Step in front of the camera"],
      [bc.full, bc.full ? "Whole body in view" : "Step back: head to feet in the picture"],
      [bc.full && bc.size < 0.95, bc.size >= 0.95 ? "A bit further back" : "Good distance"]];
    $("checks").innerHTML = items.map(([ok, txt]) => `<li class="${ok ? "ok" : "no"}">${ok ? "✔" : "✖"} ${txt}</li>`).join("");
    $("pip").className = bc.full ? "ok" : "bad";
    gestures({ both: startRound });
  } else if (state.phase === "results") {
    gestures({ both: () => goReady(), left: () => goMenu(), right: () => nextCat() });
  } else if (state.phase === "book") {
    gestures({ both: closeBook });
  }
  if (!CFG.norender && !rtx.active) renderer.render(scene, camera);
  if (playing && round.ready) npTick(b);
  if (playing) avatarRec.draw(rtx.active ? $("isaacVideo") : canvas);
  document.body.classList.toggle("songOn", !!(yt && yt.audible() && (state.phase === "play" || state.phase === "results")));
  drawOverlays();
  frames += 1;
  if (nowMs - fpsT >= 1000) { G.fps = frames; G.poses_per_s = poseCount; frames = 0; poseCount = 0; fpsT = nowMs; }
}
frame();
