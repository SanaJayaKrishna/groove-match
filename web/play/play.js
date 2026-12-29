// Dance-game launcher: shows whether the camera, the GPU pose engine and the RTX stage are ready, keeps the game's few
// settings, and opens the game (web/game/) full screen with them. Served by the pose server: /play (or /static/play/).
const $ = (id) => document.getElementById(id);
const q = new URLSearchParams(location.search);

// YouTube refuses to play most music videos in pages opened by a bare IP address (error 150), so the game is opened by
// the server's name. Opened by IP: if the name works from this browser, move there, taking this browser's saved game
// progress along (the browser keeps it per address); ?stay=1 keeps the IP.
let SERVER_NAME = "";   // the server's name for browsers: GROOVE_PUBLIC_NAME, from /game/status
(function carryOver() {
  if (!location.hash.startsWith("#carry=")) return;
  try {
    const d = JSON.parse(decodeURIComponent(location.hash.slice(7)));
    for (const [k, v] of Object.entries(d)) if (k.startsWith("groovematch") && localStorage.getItem(k) === null) localStorage.setItem(k, v);
  } catch { /* nothing to carry */ }
  history.replaceState(null, "", location.pathname + location.search);
})();
async function moveToName() {
  if (!/^\d+\.\d+\.\d+\.\d+$/.test(location.hostname) || q.get("stay")) return false;
  const gs = await getJSON("/game/status", 1500);
  SERVER_NAME = (gs && gs.public_name) || "";
  if (!SERVER_NAME) return false;
  const u = new URL(location.href);
  u.hostname = SERVER_NAME;
  try {                                               // the name must reach this server from this browser
    const c = new AbortController(), t = setTimeout(() => c.abort(), 2500);
    await fetch(`${u.origin}/static/play/play.css?probe=${Date.now()}`, { mode: "no-cors", signal: c.signal, cache: "no-store" });
    clearTimeout(t);
  } catch { return false; }
  const d = {};
  for (let i = 0; i < localStorage.length; i++) { const k = localStorage.key(i); if (k.startsWith("groovematch")) d[k] = localStorage.getItem(k); }
  location.replace(`${u.toString().split("#")[0]}#carry=${encodeURIComponent(JSON.stringify(d))}`);
  return true;
}
const STAGE = `${location.protocol}//${location.hostname}:${q.get("stagecontrol") || 8640}`;
const KEY = "groovematch.play.v1";
const saved = (() => { try { return JSON.parse(localStorage.getItem(KEY)) || {}; } catch { return {}; } })();
const P = window.__play = { game: null, stage: null, ready: false };

function card(id, cls, v, s) {
  const c = $(id);
  c.className = `card ${cls}`;
  c.querySelector(".v").textContent = v;
  c.querySelector(".s").textContent = s || "";
}
const fmt = (x, d = 0) => (x === null || x === undefined ? "–" : Number(x).toFixed(d));

async function getJSON(url, ms = 1500) {
  const c = new AbortController();
  const t = setTimeout(() => c.abort(), ms);
  try { const r = await fetch(url, { signal: c.signal, cache: "no-store" }); return r.ok ? await r.json() : null; }
  catch { return null; } finally { clearTimeout(t); }
}

async function loadAvatars() {
  const cat = (await getJSON("../avatars/catalog.json", 4000)) || { avatars: [] };
  let list = (cat.avatars || []).map((a) => ({ id: a.id, label: a.label, group: a.group }));
  if ($("fan").checked) {
    const fan = (await getJSON("../avatars/fan/costumes.json", 4000)) || { characters: [] };
    list = list.concat((fan.characters || []).map((c) => ({ id: c.id, label: c.label, group: c.group })));
  }
  const sel = $("avatar"), want = saved.avatar || "robot_x_bot";
  sel.innerHTML = "";
  // no avatar: the screen splits, the guide (the shadow to follow) on the left third, the camera with the estimated
  // pose on the right two thirds
  list.unshift({ id: "none", label: "None: split screen (guide ⅓ · camera with pose ⅔)" });
  for (const a of list) {
    const o = document.createElement("option");
    o.value = a.id; o.textContent = a.group && a.group.includes("fan") ? `${a.label} (fan-made)` : a.label;
    sel.appendChild(o);
  }
  sel.value = list.some((a) => a.id === want) ? want : (list[0] || {}).id;
}

let stageListsDone = false;
function fillStageLists(st) {
  if (stageListsDone || !st) return;
  for (const [k, v] of Object.entries(st.characters || {})) {
    if (!v.installed) continue;
    const o = document.createElement("option"); o.value = k; o.textContent = v.label; $("rtx").appendChild(o);
  }
  for (const [k, v] of Object.entries(st.venues || {})) {
    const o = document.createElement("option"); o.value = k; o.textContent = v; $("venue").appendChild(o);
  }
  if (saved.rtx !== undefined) $("rtx").value = saved.rtx;
  if (saved.venue) $("venue").value = saved.venue;
  stageListsDone = true;
}

async function refresh() {
  const [g, st] = await Promise.all([getJSON("/game/status"), getJSON(`${STAGE}/status`)]);
  P.game = g; P.stage = st;
  let camOk = false, poseOk = false;
  if (!g) {
    card("cCam", "bad", "server not reachable", "pose server on this address");
    card("cPose", "bad", "–", ""); card("cYou", "bad", "–", "");
  } else {
    camOk = g.connected && g.fps_in > 5;
    card("cCam", camOk ? "ok" : "bad", camOk ? `Camera ${g.camera + 1} · ${fmt(g.fps_in)} fps` : `Camera ${g.camera + 1}: no video`,
      camOk ? `${g.width}×${g.height}${g.game ? " · game mode (other cameras off)" : ""}` :
        "start the capture client on the PC with the camera");
    const NAMES = { nlf: "NLF-L", yolo26: "YOLO26x-pose", yolo11: "YOLO11x-pose", rtmw3d: "RTMW3D-x", vitpose: "ViTPose+", mediapipe: "MediaPipe" };
    $("engName").textContent = NAMES[g.engine] || g.engine;
    const gpu = g.engine !== "mediapipe" && g.engine_state === "ready" && String(g.active).startsWith(g.engine);
    poseOk = camOk && gpu && g.fps_pose > 10;
    const loading = g.engine_state === "loading";
    card("cPose", poseOk ? "ok" : loading ? "warn" : camOk ? "bad" : "warn",
      loading ? `${NAMES[g.engine] || g.engine}: loading…` : `${NAMES[g.engine] || g.engine} · ${fmt(g.infer_ms, 0)} ms`,
      loading ? "about 20 s after a server start" :
        `${fmt(g.fps_pose)} poses/s · camera→pose ${fmt(g.total_ms)} ms${g.gpu ? " · " + g.gpu.replace("NVIDIA ", "") : ""}`);
    card("cYou", g.people ? "ok" : "warn", g.people ? "in view" : "step into view",
      g.people ? "raise both hands in the game to start" : "stand 2.5–3.5 m from the camera");
  }
  if (st && st.ready) {
    fillStageLists(st);
    card("cStage", "ok", `ready · ${fmt(st.render_fps)} fps`, `${(st.venues || {})[st.venue] || st.venue || ""} · streamed 1080p60`);
  } else {
    card("cStage", "warn", st ? "starting…" : "not running", st ? "" : "the game will use the browser graphics");
  }
  const rtx = $("render").value === "isaac";
  P.ready = camOk && (poseOk || (g && g.engine_state === "ready"));
  $("play").disabled = !P.ready || !playerName();
  $("why").textContent = !camOk ? "Waiting for the camera…" : !P.ready ? "Waiting for the pose engine…" :
    !playerName() ? "Enter the player's name first." :
    rtx && !(st && st.ready) ? "The RTX stage is not running: the game will draw in the browser." : "";
}

let playersList = [];
async function loadPlayers() {
  const d = (await getJSON("/game/players", 3000)) || { players: [] };
  playersList = d.players || [];
  $("players").innerHTML = playersList.map((p) => `<option value="${esc(p.name)}">`).join("");
  const lb = (await getJSON("/game/leaderboard?n=10", 3000)) || { leaderboard: [] };
  const me = playerName().toLowerCase();
  $("lb").innerHTML = (lb.leaderboard || []).map((r) => `<li class="${r.name.toLowerCase() === me ? "me" : ""}">${esc(r.name)} <b>${r.total.toLocaleString()}</b></li>`).join("")
    || "<li>no rounds yet</li>";
}
const esc = (t) => String(t).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const playerName = () => $("player").value.replace(/\s+/g, " ").trim().slice(0, 24);
async function showPlayer() {
  const n = playerName();
  const p = playersList.find((x) => x.name.toLowerCase() === n.toLowerCase());
  $("playerInfo").textContent = !n ? "Enter your name: your scores and dance videos are saved under it." :
    p ? `Welcome back, ${p.name}: ${p.total.toLocaleString()} points in ${p.plays} rounds.` : `New player: ${n}.`;
  loadPlayers();
  refreshPlay();
}
function refreshPlay() {
  $("play").disabled = !P.ready || !playerName();
  if (P.ready && !playerName()) $("why").textContent = "Enter the player's name first.";
}

// the steps' songs: YouTube (web/game/songs.json + the Song sync page) and local clips (data/audio/steps)
async function loadSongs() {
  const [y, d] = await Promise.all([getJSON("/game/songs", 3000), getJSON("/game/audio", 3000)]);
  const songs = (y && y.songs) || {}, n = Object.keys(songs).length, changed = (y && y.changed || []).length;
  const clips = d ? d.count : 0;
  $("songs").innerHTML = `<div class="songsDir"><b>${n} of ${d ? d.steps : 49} steps</b> play their song from YouTube
    (YouTube's own player, a small window in the game; this browser needs the internet)${changed ? `, ${changed} synced by you` : ""}.
    Steps without one use the game's music.<br>
    <a href="../game/songs.html" target="_blank">🎵 Song sync</a>: pick or change a step's song and line its beat up (tap along).
    ${clips ? `<br>${clips} local song clip(s) in <code>${esc(d.dir.replace(/^\/workspace\//, "~/groove_match/"))}</code> win over YouTube.` : ""}</div>`;
}

function remember() {
  const s = { avatar: $("avatar").value, fan: $("fan").checked, rtx: $("rtx").value, venue: $("venue").value,
    secs: $("secs").value, layout: $("layout").value, render: $("render").value };
  try { localStorage.setItem(KEY, JSON.stringify(s)); } catch { /* private mode */ }
  return s;
}

function gameUrl() {
  const s = remember();
  const g = P.game || { camera: 0 };
  const p = new URLSearchParams({ cam: String(g.camera ?? 0), avatar: s.avatar, secs: s.secs, layout: s.layout, render: s.render,
    from: "play", player: playerName() });
  if (s.fan) p.set("fan", "1");
  if (s.render === "isaac") {
    if (s.rtx) p.set("rtxavatar", s.rtx);
    if (s.venue && s.venue !== "auto") p.set("venue", s.venue);
    for (const k of ["stagecontrol", "stagesignal", "stagemedia"]) if (q.get(k)) p.set(k, q.get(k));
  }
  return `../game/index.html?${p}`;
}

// once per browser: the scores from before players existed (the game's old local save) go to player TEST
async function importOld() {
  try {
    const old = localStorage.getItem("groovematch.v1");
    if (!old || localStorage.getItem("groovematch.imported")) return;
    const top = (JSON.parse(old).top || []).map((t) => ({ cat: t.cat, score: t.score, stars: t.stars, peak: t.peak, date: t.date, ts: t.ts }));
    const key = "local-" + top.map((t) => `${t.ts}:${t.score}`).join(",").split("").reduce((h, c) => (h * 31 + c.charCodeAt(0)) >>> 0, 7);
    const r = await fetch("/game/import", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ player: "TEST", key, rounds: top }) });
    if (r.ok) localStorage.setItem("groovematch.imported", "1");
    if (!localStorage.getItem("groovematch.v1:test")) localStorage.setItem("groovematch.v1:test", old);
  } catch { /* next time */ }
}

async function main() {
  if (await moveToName()) return;
  await importOld();
  $("fan").checked = !!saved.fan;
  for (const k of ["secs", "layout", "render"]) if (saved[k]) $(k).value = saved[k];
  if (q.get("render")) $("render").value = q.get("render");          // tests: render=browser
  await loadAvatars();
  $("fan").onchange = async () => { saved.avatar = $("avatar").value; await loadAvatars(); remember(); };
  for (const id of ["avatar", "rtx", "venue", "secs", "layout", "render"]) $(id).onchange = () => { remember(); noAvatar(); };
  const noAvatar = () => { const none = $("avatar").value === "none"; $("rtx").disabled = none; $("layout").disabled = none; };
  noAvatar();
  loadSongs();
  $("play").onclick = () => { if (!playerName()) { $("player").focus(); return; } P.launched = gameUrl(); location.href = P.launched; };
  $("player").value = "";                                       // asked every time: whoever dances next types it
  $("player").oninput = () => { clearTimeout(P.nameT); P.nameT = setTimeout(showPlayer, 300); };
  $("player").focus();
  await loadPlayers();
  showPlayer();
  await refresh();
  setInterval(refresh, 1000);
}
main();
