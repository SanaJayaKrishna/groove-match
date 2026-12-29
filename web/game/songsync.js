// Song sync page (songs.html): set each step's YouTube song, tempo and start beat, by ear, with a click track that
// follows the playing video, or by tapping. Saved on the server (POST /game/songs -> data/audio/songs.json).
import { loadYouTubeApi, Deck, youTubeId } from "./youtube.js";

const $ = (id) => document.getElementById(id);
const esc = (t) => String(t ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const base = location.origin;
const S = window.__sync = { steps: [], songs: {}, changed: new Set(), sel: null, deck: null, taps: [], errors: {} };

async function loadData() {
  const [lib, sg] = await Promise.all([
    fetch("hooks.json").then((r) => r.json()),
    fetch(`${base}/game/songs`, { cache: "no-store" }).then((r) => r.json()).catch(() => ({ songs: {}, changed: [] })),
  ]);
  S.steps = lib.moves.map((m) => ({ id: m.id, label: m.label, tier: m.tier, bpm: m.natural_bpm, cues: m.cues, ref: m.ref }));
  S.songs = sg.songs || {};
  S.changed = new Set(sg.changed || []);
}
function renderList() {
  $("list").innerHTML = "";
  for (const st of S.steps) {
    const s = S.songs[st.id];
    const tag = S.errors[st.id] ? `<span class="tag err">error ${S.errors[st.id]}</span>` : !s ? '<span class="tag none">game music</span>'
      : S.changed.has(st.id) ? '<span class="tag changed">your sync</span>' : '<span class="tag">default</span>';
    const d = document.createElement("div");
    d.className = "row" + (S.sel === st.id ? " sel" : "");
    d.innerHTML = `<b>${esc(st.label)}</b>${tag}<small>${s ? `${esc(s.title || s.yt)}${s.artist ? " — " + esc(s.artist) : ""} · ${s.bpm} BPM · from ${(+s.beat).toFixed(2)} s`
      : `no song · step tempo ${st.bpm} BPM`}</small>`;
    d.onclick = () => select(st.id);
    $("list").appendChild(d);
  }
}
const val = (id) => parseFloat($(id).value);
function current() {
  return { yt: youTubeId($("yt").value), bpm: val("bpm"), beat: val("beat"), title: $("title").value.trim(), artist: $("artist").value.trim() };
}
async function select(id) {
  S.sel = id;
  const st = S.steps.find((x) => x.id === id), s = S.songs[id] || {};
  $("stepName").textContent = `${st.label}`;
  $("cues").textContent = `${st.cues || ""} ${st.ref ? "(" + st.ref + ")" : ""}`;
  $("yt").value = s.yt ? `https://www.youtube.com/watch?v=${s.yt}` : "";
  $("bpm").value = s.bpm || st.bpm;
  $("beat").value = s.beat ?? 30;
  $("title").value = s.title || ""; $("artist").value = s.artist || "";
  S.taps = []; $("taps").textContent = "";
  msg("");
  renderList();
  if (s.yt) cueAt(s.yt, Math.max(0, (s.beat || 0) - 4 * 60 / (s.bpm || st.bpm)), false);
}
function msg(t) { $("msg").textContent = t; }

// ---------------------------------------------------------------- the player and the click track
async function ensureDeck() {
  if (S.deck) return S.deck;
  const YT = await loadYouTubeApi();
  if (!YT) { msg("YouTube cannot be reached from this browser."); return null; }
  S.deck = new Deck(YT, $("player"), 480, 270);
  await S.deck.ready;
  return S.deck;
}
async function cueAt(id, t, play = true) {
  const d = await ensureDeck();
  if (!d) return;
  d.load(id, t, false);
  d.setVol(90);
  if (!play) setTimeout(() => d.pause(), 400);
}
const actx = new (window.AudioContext || window.webkitAudioContext)();
function click(at, down) {
  const o = actx.createOscillator(), g = actx.createGain();
  o.frequency.value = down ? 1500 : 1000;
  g.gain.setValueAtTime(0.0001, at); g.gain.exponentialRampToValueAtTime(down ? 0.5 : 0.3, at + 0.002);
  g.gain.exponentialRampToValueAtTime(0.0001, at + 0.06);
  o.connect(g).connect(actx.destination); o.start(at); o.stop(at + 0.08);
}
let lastK = null, lastVt = 0;
setInterval(() => {
  const d = S.deck;
  if (!d) return;
  const vt = d.time(), c = current();
  $("vt").textContent = `${vt.toFixed(2)} s`;
  if (d.failed) { S.errors[S.sel] = d.failed.code; msg(`YouTube error ${d.failed.code}: this video cannot play on other sites (or does not exist). Try another upload.`); d.failed = null; renderList(); }
  if (!d.playing() || !(c.bpm > 0) || !isFinite(c.beat)) { lastK = null; return; }
  if (vt < lastVt - 0.05) lastK = null;               // seeked back
  lastVt = vt;
  const per = 60 / c.bpm, k = Math.ceil((vt - c.beat) / per - 1e-6), tk = c.beat + k * per, ahead = tk - vt;
  if (ahead < 0.15 && k !== lastK) {
    lastK = k;
    const down = ((k % 4) + 4) % 4 === 0;
    if ($("click").checked) click(actx.currentTime + Math.max(0, ahead), down);
    setTimeout(() => {
      const L = $("beatLight");
      L.className = k === 0 ? "down" : "on"; L.textContent = String((((k % 4) + 4) % 4) + 1);
      setTimeout(() => { L.className = ""; }, 110);
    }, Math.max(0, ahead * 1000));
  }
}, 25);

// ---------------------------------------------------------------- taps
function tap() {
  const d = S.deck;
  if (!d || !d.playing()) { msg("Play the song first, then tap on the beat."); return; }
  S.taps.push(d.time());
  if (S.taps.length > 32) S.taps.shift();
  const n = S.taps.length;
  if (n < 8) { $("taps").textContent = `${n} taps… (8 or more)`; return; }
  // least squares: tap time = a + i * period
  const xs = S.taps.map((_, i) => i), mx = (n - 1) / 2, my = S.taps.reduce((a, b) => a + b, 0) / n;
  let sxy = 0, sxx = 0;
  xs.forEach((x, i) => { sxy += (x - mx) * (S.taps[i] - my); sxx += (x - mx) ** 2; });
  const per = sxy / sxx, a = my - per * mx;
  if (!(per > 0.25 && per < 1.5)) { $("taps").textContent = "taps too uneven: start again"; S.taps = []; return; }
  const bpm = 60 / per, old = val("beat");
  const k = Math.round((old - a) / per);
  $("bpm").value = bpm.toFixed(2);
  $("beat").value = (a + k * per).toFixed(3);
  lastK = null;
  $("taps").textContent = `${n} taps: ${bpm.toFixed(1)} BPM, start ${(a + k * per).toFixed(2)} s`;
}

// ---------------------------------------------------------------- controls
$("playHook").onclick = () => {
  const c = current();
  if (!c.yt) { msg("Paste a YouTube link first."); return; }
  if (actx.state !== "running") actx.resume();
  lastK = null;
  cueAt(c.yt, Math.max(0, c.beat - 4 * 60 / c.bpm), true);
};
$("pause").onclick = () => S.deck && S.deck.pause();
$("back5").onclick = () => S.deck && S.deck.seek(S.deck.time() - 5);
$("fwd5").onclick = () => S.deck && S.deck.seek(S.deck.time() + 5);
$("loadYt").onclick = () => { const id = youTubeId($("yt").value); if (!id) { msg("That is not a YouTube link."); return; } delete S.errors[S.sel]; cueAt(id, val("beat") || 0, true); };
document.querySelectorAll("[data-bpm]").forEach((b) => { b.onclick = () => { $("bpm").value = (val("bpm") + +b.dataset.bpm).toFixed(2); lastK = null; }; });
document.querySelectorAll("[data-beat]").forEach((b) => {
  b.onclick = () => {
    const k = +b.dataset.beat, step = Math.abs(k) === 1 ? Math.sign(k) * 60 / val("bpm") : k;
    $("beat").value = (val("beat") + step).toFixed(3); lastK = null;
  };
});
$("tapBtn").onclick = tap;
addEventListener("keydown", (e) => { if (e.code === "Space" && e.target.tagName !== "INPUT") { e.preventDefault(); tap(); } });
async function post(body) {
  const r = await fetch(`${base}/game/songs`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }).then((x) => x.json());
  if (!r.ok) throw new Error(r.error || "not saved");
}
$("save").onclick = async () => {
  const c = current();
  if (!S.sel) return;
  if (!c.yt) { msg("Paste a YouTube link first."); return; }
  try { await post({ id: S.sel, ...c }); await loadData(); renderList(); msg("Saved: the next round uses it."); } catch (e) { msg(`Not saved: ${e.message}`); }
};
$("reset").onclick = async () => { if (!S.sel) return; try { await post({ id: S.sel, reset: true }); await loadData(); select(S.sel); msg("Back to the default song."); } catch (e) { msg(`Not saved: ${e.message}`); } };
$("none").onclick = async () => { if (!S.sel) return; try { await post({ id: S.sel, off: true }); await loadData(); select(S.sel); msg("This step uses the game's music."); } catch (e) { msg(`Not saved: ${e.message}`); } };

await loadData();
renderList();
const want = new URLSearchParams(location.search).get("step");
if (want && S.steps.some((s) => s.id === want)) select(want);
