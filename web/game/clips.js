// Real songs for the dance steps: the audio clips in the server's <data>/audio/steps/ folder (server/audio_clips.py).
//
//   const clips = new Clips(base, audioCtx);  await clips.list();          which steps have a song
//   clips.has(id); clips.info(id) -> {title, artist, bpm, start, file}    (bpm/start known once analysed)
//   clips.analyseAll(natural)       in the background: tempo and first downbeat of every song (cached per file)
//   await clips.load(id) -> {buffer, start, bpm, title, artist}           the decoded song, ready for music.js
//
// The guide dances a step at its song's tempo, so the song must have a known tempo (clips.json "bpm", else measured
// here) and a first downbeat (clips.json "start" = where to begin, else the first strong beat). Measuring: an onset
// envelope (rise of loudness, 100 frames/s) over 40 s, its autocorrelation over 70-190 BPM gives the tempo (the
// octave nearest the step's own tempo), and the beat grid that best fits the onsets gives the downbeat.
const CACHE = "groovematch.clips.v1";

export class Clips {
  constructor(base, ctx) {
    this.base = base;
    this.ctx = ctx;
    this.items = {};
    this.meta = (() => { try { return JSON.parse(localStorage.getItem(CACHE)) || {}; } catch { return {}; } })();
    this.loaded = new Map();       // id -> Promise of the decoded clip (the last few only)
    this.dir = "";
  }

  async list() {
    try {
      const d = await fetch(`${this.base}/game/audio`, { cache: "no-store" }).then((r) => r.json());
      this.items = d.clips || {};
      this.dir = d.dir || "";
      this.count = d.count || 0;
    } catch { this.items = {}; }
    return this.items;
  }
  has(id) { return !!this.items[id]; }
  key(id) { const c = this.items[id]; return c ? `${c.file}:${c.bytes}` : ""; }
  // what is known about a step's song: the server's details, else what was measured here
  info(id) {
    const c = this.items[id];
    if (!c) return null;
    const m = this.meta[this.key(id)] || {};
    return { title: c.title || c.file.replace(/\.[^.]+$/, "").replace(/^[^ ]+ - /, ""), artist: c.artist || "",
      bpm: c.bpm || m.bpm || null, start: c.start ?? m.start ?? null, file: c.file, measured: !c.bpm && !!m.bpm };
  }
  ready(id) { const i = this.info(id); return !!(i && i.bpm && i.start !== null); }

  async fetchBuffer(id) {
    const c = this.items[id];
    const data = await fetch(`${this.base}${c.url}`).then((r) => { if (!r.ok) throw new Error(`${r.status}`); return r.arrayBuffer(); });
    return await this.ctx.decodeAudioData(data);
  }

  // tempo and downbeat of every song not measured yet (one after another, in the background)
  // first = the step ids to measure first (the chosen category's, easy ones first); can change while it runs
  analyseAll(naturalOf = () => 110, first = null) {
    if (first) this.first = first;
    if (!this.analysing) this.analysing = this._analyseAll(naturalOf).finally(() => { this.analysing = null; });
    return this.analysing;
  }
  async _analyseAll(naturalOf) {
    const tried = new Set();
    for (;;) {
      const todo = Object.keys(this.items).filter((x) => !this.ready(x) && !tried.has(x));
      if (!todo.length) break;
      const id = (this.first || []).find((x) => todo.includes(x)) || todo[0];
      tried.add(id);
      try {
        const buf = await this.fetchBuffer(id);
        const c = this.items[id];
        const a = analyse(buf, naturalOf(id), c.bpm || null, c.start ?? null);
        this.meta[this.key(id)] = a;
        try { localStorage.setItem(CACHE, JSON.stringify(this.meta)); } catch { /* full */ }
      } catch (e) { this.meta[this.key(id)] = { error: String(e.message || e) }; }
    }
  }

  // the decoded song for a step, with its tempo and downbeat (measured now if not yet known)
  load(id, natural = 110) {
    if (!this.items[id]) return Promise.resolve(null);
    if (this.loaded.has(id)) return this.loaded.get(id);
    const p = (async () => {
      const buffer = await this.fetchBuffer(id);
      if (!this.ready(id)) {
        const c = this.items[id];
        this.meta[this.key(id)] = analyse(buffer, natural, c.bpm || null, c.start ?? null);
        try { localStorage.setItem(CACHE, JSON.stringify(this.meta)); } catch { /* full */ }
      }
      const i = this.info(id);
      return { id, buffer, start: i.start, bpm: i.bpm, title: i.title, artist: i.artist };
    })().catch(() => null);
    this.loaded.set(id, p);
    while (this.loaded.size > 6) this.loaded.delete(this.loaded.keys().next().value);   // a few decoded songs only
    return p;
  }
}

// tempo (BPM, the octave nearest `natural`) and the first downbeat (seconds) of a decoded song
export function analyse(buf, natural = 110, bpmGiven = null, startGiven = null) {
  const sr = buf.sampleRate, hop = Math.round(sr / 100);            // 100 frames a second
  const x = buf.getChannelData(0), y = buf.numberOfChannels > 1 ? buf.getChannelData(1) : null;
  const from = Math.max(0, Math.floor((startGiven || 0) * sr) - hop);
  const n = Math.min(Math.floor((x.length - from) / hop), 4000);    // 40 s
  if (n < 400) return { bpm: bpmGiven || natural, start: startGiven || 0, short: true };
  const env = new Float32Array(n);
  let prev = 0;
  for (let i = 0; i < n; i++) {
    let e = 0;
    const o = from + i * hop;
    for (let k = 0; k < hop; k += 2) { const v = y ? (x[o + k] + y[o + k]) * 0.5 : x[o + k]; e += v * v; }
    const le = Math.log(1e-6 + e / (hop / 2));
    env[i] = Math.max(0, le - prev);                                 // onsets: loudness rising
    prev = le;
  }
  let mean = 0;
  for (let i = 0; i < n; i++) mean += env[i];
  mean /= n;
  for (let i = 0; i < n; i++) env[i] = Math.max(0, env[i] - mean);
  let bpm = bpmGiven;
  if (!bpm) {
    let best = 0, bestLag = 50;
    for (let lag = Math.round(6000 / 190); lag <= Math.round(6000 / 70); lag++) {
      let s = 0;
      for (let i = lag; i < n; i++) s += env[i] * env[i - lag];
      const b = 6000 / lag, w = Math.exp(-0.5 * Math.pow(Math.log2(b / 120) / 0.9, 2));   // mild preference near 120
      if (s * w > best) { best = s * w; bestLag = lag; }
    }
    // refine (parabola through the neighbours) and take the octave nearest the step's own tempo
    const ac = (lag) => { let s = 0; for (let i = lag; i < n; i++) s += env[i] * env[i - lag]; return s; };
    const a = ac(bestLag - 1), b = ac(bestLag), c = ac(bestLag + 1), den = a - 2 * b + c;
    const lag = bestLag + (den < 0 ? 0.5 * (a - c) / den : 0);
    bpm = 6000 / lag;
    for (const k of [0.5, 2]) if (Math.abs(Math.log2(bpm * k / natural)) < Math.abs(Math.log2(bpm / natural))) bpm *= k;
    bpm = Math.round(bpm * 10) / 10;
  }
  // the beat grid that fits the onsets best (tempo within +-1.5 % when measured, and phase): its phase is the downbeat
  const fit = (b) => {
    const per = 6000 / b;
    let bs = -1, bp = 0;
    for (let ph = 0; ph < per; ph += 0.5) {
      let s = 0;
      for (let t = ph; t < n; t += per) s += (env[Math.floor(t)] || 0) + (env[Math.floor(t) + 1] || 0) * 0.5;
      if (s > bs) { bs = s; bp = ph; }
    }
    return [bs, bp];
  };
  let [bestS, bestPh] = fit(bpm);
  if (!bpmGiven) {
    const b0 = bpm;
    for (let b = b0 * 0.985; b <= b0 * 1.015; b += 0.05) {
      const [sc, ph] = fit(b);
      if (sc > bestS) { bestS = sc; bestPh = ph; bpm = Math.round(b * 100) / 100; }
    }
  }
  const period = 6000 / bpm;
  // begin at the first grid beat at the given start, else once the song is clearly playing (skips silence)
  let first = 0;
  if (startGiven !== null && startGiven !== undefined) first = (startGiven * sr - from) / hop;
  else {
    let loud = 0;
    for (let i = 0; i < n; i++) loud = Math.max(loud, env[i]);
    while (first < n && env[first] < 0.3 * loud) first++;
  }
  let t = bestPh;
  while (t < first - 3) t += period;                                // a grid beat up to 30 ms before the first sound counts
  return { bpm, start: +((from + t * hop) / sr).toFixed(3) };
}
