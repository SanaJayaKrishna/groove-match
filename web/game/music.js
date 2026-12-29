// Music and sound effects for the dance game, synthesised in the browser (Web Audio): original tracks made from a
// seed, so there is nothing to license, and the beat clock is exact (the guide, the music and the scoring all use
// the audio clock).
//
//   const m = new Music();  await m.resume();                 (after a click: browsers start audio only on a gesture)
//   m.play({ bpm: 104, style: "bhangra", seed: "hook1", countIn: 8 });
//   m.addSegment({ beat: 24, bpm: 132, style: "teenmaar", seed: "hook2" });   (a new hook: tempo and style change)
//   m.setEnd(48);                                             (the song ends on this beat)
//   m.beat() -> song beat now (negative during the count-in); m.timeOfBeat(b); m.setEnergy(0..1); m.sfx("perfect")
//
// The song is a list of segments, each with its own tempo and style, starting on whole beats (a tempo map). At every
// segment change the old music fades out over the last beats and the new one starts with a crash on its first beat.
// A segment can carry a real song (an audio clip of that dance step, clips.js): it starts on the segment's first
// beat at the clip's first downbeat, the game's own music is silent meanwhile, and it fades out at the next change.
// An analyser on the output gives the equalizer its levels (levels()). Styles are drum patterns (16 steps per bar), a bass pattern, a scale, chords and a lead voice: Indian
// film and folk (bhangra dhol, filmi tabla, Telugu teenmaar and Tamil kuthu on dappu, garba, war drums), Arabic
// maqsum, and western (house, pop, EDM, disco, funk, hip-hop boom-bap, Latin dembow).

const NOTE = (n) => 440 * Math.pow(2, (n - 69) / 12);
const SCALES = {
  minor: [0, 2, 3, 5, 7, 8, 10], major: [0, 2, 4, 5, 7, 9, 11], dorian: [0, 2, 3, 5, 7, 9, 10],
  mixolydian: [0, 2, 4, 5, 7, 9, 10], harmonic: [0, 2, 3, 5, 7, 8, 11], hijaz: [0, 1, 4, 5, 7, 8, 10],
};
const PROG = {
  minor: [[0, 2, 4], [5, 0, 2], [3, 5, 0], [4, 6, 1]], major: [[0, 2, 4], [4, 6, 1], [5, 0, 2], [3, 5, 0]],
  drone: [[0, 2, 4], [0, 2, 4], [6, 1, 3], [0, 2, 4]], hip: [[0, 2, 4], [0, 2, 4], [5, 0, 2], [3, 5, 0]],
};
// drums: 16 steps per bar; "x" hit, "o" soft hit, "X" accent
export const STYLES = {
  house: { scale: "minor", root: 57, prog: "minor", drums: { kick: "x...x...x...x...", clap: "....x.......x...", hat: "..x...x...x...x.", hatc: "x.x.x.x.x.x.x.x." }, bass: "..x...x...x...x.", chords: "stab", lead: "square", arp: true },
  pop: { scale: "major", root: 60, prog: "major", swing: 0.08, drums: { kick: "x.......x.x.....", clap: "....x.......x...", hatc: "x.x.x.x.x.x.x.x." }, bass: "x.o.x.o.x.o.x.o.", chords: "stab", lead: "triangle", arp: true },
  edm: { scale: "minor", root: 55, prog: "minor", drums: { kick: "x...x...x...x...", clap: "....x.......x...", hatc: "xoxoxoxoxoxoxoxo" }, bass: ".xxx.xxx.xxx.xxx", chords: "pad", lead: "sawtooth", arp: true },
  disco: { scale: "dorian", root: 57, prog: "minor", drums: { kick: "x...x...x...x...", clap: "....x.......x...", hat: "..x...x...x...x.", hatc: "o.o.o.o.o.o.o.o." }, bass: "x.o.x.o.x.o.x.o.", chords: "strings", lead: "square", arp: false },
  funk: { scale: "dorian", root: 52, prog: "hip", swing: 0.1, drums: { kick: "x..x..x...x..x..", snare: "....X.......X..o", hatc: "xoxoxoxoxoxoxoxo" }, bass: "x..x.ox...x.o.x.", chords: "keys", lead: "square" },
  hiphop: { scale: "minor", root: 53, prog: "hip", swing: 0.18, drums: { kick: "x......x..x.....", snare: "....X.......X...", hatc: "x.x.x.x.x.x.x.x." }, bass: "x......x..x.....", bassLen: 3, chords: "keys", lead: "triangle" },
  latin: { scale: "minor", root: 57, prog: "minor", drums: { kick: "x...x...x...x...", snare: "...x..x....x..x.", hatc: "x.x.x.x.x.x.x.x." }, bass: "x..x..x.x..x..x.", chords: "stab", lead: "triangle", arp: true },
  bhangra: { scale: "mixolydian", root: 57, prog: "drone", swing: 0.3, drums: { dhol: "X..x..x.X..x..x.", tilli: "..x...x...x...x.", clap: "....x.......x..." }, bass: "x...x...x...x...", chords: "pad", lead: "tumbi", drone: true },
  dhol: { scale: "harmonic", root: 50, prog: "drone", drums: { kick: "x...x...x...x...", tom: "x.x.x.x.X.x.x.x.", dhol: "X..x..x.X..x..x." }, bass: "x...x...x...x...", chords: "brass", lead: "brass", crashBars: 2 },
  bollywood: { scale: "harmonic", root: 57, prog: "minor", swing: 0.12, drums: { kick: "x.......x.......", clap: "....x.......x...", tabla: "X.xo.xo.X.xo.x.o" }, bass: "x..x..x.x..x..x.", chords: "strings", lead: "flute", drone: true },
  tollywood: { scale: "hijaz", root: 55, prog: "drone", drums: { kick: "x...x...x...x...", dappu: "X..x..x.X..x..x.", tilli: "..x...x...x...x." }, bass: "x..x..x.x..x..x.", chords: "pad", lead: "nadaswaram", drone: true },
  teenmaar: { scale: "hijaz", root: 55, prog: "drone", drums: { kick: "x...x...x...x...", dappu: "X.xxX.xxX.xxX.x.", snare: "....x.......x..." }, bass: "x..x..x.x..x..x.", chords: "pad", lead: "nadaswaram", drone: true },
  kuthu: { scale: "harmonic", root: 57, prog: "drone", drums: { kick: "x...x...x...x...", dappu: "X..x..x.X..x.xx.", clap: "....x.......x..." }, bass: "x.x.x.x.x.x.x.x.", chords: "stab", lead: "nadaswaram" },
  arabic: { scale: "hijaz", root: 57, prog: "drone", drums: { doum: "X.....x.X.......", tek: "..x..x....x..x.o", hatc: "o.o.o.o.o.o.o.o." }, bass: "x.....x.x.......", chords: "pad", lead: "oud", drone: true },
  garba: { scale: "major", root: 60, prog: "major", swing: 0.33, drums: { clave: "x..x..x.x..x..x.", dhol: "X...x...X...x...", tilli: "..x...x...x...x." }, bass: "x...x...x...x...", chords: "stab", lead: "flute" },
};

function seeded(str) {
  let h = 2166136261;
  for (const c of String(str)) h = Math.imul(h ^ c.charCodeAt(0), 16777619);
  return () => ((h = Math.imul(h ^ (h >>> 15), 2246822507) ^ Math.imul(h ^ (h >>> 13), 3266489909), (h >>> 0) / 4294967296));
}

export class Music {
  constructor() {
    const AC = window.AudioContext || window.webkitAudioContext;
    this.ctx = new AC({ latencyHint: "interactive" });
    const c = this.ctx;
    this.out = c.createDynamicsCompressor();
    this.out.threshold.value = -14; this.out.ratio.value = 4; this.out.attack.value = 0.003; this.out.release.value = 0.2;
    this.master = c.createGain();
    this.master.gain.value = 0.8;
    this.analyser = c.createAnalyser();                  // the equalizer's levels (passes the sound through)
    this.analyser.fftSize = 256; this.analyser.smoothingTimeConstant = 0.72;
    this.bins = new Uint8Array(this.analyser.frequencyBinCount);
    this.out.connect(this.master).connect(this.analyser).connect(c.destination);
    this.recDest = c.createMediaStreamDestination();   // what the player hears, for the round's recordings
    this.analyser.connect(this.recDest);
    this.clipBus = c.createGain();                       // real songs: not through the compressor or the tone filter
    this.clipBus.gain.value = 0.9;
    this.clipBus.connect(this.master);
    this.musicBus = c.createGain();
    this.musicBus.gain.value = 0.75;
    this.toneFilter = c.createBiquadFilter();           // the energy opens this filter
    this.toneFilter.type = "lowpass"; this.toneFilter.frequency.value = 6000; this.toneFilter.Q.value = 0.7;
    this.musicBus.connect(this.toneFilter).connect(this.out);
    this.sfxBus = c.createGain();
    this.sfxBus.gain.value = 0.7;
    this.sfxBus.connect(this.out);
    this.delay = c.createDelay(1.0);                     // echo for leads and arps
    this.fb = c.createGain(); this.fb.gain.value = 0.3;
    this.delayWet = c.createGain(); this.delayWet.gain.value = 0.25;
    this.delay.connect(this.fb).connect(this.delay);
    this.delay.connect(this.delayWet).connect(this.musicBus);
    const len = c.sampleRate * 2;
    this.noise = c.createBuffer(1, len, c.sampleRate);
    const d = this.noise.getChannelData(0);
    for (let i = 0; i < len; i++) d[i] = Math.random() * 2 - 1;
    this.playing = false;
    this.energy = 0.3;
    this.timer = null;
    this.segs = [];
  }

  async resume() { if (this.ctx.state !== "running") await this.ctx.resume(); return this.ctx.state; }
  // what the listener hears now, in song time (the output latency is subtracted)
  now() { return this.ctx.currentTime - (this.ctx.outputLatency || this.ctx.baseLatency || 0); }
  segAt(b) {
    let s = this.segs[0];
    for (const x of this.segs) { if (x.b <= b) s = x; else break; }
    return s;
  }
  timeOfBeat(b) { const s = this.segAt(b); return s ? s.t + (b - s.b) * s.spb : 0; }
  beat(at = this.now()) {
    if (!this.segs.length) return -999;
    let s = this.segs[0];
    for (const x of this.segs) { if (x.t <= at) s = x; else break; }
    return s.b + (at - s.t) / s.spb;
  }
  spbAt(b) { const s = this.segAt(b); return s ? s.spb : 0.5; }
  get spb() { return this.segs.length ? this.segAt(this.beat()).spb : 0.5; }
  setEnergy(e) {
    this.energy = Math.max(0, Math.min(1, e));
    this.toneFilter.frequency.setTargetAtTime(1800 + 9000 * this.energy, this.ctx.currentTime, 0.3);
  }
  setVolume(v) { this.master.gain.setTargetAtTime(v, this.ctx.currentTime, 0.05); }
  // the equalizer: n levels 0..1 from low to high frequencies (log spaced)
  levels(n = 24) {
    this.analyser.getByteFrequencyData(this.bins);
    const out = new Array(n), N = this.bins.length;
    for (let i = 0; i < n; i++) {
      const a = Math.floor(Math.pow(N, i / n)), b = Math.max(a + 1, Math.floor(Math.pow(N, (i + 1) / n)));
      let m = 0;
      for (let k = a; k < b && k < N; k++) m = Math.max(m, this.bins[k]);
      out[i] = m / 255;
    }
    return out;
  }
  // what is playing now: the segment, and its clip if it has one
  nowPlaying() {
    if (!this.segs.length) return null;
    const b = this.beat(), seg = this.segAt(Math.max(b, this.segs[0].b));
    const next = this.segs.find((x) => x.b > seg.b);
    return { seg, clip: seg.clip || null, style: seg.name, bpm: seg.bpm, beat: b, start: Math.max(0, seg.b),
      end: next ? next.b : this.end };
  }

  // ---------------------------------------------------------------- song
  makeSeg(b, t, bpm, style, seed, clip = null, yt = null) {
    const st = STYLES[style] || STYLES.house;
    const rnd = seeded(seed + ":" + style);
    const sc = SCALES[st.scale] || SCALES.minor;
    const motif = [];
    for (let i = 0; i < 16; i++) motif.push(rnd() < (i % 2 ? 0.45 : 0.75) ? Math.floor(rnd() * 6) : null);
    motif[0] = 0; motif[8] = motif[8] ?? 2;
    const vari = motif.map((n, i) => (i >= 8 && rnd() < 0.5 ? (n === null ? Math.floor(rnd() * 5) : null) : n));
    return {
      b, t, bpm, spb: 60 / bpm, style: st, name: style, motif, vari, prog: PROG[st.prog] || PROG.minor, clip, yt,
      arpShape: [0, 1, 2, 1, 2, 3, 2, 1].map((k) => (rnd() < 0.15 ? (k + 1) % 4 : k)),
      deg: (d, oct = 0) => st.root + sc[((d % 7) + 7) % 7] + 12 * (Math.floor(d / 7) + oct),
    };
  }
  // t0: when the count-in starts (audio time; default in 0.25 s). A YouTube song (yt) silences the game's music.
  play({ bpm = 120, style = "house", seed = "song", countIn = 8, end = null, clip = null, yt = null, t0 = null } = {}) {
    this.stop(0);
    this.countIn = countIn;
    t0 = Math.max(this.ctx.currentTime + 0.1, t0 ?? this.ctx.currentTime + 0.25);
    this.segs = [this.makeSeg(-countIn, t0, bpm, style, seed, clip, yt)];
    this.end = end;
    this.next16 = -countIn * 4;
    this.playing = true;
    this.timer = setInterval(() => this.schedule(), 25);
    this.schedule();
    return t0;
  }
  // a new segment (tempo/style change) from song beat `beat` on; must come before the scheduler gets there
  addSegment({ beat, bpm, style, seed, clip = null, yt = null }) {
    const t = this.timeOfBeat(beat);
    for (const s of this.segs) if (s.b >= beat) this.stopClip(s, 0.05);
    this.segs = this.segs.filter((s) => s.b < beat);
    const seg = this.makeSeg(beat, t, bpm, style, seed, clip, yt);
    this.segs.push(seg);
    return seg;
  }
  // move a coming segment's first beat to audio time t (to land on its song's downbeat); at most 0.6 s either way
  shiftSegment(seg, t) {
    const prev = this.segs[this.segs.indexOf(seg) - 1];
    const natural = prev ? prev.t + (seg.b - prev.b) * prev.spb : seg.t;
    seg.t = natural + Math.max(-0.6, Math.min(0.6, t - natural));
    return seg.t - natural;
  }
  setEnd(beat) { this.end = beat; }
  boundaries() { return this.segs.map((s) => s.b).filter((b) => b > 0); }

  stop(fade = 0.6) {
    if (this.timer) clearInterval(this.timer);
    this.timer = null;
    this.playing = false;
    for (const s of this.segs) this.stopClip(s, Math.max(0.05, fade));
    if (fade > 0) {
      const g = this.musicBus.gain, t = this.ctx.currentTime;
      g.cancelScheduledValues(t); g.setValueAtTime(g.value, t); g.linearRampToValueAtTime(0, t + fade);
      g.setValueAtTime(0.75, t + fade + 0.05);
      this.mutedUntil = t + fade;
    }
  }

  schedule() {
    this.clipTick();
    const ahead = this.ctx.currentTime + 0.12;
    while (this.playing) {
      const n = this.next16, b = n / 4;
      if (this.end !== null && b >= this.end + 4) { this.playing = false; break; }
      const seg = this.segAt(b);
      let t = this.timeOfBeat(b);
      if (n % 2 !== 0) t += (seg.style.swing || 0) * seg.spb / 4;
      if (t >= ahead) break;
      this.next16 += 1;
      if (this.mutedUntil && t < this.mutedUntil) continue;
      this.step(n, t, seg);
    }
  }

  // ---------------------------------------------------------------- real songs (clips)
  // when segment s ends (the next segment's first beat, or the song's end), in audio time; null if not known yet
  segEndTime(s) {
    const nx = this.segs.find((x) => x.b > s.b);
    const eb = nx ? nx.b : this.end;
    return eb === null || eb === undefined ? null : this.timeOfBeat(eb);
  }
  clipTick() {
    const now = this.ctx.currentTime;
    for (const s of this.segs) {
      const c = s.clip;
      if (!c) continue;
      const t0 = this.timeOfBeat(Math.max(0, s.b));          // the clip starts on the segment's first beat (after a count-in)
      const tEnd = this.segEndTime(s);
      if (!s.src && c.buffer && now > t0 - 0.3 && (tEnd === null || now < tEnd - 0.3) && !s.clipDone) {
        // start it on time, or late but in step: skip into the song by the time already gone
        const at = Math.max(t0, now + 0.03), into = c.start + (at - t0);
        if (into < c.buffer.duration - 0.2) {
          const src = this.ctx.createBufferSource(), g = this.ctx.createGain();
          src.buffer = c.buffer;
          if (tEnd === null || tEnd - t0 > c.buffer.duration - c.start - 0.1) {      // longer than the song: loop it
            src.loop = true; src.loopStart = c.start; src.loopEnd = c.buffer.duration;
          }
          g.gain.setValueAtTime(0, at);
          g.gain.linearRampToValueAtTime(1, at + (at > t0 ? 0.25 : 0.04));
          src.connect(g).connect(this.clipBus);
          src.start(at, into);
          s.src = src; s.srcGain = g; s.clipAt = at;
          src.onended = () => { if (s.src === src) { s.src = null; s.clipDone = true; } };
        } else s.clipDone = true;
      }
      // fade out before the segment ends (the next step's song, or the end of the round)
      if (s.src && tEnd !== null && s.fadeFor !== tEnd && tEnd - now < 2.2) {
        const fade = Math.min(1.6, Math.max(0.6, 2 * s.spb)), ending = this.end !== null && tEnd >= this.timeOfBeat(this.end) - 0.01;
        const from = Math.max(now + 0.02, ending ? tEnd : tEnd - fade), to = ending ? tEnd + 1.6 : tEnd + 0.12;
        const g = s.srcGain.gain;
        g.cancelScheduledValues(now);
        g.setValueAtTime(g.value, now);
        g.setValueAtTime(g.value, from);
        g.linearRampToValueAtTime(0, to);
        try { s.src.stop(to + 0.05); } catch { /* stopped */ }
        s.fadeFor = tEnd;
      }
    }
  }
  stopClip(s, fade = 0.3) {
    if (!s.src) return;
    const now = this.ctx.currentTime, g = s.srcGain.gain;
    g.cancelScheduledValues(now); g.setValueAtTime(g.value, now); g.linearRampToValueAtTime(0, now + fade);
    try { s.src.stop(now + fade + 0.05); } catch { /* stopped */ }
    s.src = null; s.clipDone = true;
  }

  // one 16th note of the song (n < 0: count-in)
  step(n, t, seg) {
    const st = seg.style, s16 = seg.spb / 4;
    if (n < 0) {                                        // count-in: hats, and a rising click on each beat
      if (n % 4 === 0) {
        const left = -n / 4;
        this.click(t, left <= 4 ? 1320 : 880, left <= 4 ? 0.35 : 0.2);
        if (left <= 4) this.kick(t, 0.6);
      }
      if (n % 2 === 0) this.hat(t, 0.08, false);
      return;
    }
    const beat = Math.floor(n / 4), sub = n % 4, i16 = n % 16;
    if (this.end !== null && beat >= this.end) {        // ending: one big chord and a crash (the song's clip fades)
      if (beat === this.end && sub === 0 && !seg.clip && !seg.yt) {
        this.crash(t, 0.5); this.kick(t, 1);
        this.chord(t, seg.prog[0], 1.6, 0.16, seg, "stab");
      }
      return;
    }
    const local = beat - Math.max(0, seg.b);            // beats into this segment
    const bar = Math.floor(local / 4), inBar = ((local % 4) + 4) % 4;
    const chordDeg = seg.prog[((bar % 4) + 4) % 4];
    const e = this.energy;
    const bounds = this.boundaries();
    const nextB = bounds.find((x) => x > beat);
    const segStart = bounds.includes(beat) && sub === 0;
    if (segStart) this.crash(t, seg.clip || seg.yt ? 0.2 : 0.4);
    // the last 2 beats before a new segment: this music fades out (a clip segment fades its song in clipTick)
    if (nextB !== undefined && nextB - beat === 2 && sub === 0 && !seg.clip && !seg.yt) {
      const g = this.musicBus.gain, tEnd = t + 2 * seg.spb;
      g.cancelScheduledValues(t); g.setValueAtTime(0.75, t); g.linearRampToValueAtTime(0.06, tEnd); g.setValueAtTime(0.75, tEnd + 0.005);
    }
    if (seg.clip || seg.yt) return;                     // a real song plays: none of the game's own music
    if (st.crashBars && inBar === 0 && sub === 0 && bar % st.crashBars === 0 && !segStart) this.crash(t, 0.22);
    // drums
    for (const [lane, pat] of Object.entries(st.drums)) {
      const ch = pat[i16];
      if (ch === "." || ch === undefined) continue;
      const v = ch === "X" ? 1.0 : ch === "x" ? 0.75 : 0.45;
      this.drum(lane, t, v);
    }
    if (st.drums.kick && st.drums.kick[i16] !== ".") this.duck(t, seg);
    // bass
    const bch = st.bass[i16];
    if (bch && bch !== ".") {
      const root = seg.deg(chordDeg[0], -2);
      this.bass(t, bch === "o" ? root + 12 : root, s16 * (st.bassLen || 1.6), seg);
    }
    // drone (tanpura-like root + fifth) for the Indian and Arabic styles
    if (st.drone && i16 === 0 && bar % 2 === 0) this.drone(t, seg.deg(0, -1), seg.spb * 8);
    // chords
    if (st.chords === "pad" || st.chords === "strings") { if (inBar === 0 && sub === 0) this.pad(t, chordDeg, seg.spb * 4, seg, st.chords); }
    else if (st.chords === "keys") { if ((sub === 0 && inBar === 0) || (sub === 2 && inBar === 1) || (sub === 0 && inBar === 3)) this.chord(t, chordDeg, s16 * 3, 0.06, seg, "keys"); }
    else if ((sub === 2 && inBar % 2 === 0) || (sub === 0 && inBar === 3)) this.chord(t, chordDeg, s16 * 1.5, 0.07, seg, st.chords);
    // arpeggio from the second bar, louder with energy
    if (st.arp && bar >= 1) {
      const k = seg.arpShape[(local * 4 + sub) % 8];
      const deg = chordDeg[k % 3] + (k === 3 ? 7 : 0);
      this.pluck(t, seg.deg(deg, 1), s16 * 0.9, 0.03 + 0.05 * e);
    }
    // lead melody from the 3rd bar on (2nd for the Indian leads), on eighth notes
    const leadFrom = ["tumbi", "flute", "nadaswaram", "oud"].includes(st.lead) ? 1 : 2;
    if (bar >= leadFrom && sub % 2 === 0 && e > 0.15) {
      const pos = (local % 8) * 2 + sub / 2;
      const pat = (bar % 4 === 3) ? seg.vari : seg.motif;
      const m = pat[pos];
      if (m !== null && m !== undefined) this.lead(t, seg.deg(chordDeg[0] + m, 1), s16 * 1.8, 0.05 + 0.05 * e, st.lead);
    }
  }

  // ---------------------------------------------------------------- instruments
  env(g, t, a, peak, d, sustain = 0) {
    g.gain.setValueAtTime(0.0001, t);
    g.gain.exponentialRampToValueAtTime(Math.max(peak, 0.0002), t + a);
    g.gain.exponentialRampToValueAtTime(Math.max(sustain, 0.0001), t + a + d);
  }
  noiseSrc(t, dur) {
    const s = this.ctx.createBufferSource();
    s.buffer = this.noise;
    s.start(t, Math.random() * 1.5, dur + 0.05);
    return s;
  }
  osc(t, type, f0, f1, dur, v, dest = this.musicBus, attack = 0.002) {
    const c = this.ctx, o = c.createOscillator(), g = c.createGain();
    o.type = type; o.frequency.setValueAtTime(f0, t);
    if (f1) o.frequency.exponentialRampToValueAtTime(f1, t + dur * 0.6);
    this.env(g, t, attack, v, dur);
    o.connect(g).connect(dest);
    o.start(t); o.stop(t + dur + 0.05);
  }
  band(t, freq, q, dur, v, type = "bandpass") {
    const c = this.ctx, f = c.createBiquadFilter(), g = c.createGain();
    f.type = type; f.frequency.value = freq; f.Q.value = q;
    const s = this.noiseSrc(t, dur);
    this.env(g, t, 0.001, v, dur);
    s.connect(f).connect(g).connect(this.musicBus);
  }
  drum(lane, t, v) {
    switch (lane) {
      case "kick": this.kick(t, v); break;
      case "clap": this.clap(t, 0.55 * v); break;
      case "snare": this.snare(t, 0.3 * v); this.osc(t, "triangle", 220, 160, 0.09, 0.25 * v); break;
      case "hat": this.hat(t, 0.16 * v, true); break;
      case "hatc": this.hat(t, 0.08 * v, false); break;
      case "tom": this.osc(t, "sine", 150, 90, 0.22, 0.55 * v); this.band(t, 400, 1, 0.05, 0.12 * v); break;
      case "dhol":                                       // dagga: a deep boom with a slap on top
        this.osc(t, "sine", 120, 55, 0.35, 0.8 * v); this.band(t, 700, 1.2, 0.05, 0.2 * v); break;
      case "tilli": this.osc(t, "sine", 620, 520, 0.07, 0.3 * v); this.band(t, 3200, 2, 0.04, 0.22 * v); break;
      case "dappu":                                      // frame drum: loud open slap
        this.osc(t, "sine", 210, 140, 0.16, 0.55 * v); this.band(t, 950, 1.4, 0.08, 0.5 * v); break;
      case "tabla":                                      // "na" ring, with a low "dha" on accents
        this.osc(t, "sine", 780, 760, 0.18, 0.22 * v); this.osc(t, "triangle", 1560, 1500, 0.06, 0.06 * v);
        if (v >= 1) this.osc(t, "sine", 140, 90, 0.3, 0.45);
        break;
      case "doum": this.osc(t, "sine", 95, 70, 0.32, 0.8 * v); break;
      case "tek": this.band(t, 1900, 3, 0.05, 0.4 * v); this.osc(t, "sine", 900, 850, 0.04, 0.15 * v); break;
      case "clave": this.osc(t, "sine", 2400, 2300, 0.05, 0.25 * v); break;
      default: break;
    }
  }
  kick(t, v = 1) {
    const c = this.ctx, o = c.createOscillator(), g = c.createGain();
    o.frequency.setValueAtTime(160, t);
    o.frequency.exponentialRampToValueAtTime(42, t + 0.12);
    this.env(g, t, 0.002, 0.9 * v, 0.32);
    o.connect(g).connect(this.musicBus);
    o.start(t); o.stop(t + 0.4);
  }
  clap(t, v) {
    const c = this.ctx, f = c.createBiquadFilter(), g = c.createGain();
    f.type = "bandpass"; f.frequency.value = 1600; f.Q.value = 0.9;
    for (const dt of [0, 0.011, 0.022]) {
      const s = this.noiseSrc(t + dt, 0.03), gg = c.createGain();
      this.env(gg, t + dt, 0.001, v, 0.025);
      s.connect(gg).connect(f);
    }
    const tail = this.noiseSrc(t + 0.03, 0.2);
    this.env(g, t + 0.03, 0.001, v * 0.6, 0.16);
    tail.connect(g).connect(f);
    f.connect(this.musicBus);
  }
  snare(t, v) {
    const c = this.ctx, f = c.createBiquadFilter(), g = c.createGain();
    f.type = "highpass"; f.frequency.value = 1200;
    const s = this.noiseSrc(t, 0.12);
    this.env(g, t, 0.001, v, 0.1);
    s.connect(f).connect(g).connect(this.musicBus);
  }
  hat(t, v, open) {
    const c = this.ctx, f = c.createBiquadFilter(), g = c.createGain();
    f.type = "highpass"; f.frequency.value = 7500;
    const dur = open ? 0.18 : 0.04;
    const s = this.noiseSrc(t, dur);
    this.env(g, t, 0.001, v, dur);
    s.connect(f).connect(g).connect(this.musicBus);
  }
  crash(t, v) {
    const c = this.ctx, f = c.createBiquadFilter(), g = c.createGain();
    f.type = "highpass"; f.frequency.value = 4500;
    const s = this.noiseSrc(t, 1.6);
    this.env(g, t, 0.002, v, 1.5);
    s.connect(f).connect(g).connect(this.musicBus);
  }
  riser(t, dur) {
    const c = this.ctx, f = c.createBiquadFilter(), g = c.createGain();
    f.type = "bandpass"; f.Q.value = 3;
    f.frequency.setValueAtTime(400, t); f.frequency.exponentialRampToValueAtTime(7000, t + dur);
    g.gain.setValueAtTime(0.0001, t); g.gain.exponentialRampToValueAtTime(0.28, t + dur);
    g.gain.linearRampToValueAtTime(0, t + dur + 0.02);
    const s = this.noiseSrc(t, dur);
    s.connect(f).connect(g).connect(this.musicBus);
  }
  click(t, freq, v) {
    const c = this.ctx, o = c.createOscillator(), g = c.createGain();
    o.type = "square"; o.frequency.value = freq;
    this.env(g, t, 0.001, v * 0.5, 0.06);
    o.connect(g).connect(this.musicBus);
    o.start(t); o.stop(t + 0.1);
  }
  duck(t, seg) {                                        // pads and stabs dip on every kick (pumping)
    if (!this.padBus) {
      this.padBus = this.ctx.createGain();
      this.padBus.connect(this.musicBus);
    }
    const g = this.padBus.gain;
    g.setValueAtTime(0.3, t);
    g.linearRampToValueAtTime(1, t + (seg ? seg.spb : 0.5) * 0.6);
  }
  bass(t, note, dur, seg) {
    const c = this.ctx, o = c.createOscillator(), sub = c.createOscillator(), f = c.createBiquadFilter(), g = c.createGain();
    o.type = "sawtooth"; o.frequency.value = NOTE(note);
    sub.type = "sine"; sub.frequency.value = NOTE(note);
    f.type = "lowpass"; f.Q.value = 6;
    f.frequency.setValueAtTime(300 + 900 * this.energy, t);
    f.frequency.exponentialRampToValueAtTime(140, t + dur);
    this.env(g, t, 0.004, 0.3, dur);
    o.connect(f); sub.connect(f);
    f.connect(g).connect(this.musicBus);
    o.start(t); sub.start(t); o.stop(t + dur + 0.05); sub.stop(t + dur + 0.05);
  }
  drone(t, note, dur) {
    const c = this.ctx, f = c.createBiquadFilter(), g = c.createGain();
    f.type = "lowpass"; f.frequency.value = 1400;
    g.gain.setValueAtTime(0.0001, t);
    g.gain.exponentialRampToValueAtTime(0.035, t + 0.4);
    g.gain.setValueAtTime(0.035, t + dur - 0.3);
    g.gain.exponentialRampToValueAtTime(0.0001, t + dur + 0.2);
    for (const [n, det] of [[note, -4], [note + 7, 3], [note + 12, 0]]) {
      const o = c.createOscillator();
      o.type = "sawtooth"; o.frequency.value = NOTE(n); o.detune.value = det;
      o.connect(f); o.start(t); o.stop(t + dur + 0.3);
    }
    f.connect(g).connect(this.musicBus);
  }
  chord(t, degs, dur, v, seg, kind = "stab") {
    if (!this.padBus) this.duck(t, seg);
    const c = this.ctx, f = c.createBiquadFilter(), g = c.createGain();
    f.type = "lowpass"; f.frequency.value = kind === "keys" ? 1800 : kind === "brass" ? 1500 + 2000 * this.energy : 2400;
    this.env(g, t, kind === "brass" ? 0.03 : 0.004, v * (kind === "brass" ? 1.3 : 1), dur + 0.12);
    const voices = kind === "keys" ? [["sine", 0], ["triangle", 4]] : kind === "brass" ? [["sawtooth", -8], ["sawtooth", 7]] : [["square", -6], ["triangle", 5]];
    for (const d of degs) for (const [type, det] of voices) {
      const o = c.createOscillator();
      o.type = type; o.frequency.value = NOTE(seg.deg(d)); o.detune.value = det;
      o.connect(f); o.start(t); o.stop(t + dur + 0.2);
    }
    f.connect(g).connect(this.padBus);
  }
  pad(t, degs, dur, seg, kind) {
    if (!this.padBus) this.duck(t, seg);
    const c = this.ctx, f = c.createBiquadFilter(), g = c.createGain();
    f.type = "lowpass"; f.frequency.value = (kind === "strings" ? 1600 : 900) + 2500 * this.energy;
    const a = kind === "strings" ? 0.4 : 0.25, peak = kind === "strings" ? 0.05 : 0.06;
    g.gain.setValueAtTime(0.0001, t);
    g.gain.exponentialRampToValueAtTime(peak, t + a);
    g.gain.setValueAtTime(peak, t + dur - 0.2);
    g.gain.exponentialRampToValueAtTime(0.0001, t + dur + 0.1);
    for (const d of degs) for (const det of [-9, 0, 9]) {
      const o = c.createOscillator();
      o.type = "sawtooth"; o.frequency.value = NOTE(seg.deg(d)); o.detune.value = det;
      o.connect(f); o.start(t); o.stop(t + dur + 0.2);
    }
    f.connect(g).connect(this.padBus);
  }
  pluck(t, note, dur, v) {
    const c = this.ctx, o = c.createOscillator(), f = c.createBiquadFilter(), g = c.createGain();
    o.type = "square"; o.frequency.value = NOTE(note);
    f.type = "lowpass"; f.frequency.setValueAtTime(3500, t); f.frequency.exponentialRampToValueAtTime(600, t + dur);
    this.env(g, t, 0.002, v, dur);
    o.connect(f).connect(g);
    g.connect(this.musicBus); g.connect(this.delay);
    o.start(t); o.stop(t + dur + 0.05);
  }
  lead(t, note, dur, v, kind = "square") {
    const c = this.ctx, o = c.createOscillator(), lfo = c.createOscillator(), lg = c.createGain(), g = c.createGain();
    const f = c.createBiquadFilter();
    let type = kind, vib = 6, out = o, peak = v, d = dur;
    f.type = "lowpass"; f.frequency.value = 9000;
    if (kind === "tumbi") { type = "square"; note += 12; vib = 0; d = dur * 0.5; f.frequency.value = 3800; }
    else if (kind === "flute") { type = "triangle"; vib = 14; peak = v * 1.3; }
    else if (kind === "nadaswaram") { type = "sawtooth"; vib = 22; f.type = "bandpass"; f.frequency.value = 1300; f.Q.value = 1.2; peak = v * 1.8; }
    else if (kind === "oud") { type = "sawtooth"; vib = 0; d = dur * 0.8; f.frequency.setValueAtTime(3000, t); f.frequency.exponentialRampToValueAtTime(500, t + d); }
    else if (kind === "brass") { type = "sawtooth"; vib = 4; f.frequency.setValueAtTime(800, t); f.frequency.linearRampToValueAtTime(2600, t + 0.05); peak = v * 1.2; }
    o.type = type; o.frequency.value = NOTE(note);
    lfo.frequency.value = 5.5; lg.gain.value = vib;
    lfo.connect(lg).connect(o.detune);
    g.gain.setValueAtTime(0.0001, t);
    g.gain.exponentialRampToValueAtTime(peak, t + (kind === "flute" || kind === "nadaswaram" ? 0.03 : 0.01));
    g.gain.setValueAtTime(peak, t + d * 0.7);
    g.gain.exponentialRampToValueAtTime(0.0001, t + d);
    out.connect(f).connect(g);
    g.connect(this.musicBus); g.connect(this.delay);
    o.start(t); lfo.start(t); o.stop(t + d + 0.05); lfo.stop(t + d + 0.05);
  }

  // ---------------------------------------------------------------- sound effects
  tone(t, freq, dur, v, type = "sine", glideTo = null) {
    const c = this.ctx, o = c.createOscillator(), g = c.createGain();
    o.type = type; o.frequency.setValueAtTime(freq, t);
    if (glideTo) o.frequency.exponentialRampToValueAtTime(glideTo, t + dur);
    this.env(g, t, 0.004, v, dur);
    o.connect(g).connect(this.sfxBus);
    o.start(t); o.stop(t + dur + 0.05);
  }
  sparkle(t, v = 0.15) {
    const c = this.ctx, f = c.createBiquadFilter(), g = c.createGain();
    f.type = "highpass"; f.frequency.value = 9000;
    const s = this.noiseSrc(t, 0.25);
    this.env(g, t, 0.002, v, 0.25);
    s.connect(f).connect(g).connect(this.sfxBus);
  }
  sfx(name, k = 0) {
    const t = this.ctx.currentTime + 0.005;
    switch (name) {
      case "perfect": this.tone(t, NOTE(88), 0.12, 0.22); this.tone(t + 0.06, NOTE(95), 0.22, 0.22); this.sparkle(t + 0.05); break;
      case "great": this.tone(t, NOTE(91), 0.18, 0.2); break;
      case "good": this.tone(t, NOTE(84), 0.12, 0.13, "triangle"); break;
      case "miss": this.tone(t, 160, 0.12, 0.08, "sine", 90); break;
      case "combo": [72, 76, 79, 84, 88].forEach((n, i) => this.tone(t + i * 0.05, NOTE(n + Math.min(k, 12)), 0.16, 0.16, "square")); break;
      case "tick": this.tone(t, NOTE(84), 0.06, 0.18, "square"); break;
      case "go": this.tone(t, NOTE(84), 0.3, 0.22, "sawtooth"); this.tone(t, NOTE(91), 0.3, 0.18, "square"); break;
      case "star": [0, 4, 7, 12].forEach((d, i) => this.tone(t + i * 0.035, NOTE(79 + 5 * k + d), 0.5, 0.14, "triangle")); this.sparkle(t, 0.2); break;
      case "count": this.tone(t, NOTE(96 + (k % 5)), 0.025, 0.05, "square"); break;
      case "levelup": [60, 64, 67, 72, 76, 79, 84].forEach((n, i) => this.tone(t + i * 0.07, NOTE(n), 0.35, 0.15, "square")); break;
      case "tierup": [67, 71, 74, 79, 83, 86].forEach((n, i) => this.tone(t + i * 0.05, NOTE(n + 2 * k), 0.3, 0.16, "sawtooth")); this.sparkle(t + 0.25, 0.25); this.sfx("whoosh"); break;
      case "tierstay": this.tone(t, NOTE(79), 0.14, 0.14, "triangle"); this.tone(t + 0.12, NOTE(79), 0.2, 0.14, "triangle"); break;
      case "tierdown": this.tone(t, NOTE(76), 0.16, 0.12, "triangle"); this.tone(t + 0.12, NOTE(72), 0.25, 0.12, "triangle"); break;
      case "best": [72, 79, 84, 88, 91, 96].forEach((n, i) => this.tone(t + i * 0.09, NOTE(n), 0.45, 0.15, "sawtooth")); this.sparkle(t + 0.4, 0.25); break;
      case "pop": {
        const c = this.ctx, f = c.createBiquadFilter(), g = c.createGain();
        f.type = "bandpass"; f.frequency.setValueAtTime(3000, t); f.frequency.exponentialRampToValueAtTime(300, t + 0.15); f.Q.value = 2;
        const s = this.noiseSrc(t, 0.2);
        this.env(g, t, 0.002, 0.5, 0.18);
        s.connect(f).connect(g).connect(this.sfxBus);
        break;
      }
      case "cheer": {                                     // a crowd-like swell of filtered noise
        const c = this.ctx, f = c.createBiquadFilter(), g = c.createGain(), lfo = c.createOscillator(), lg = c.createGain();
        f.type = "bandpass"; f.frequency.value = 1100; f.Q.value = 0.6;
        lfo.frequency.value = 9; lg.gain.value = 0.05;
        lfo.connect(lg).connect(g.gain);
        g.gain.setValueAtTime(0.0001, t); g.gain.exponentialRampToValueAtTime(0.18, t + 0.4); g.gain.exponentialRampToValueAtTime(0.0001, t + 2.4);
        const s = this.noiseSrc(t, 2.5);
        s.connect(f).connect(g).connect(this.sfxBus);
        lfo.start(t); lfo.stop(t + 2.5);
        break;
      }
      case "whoosh": {
        const c = this.ctx, f = c.createBiquadFilter(), g = c.createGain();
        f.type = "bandpass"; f.Q.value = 1.5; f.frequency.setValueAtTime(500, t); f.frequency.exponentialRampToValueAtTime(4000, t + 0.3);
        const s = this.noiseSrc(t, 0.35);
        this.env(g, t, 0.05, 0.2, 0.3);
        s.connect(f).connect(g).connect(this.sfxBus);
        break;
      }
      default: break;
    }
  }
}
