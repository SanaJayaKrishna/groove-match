// YouTube songs for the dance steps, played by YouTube's own embedded player.
//
// Each step can have a song: the official upload on YouTube, its tempo and the time (in that video) of a downbeat at
// the hook (web/game/songs.json, fine-tuned with songs.html). The game dances the step at the song's tempo and lines
// its beats up with the playing video. YouTube's terms require the player to stay visible and the sound to stay with
// the picture, so the song plays in a small video window (at least 200 px high); nothing is downloaded or copied.
//
//   const yt = new YtSongs(boxElement);  await yt.init()      -> false without internet / API (game music then)
//   yt.cue(song, T)        start the song so that its downbeat `song.beat` is heard at audio time T (pre-roll muted)
//   yt.arrival(handle)     when (audio time) the song will reach its downbeat, measured from the playing video
//   yt.tick(now)           every ~100 ms: fades, drift correction, errors
//   yt.stop(fade)          fade out everything
// Times are on the game's audio clock (music.now()); the caller gives the clock in the constructor.
const API = "https://www.youtube.com/iframe_api";
let apiPromise = null;

export function loadYouTubeApi(timeoutMs = 9000) {
  if (apiPromise) return apiPromise;
  apiPromise = new Promise((resolve) => {
    if (window.YT && window.YT.Player) { resolve(window.YT); return; }
    const t = setTimeout(() => resolve(null), timeoutMs);
    const prev = window.onYouTubeIframeAPIReady;
    window.onYouTubeIframeAPIReady = () => { clearTimeout(t); if (prev) prev(); resolve(window.YT); };
    const s = document.createElement("script");
    s.src = API;
    s.async = true;
    s.onerror = () => { clearTimeout(t); resolve(null); };
    document.head.appendChild(s);
  });
  return apiPromise;
}

// the 11-character id from a YouTube link (watch?v=, youtu.be/, shorts/, embed/) or the id itself
export function youTubeId(text) {
  const s = String(text || "").trim();
  if (/^[A-Za-z0-9_-]{11}$/.test(s)) return s;
  const m = s.match(/(?:v=|youtu\.be\/|shorts\/|embed\/|live\/)([A-Za-z0-9_-]{11})/);
  return m ? m[1] : null;
}

const PLAYING = 1, BUFFERING = 3;

// one embedded player; its playback time is estimated between the API's updates (they come a few times a second)
export class Deck {
  constructor(YT, host, w = 356, h = 200) {
    this.el = document.createElement("div");
    this.el.className = "ytDeck";
    const inner = document.createElement("div");
    this.el.appendChild(inner);
    host.appendChild(this.el);
    this.vol = 0; this.target = 0; this.fadeRate = 0; this.id = null; this.failed = null; this.state = -1;
    this.lastRaw = -1; this.lastAt = 0;
    this.ready = new Promise((resolve) => {
      this.player = new YT.Player(inner, {
        width: w, height: h,
        playerVars: { controls: 0, disablekb: 1, fs: 0, rel: 0, iv_load_policy: 3, playsinline: 1, modestbranding: 1,
          origin: location.origin },
        events: {
          onReady: () => { this.player.setVolume(0); resolve(true); },
          onStateChange: (e) => { this.state = e.data; },
          onError: (e) => { this.failed = { code: e.data, id: this.id }; },
        },
      });
    });
  }
  load(id, start, muted = true) {
    this.id = id; this.failed = null; this.lastRaw = -1;
    this.setVol(muted ? 0 : this.vol);
    this.player.loadVideoById({ videoId: id, startSeconds: Math.max(0, start) });
  }
  playing() { return this.state === PLAYING; }
  buffering() { return this.state === BUFFERING; }
  time() {                                             // seconds into the video, now
    let raw = 0;
    try { raw = this.player.getCurrentTime() || 0; } catch { return 0; }
    const now = performance.now() / 1000;
    if (raw !== this.lastRaw) { this.lastRaw = raw; this.lastAt = now; }
    return this.playing() ? raw + Math.min(0.5, now - this.lastAt) : raw;
  }
  setVol(v) { this.vol = Math.max(0, Math.min(100, v)); try { this.player.setVolume(Math.round(this.vol)); } catch { /* not ready */ } }
  fadeTo(v, secs) { this.target = v; this.fadeRate = secs > 0 ? Math.abs(v - this.vol) / secs : Infinity; }
  step(dt) {
    if (this.vol === this.target) return;
    const d = Math.min(Math.abs(this.target - this.vol), this.fadeRate * dt);
    this.setVol(this.vol + Math.sign(this.target - this.vol) * d);
    if (this.vol === 0 && this.target === 0 && this.stopWhenSilent) { this.stopWhenSilent = false; try { this.player.pauseVideo(); } catch { /* gone */ } }
  }
  seek(t) { try { this.player.seekTo(Math.max(0, t), true); this.lastRaw = -1; } catch { /* gone */ } }
  pause() { try { this.player.pauseVideo(); } catch { /* gone */ } }
  play() { try { this.player.playVideo(); } catch { /* gone */ } }
}

// three decks: the next song pre-rolls muted on one while the current one plays (and the one before may still be
// fading out), then they cross-fade
export class YtSongs {
  constructor(box, clock, { volume = 90 } = {}) {
    this.box = box; this.now = clock; this.volume = volume; this.muted = false;
    this.decks = []; this.cur = null; this.ok = false; this.failedIds = new Set(); this.log = []; this.stalls = {};
  }
  async init() {
    const YT = await loadYouTubeApi();
    if (!YT) return (this.ok = false);
    this.decks = [new Deck(YT, this.box), new Deck(YT, this.box), new Deck(YT, this.box)];
    const r = await Promise.race([Promise.all(this.decks.map((d) => d.ready)), new Promise((res) => setTimeout(() => res(null), 9000))]);
    this.ok = !!r;
    return this.ok;
  }
  usable(song) { return this.ok && song && song.yt && !this.failedIds.has(song.yt); }
  // start `song` so that its downbeat (song.beat, seconds into the video) is heard at audio time T. Returns a handle.
  cue(song, T) {
    const deck = this.decks.find((d) => !d.handle || d.handle.state === "done" || d.handle.state === "failed");
    if (!deck) return null;
    const lead = T - this.now();
    const h = { song, T, deck, live: false, start: null, end: null, arrivals: [], state: "cueing" };
    deck.handle = h;
    deck.stopWhenSilent = false;
    deck.load(song.yt, song.beat - lead - 0.4, true);   // starts a little early: loading takes a moment
    return h;
  }
  // the measured audio time at which the cued song reaches its downbeat (median of recent estimates), or null
  arrival(h) {
    if (!h || h.deck.failed || !h.deck.playing()) return null;
    const est = this.now() + (h.song.beat - h.deck.time());
    h.arrivals.push(est);
    if (h.arrivals.length > 9) h.arrivals.shift();
    if (h.arrivals.length < 3) return null;
    const s = h.arrivals.slice().sort((a, b) => a - b);
    return s[s.length >> 1];
  }
  // the song's downbeat is heard at audio time T (the step's first beat); it becomes audible at `audibleAt` (T, or
  // earlier for the first step: during the count-in); the song before fades out across the change
  go(h, T, { audibleAt = T, fadeOut = 1.4 } = {}) {
    const old = this.cur;
    if (old && old !== h) this.release(old, T, fadeOut);
    h.live = true; h.start = T; h.audibleAt = audibleAt; h.state = "live";
    this.cur = h;
    this.log.push({ yt: h.song.yt, title: h.song.title, at: audibleAt, from: h.song.beat - (T - audibleAt), until: null });
  }
  // a song that was not ready on its step's first beat joins now, in step: moved to where the beat grid is
  join(h, T) {
    const now = this.now();
    h.deck.seek(h.song.beat + (now - T) + 0.15);
    this.go(h, T, { audibleAt: now + 0.1 });
    h.joinedLate = now;
  }
  cancel(h) {
    if (!h || h.state === "live" || h.state === "ending") return;
    h.state = "done"; h.deck.pause(); h.deck.handle = null;
  }
  release(h, T, fade = 1.4) {
    h.fadeAt = T - fade * 0.85; h.fadeLen = fade; h.state = "ending";
    const e = this.log.slice().reverse().find((x) => x.yt === h.song.yt && x.until === null);
    if (e) e.until = T + fade * 0.15;
  }
  // song position expected now for the live song
  expected(h, now) { return h.song.beat + (now - h.start); }
  // how far the live song is from the beat grid now (seconds; negative = the song is behind), median of recent checks
  offset(h) {
    if (!h || h.state !== "live" || !h.deck.playing()) return null;
    const e = h.deck.time() - this.expected(h, this.now());
    h.errs = (h.errs || []).concat([e]).slice(-7);
    if (h.errs.length < 5) return null;
    const s = h.errs.slice().sort((a, b) => a - b);
    return s[s.length >> 1];
  }
  // the beat grid was moved by d seconds (later > 0): the song is expected later too
  moved(h, d) { h.start += d; h.errs = []; }
  tick(dt) {
    const now = this.now();
    for (const d of this.decks) {
      const h = d.handle;
      if (!h) continue;
      if (d.failed && h.state !== "failed") {           // not embeddable, removed, no internet: game music instead
        this.failedIds.add(h.song.yt);
        h.state = "failed";
        if (this.onFail) this.onFail(h, d.failed);
        continue;
      }
      if (h.state === "live") {
        const target = this.muted ? 0 : this.volume;
        if (now >= h.audibleAt - 0.05 && d.target !== target) d.fadeTo(target, 0.25);
        // stalled (buffering for 1.5 s; 3 s during the count-in, where the drift check below puts it back on the beat)
        // or far off the beat after two corrections: give the step the game's music
        h.badSince = d.playing() ? null : (h.badSince ?? now);
        const far = d.playing() && now > h.start + 0.6 && Math.abs(d.time() - this.expected(h, now)) > 1.0 && (h.seeks || 0) >= 2;
        const patience = now < h.start ? 3.0 : 1.5;
        if ((h.badSince !== null && now - h.badSince > patience && now > h.audibleAt) || far) {
          h.stalls = (this.stalls[h.song.yt] = (this.stalls[h.song.yt] || 0) + 1);
          if (h.stalls >= 2) this.failedIds.add(h.song.yt);         // twice: not again in this session
          this.release(h, now + 0.4, 0.45);
          if (this.cur === h) this.cur = null;
          if (this.onStall) this.onStall(h, far ? "off the beat" : "stalled");
          d.step(dt);
          continue;
        }
        // drift: a buffering stall or a slow start; jump the video to where the beat grid is (beyond 0.3 s)
        if (now > h.audibleAt + 0.6 && d.playing()) {
          const err = d.time() - this.expected(h, now);
          if (Math.abs(err) > 0.3 && (!h.lastSeek || now - h.lastSeek > 2)) { d.seek(this.expected(h, now) + 0.15); h.lastSeek = now; h.seeks = (h.seeks || 0) + 1; }
        }
      } else if (h.state === "ending" && now >= h.fadeAt && !h.fading) {
        h.fading = true; d.stopWhenSilent = true; d.fadeTo(0, h.fadeLen);
      } else if (h.state === "ending" && h.fading && d.vol === 0) {
        h.state = "done"; d.handle = null;
      }
      d.step(dt);
    }
    // the visible window shows the song being heard (the live one; else the one fading out)
    const shown = (this.cur && this.cur.state === "live" && this.cur.deck) || this.decks.find((d) => d.handle && d.handle.state === "ending") || null;
    for (const d of this.decks) d.el.classList.toggle("front", d === shown);
  }
  audible() { return this.decks.some((d) => d.handle && (d.handle.state === "live" || d.handle.state === "ending")); }
  stop(fade = 1.2) {
    const now = this.now();
    for (const d of this.decks) {
      if (d.handle && (d.handle.state === "live" || d.handle.state === "cueing")) {
        if (d.handle.state === "live") this.release(d.handle, now + fade * 0.85, fade);
        else { d.handle.state = "done"; d.pause(); d.handle = null; }
      }
    }
    this.cur = null;
  }
  setMuted(m) { this.muted = m; for (const d of this.decks) if (d.handle && d.handle.state === "live") d.fadeTo(m ? 0 : this.volume, 0.2); }
}
