// The RTX stage: the game drawn by Isaac Sim (isaac/groove.stage) and streamed into the page over WebRTC.
//
// The page keeps the music, the scoring and the HUD; the stage draws the avatars, the guide and the concert stage.
// This module (1) plays the stream in a <video> behind the HUD (NVIDIA's ov-web-rtc library), and (2) tells the stage
// what to draw: the round's steps with the tempo map in the pose server's clock (the stage runs on that machine),
// the tier, the energy, how well the player matches, and events (PERFECT, level up, results) for the confetti.
//
//   const link = new IsaacLink({ host, signal: 49300, media: 48300, control: 8640 });
//   if (await link.available()) await link.connect(videoEl, audioEl);
//   link.send({ phase, hooks, segs, tier, ... });  link.event("tierup");
const LIB = "../vendor/ov-web-rtc/ov-web-rtc.js";

export class IsaacLink {
  constructor({ host = location.hostname, signal = 49300, media = 48300, control = 8640 } = {}) {
    Object.assign(this, { host, signal, media, control });
    this.status = "off";
    this.stats = null;
    this.events = [];
    this.lastSent = 0;
    this.pending = null;
    this.errors = [];
  }

  url(path) { return `http://${this.host}:${this.control}${path}`; }

  // is the stage running? (its control port answers)
  async available(timeoutMs = 2500) {
    try {
      const c = new AbortController();
      const t = setTimeout(() => c.abort(), timeoutMs);
      const r = await fetch(this.url("/status"), { signal: c.signal, cache: "no-store" });
      clearTimeout(t);
      const s = await r.json();
      this.stageStatus = s;
      return !!s.ready;
    } catch {
      return false;
    }
  }

  // start the video stream; resolves true when the first frame plays, false on error or after timeoutMs. A failed or
  // timed-out attempt is shut down here: a stream client left running keeps retrying in the background and holds the
  // stage's only stream slot, so the next attempt (or another window) is refused as busy
  async connect(video, audio, timeoutMs = 15000) {
    this.close();                                      // never two clients at once
    this.status = "connecting";
    const attempt = this.attempt = (this.attempt || 0) + 1;
    let mod;
    try {
      mod = await import(LIB);
    } catch (e) {
      this.status = "no library";
      this.errors.push(`streaming library missing (${LIB}): ${e.message || e}`);
      return false;
    }
    const { AppStreamer, StreamType, LogLevel } = mod;
    const streamer = this.streamer = new AppStreamer();
    const mine = () => this.attempt === attempt && this.streamer === streamer;
    let fail = null;
    const started = new Promise((resolve) => {
      const t = setTimeout(() => resolve(false), timeoutMs);
      const ok = () => { clearTimeout(t); resolve(true); };
      video.addEventListener("playing", ok, { once: true });
      fail = () => { clearTimeout(t); video.removeEventListener("playing", ok); resolve(false); };
    });
    try {
      await streamer.connect({
        streamSource: StreamType.DIRECT, logLevel: LogLevel.WARN,
        streamConfig: {
          signalingServer: this.host, signalingPort: this.signal, mediaServer: this.host, mediaPort: this.media,
          width: 1920, height: 1080, fps: 60, videoElementId: video.id, audioElementId: audio.id,
          autoLaunch: true, cursor: "free", maxReconnects: 2, reconnectDelay: 1500,   // few: do not fight another window
          onStart: (e) => {
            if (!mine()) return;
            this.events.push(["start", e.status]);
            if (e.status === "success") this.status = "streaming";
            else if (e.status === "error") { this.status = "error"; this.errors.push(String(e.info || "stream error")); fail(); }
          },
          onStop: () => { if (mine()) this.status = "stopped"; },
          onTerminate: () => { if (mine()) this.status = "terminated"; },
          onStreamStats: (m) => { if (mine()) this.stats = (m.data && m.data.stats) || m.stats || null; },
        },
      });
    } catch (e) {
      this.errors.push(String((e && e.message) || e.info || e));
      fail();
    }
    const ok = await started;
    if (!ok && mine()) this.close();                   // timed out or failed: let go of the stream slot
    return ok && mine();
  }

  // end the stream (lets another window take it). Resolves once the stream library has said goodbye to the stage (at
  // most 2.5 s): a page that leaves right after a clean goodbye lets the next page connect at once, while a page that
  // just vanishes keeps the stage's single stream "busy" for up to a minute
  close() {
    const s = this.streamer;
    this.streamer = null;
    this.status = "off";
    if (!s) return Promise.resolve();
    let p;
    try { p = Promise.resolve(s.terminate()).catch(() => {}); } catch { p = Promise.resolve(); }
    return Promise.race([p, new Promise((r) => setTimeout(r, 2500))]);
  }

  // send the state now (merged with anything pending)
  send(state) {
    this.pending = Object.assign(this.pending || {}, state);
    if (state.events) this.pending.events = (this.pending.events || []).concat(state.events);
    this.flush();
  }
  event(name) { this.send({ events: [name] }); }
  flush() {
    if (!this.pending) return;
    const body = JSON.stringify(this.pending);
    this.pending = null;
    this.lastSent = performance.now();
    // text/plain: a "simple" request, no CORS preflight
    fetch(this.url("/state"), { method: "POST", body, headers: { "Content-Type": "text/plain" }, keepalive: true })
      .catch((e) => { if (this.errors.length < 20) this.errors.push(String(e.message || e)); });
  }
}
