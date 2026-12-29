// Watching a round's video with its music: the round's sound (the game's music, local song clips, the effects, as
// recorded in the page) plays along with the camera videos (the server records those without sound; the avatar video
// has the sound in it), and the round's YouTube songs play along from YouTube in a small visible player, following
// play, pause and seeking, with the same fade-outs as in the game.
//
//   const rp = new Replay(videoElement, ytHostElement);
//   rp.set({ sound: url | null, songs: [{yt, at, from, until}], ownSound: bool });   rp.stop();
import { loadYouTubeApi, Deck } from "./youtube.js";

const FADE = 1.2;

export class Replay {
  constructor(video, ytHost, { volume = 90 } = {}) {
    this.video = video; this.host = ytHost; this.volume = volume;
    this.audio = new Audio();
    this.audio.preload = "auto";
    this.songs = []; this.deck = null; this.deckLoading = null; this.cur = null;
    for (const ev of ["play", "pause", "seeked", "ended", "ratechange", "volumechange"]) video.addEventListener(ev, () => this.sync());
    this.timer = setInterval(() => this.sync(), 200);
  }
  set({ sound = null, songs = [], ownSound = false } = {}) {
    this.songs = (songs || []).filter((s) => s && s.yt && s.until > s.at);
    const src = !ownSound && sound ? sound : "";
    if (this.audio.getAttribute("src") !== src) { this.audio.pause(); if (src) this.audio.src = src; else this.audio.removeAttribute("src"); }
    this.cur = null;
    if (this.deck) { this.deck.setVol(0); this.deck.pause(); }
    this.host.classList.toggle("on", this.songs.length > 0);
    if (this.songs.length && !this.deck && !this.deckLoading) {
      this.deckLoading = loadYouTubeApi().then(async (YT) => {
        if (!YT) return;
        const d = new Deck(YT, this.host, 356, 200);
        await d.ready;
        this.deck = d;
      });
    }
    this.sync();
  }
  sync() {
    const v = this.video, t = v.currentTime, on = !v.paused && !v.ended;
    // the round's sound
    if (this.audio.getAttribute("src")) {
      this.audio.volume = v.muted ? 0 : v.volume;
      this.audio.playbackRate = v.playbackRate || 1;
      if (on) {
        if (Math.abs(this.audio.currentTime - t) > 0.25) { try { this.audio.currentTime = t; } catch { /* not loaded yet */ } }
        if (this.audio.paused) this.audio.play().catch(() => {});
      } else if (!this.audio.paused) this.audio.pause();
    }
    // the YouTube songs
    const d = this.deck;
    if (!d) return;
    const e = this.songs.find((s) => t >= s.at && t < s.until);
    if (!e || !on) {
      if (d.vol > 0 || d.playing()) { d.setVol(0); d.pause(); }
      this.cur = e || null;
      return;
    }
    const want = e.from + (t - e.at);
    if (this.cur !== e || d.id !== e.yt) {
      this.cur = e;
      d.load(e.yt, want, true);
      return;
    }
    if (!d.playing() && !d.buffering()) d.play();
    if (d.playing() && Math.abs(d.time() - want) > 0.35) d.seek(want + 0.1);
    // fade in at its start, out over its last FADE seconds (as heard in the game)
    const k = Math.max(0, Math.min(1, (t - e.at) / 0.3, (e.until - t) / FADE));
    d.setVol((v.muted ? 0 : v.volume) * this.volume * k);
  }
  stop() {
    this.video.pause();
    this.audio.pause();
    if (this.deck) { this.deck.setVol(0); this.deck.pause(); }
    this.cur = null;
  }
}
