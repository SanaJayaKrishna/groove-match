// Confetti on a full-screen canvas: bursts (from a point, upwards) and rain (from the top), paper that flutters.
const COLORS = ["#ff3fd0", "#3fe8ff", "#ffe14f", "#7cff6b", "#ff8a3d", "#b388ff", "#ffffff"];

export class Confetti {
  constructor(canvas) {
    this.c = canvas;
    this.g = canvas.getContext("2d");
    this.parts = [];
    this.running = false;
    const fit = () => {
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      canvas.width = innerWidth * dpr; canvas.height = innerHeight * dpr;
      this.g.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    addEventListener("resize", fit);
    fit();
  }
  add(x, y, vx, vy, colors) {
    const shape = Math.random();
    this.parts.push({ x, y, vx, vy, rot: Math.random() * 6.28, vr: (Math.random() - 0.5) * 0.4,
      w: 6 + Math.random() * 7, h: 4 + Math.random() * 5, color: colors[Math.floor(Math.random() * colors.length)],
      shape: shape < 0.15 ? "star" : shape < 0.35 ? "circle" : "rect", life: 1, wob: Math.random() * 6.28,
      fade: 0.004 + Math.random() * 0.004 });
  }
  burst(x, y, n = 80, { power = 14, spread = 1.1, colors = COLORS } = {}) {
    for (let i = 0; i < n; i++) {
      const a = -Math.PI / 2 + (Math.random() - 0.5) * 2 * spread, v = power * (0.45 + Math.random() * 0.75);
      this.add(x, y, Math.cos(a) * v, Math.sin(a) * v, colors);
    }
    this.start();
  }
  // two cannons from the bottom corners
  cannons(n = 120) {
    for (const [x, dir] of [[0, 1], [innerWidth, -1]]) {
      for (let i = 0; i < n / 2; i++) {
        const a = -Math.PI / 2 + dir * (0.35 + Math.random() * 0.45), v = 16 + Math.random() * 14;
        this.add(x, innerHeight, Math.cos(a) * v, Math.sin(a) * v, COLORS);
      }
    }
    this.start();
  }
  rain(seconds = 3, perFrame = 4) {
    const until = performance.now() + seconds * 1000;
    const drop = () => {
      for (let i = 0; i < perFrame; i++) this.add(Math.random() * innerWidth, -20, (Math.random() - 0.5) * 2, 2 + Math.random() * 3, COLORS);
      this.start();
      if (performance.now() < until) requestAnimationFrame(drop);
    };
    drop();
  }
  start() {
    if (this.running) return;
    this.running = true;
    const step = () => {
      const g = this.g;
      g.clearRect(0, 0, innerWidth, innerHeight);
      this.parts = this.parts.filter((p) => p.life > 0 && p.y < innerHeight + 40);
      for (const p of this.parts) {
        p.vy += 0.32; p.vx *= 0.985; p.vy *= 0.985;
        p.wob += 0.15;
        p.x += p.vx + Math.sin(p.wob) * 0.8; p.y += Math.min(p.vy, 7);
        p.rot += p.vr; p.life -= p.fade;
        g.save();
        g.globalAlpha = Math.max(0, Math.min(1, p.life * 2));
        g.translate(p.x, p.y); g.rotate(p.rot);
        g.scale(1, Math.abs(Math.cos(p.wob)) * 0.8 + 0.2);
        g.fillStyle = p.color;
        if (p.shape === "circle") { g.beginPath(); g.arc(0, 0, p.h / 1.6, 0, 6.28); g.fill(); }
        else if (p.shape === "star") {
          g.beginPath();
          for (let k = 0; k < 10; k++) { const r = k % 2 ? p.w / 3 : p.w / 1.2, a = k * Math.PI / 5; g.lineTo(Math.cos(a) * r, Math.sin(a) * r); }
          g.fill();
        } else g.fillRect(-p.w / 2, -p.h / 2, p.w, p.h);
        g.restore();
      }
      if (this.parts.length) requestAnimationFrame(step);
      else { this.running = false; g.clearRect(0, 0, innerWidth, innerHeight); }
    };
    requestAnimationFrame(step);
  }
}
