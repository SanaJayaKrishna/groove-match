// Scenes for the avatar: 3D surroundings built in code (no downloaded assets), shared by the avatar page and the
// dance game. Every scene has a floor at floorY around the origin (where the avatar stands, facing +z) and reacts
// to the music: update(t, beat, energy) with beat = phase within the current beat (0 on the beat ... 1) and
// energy 0..1 (the game raises it with the combo).
//
//   const stage = new Stage(scene, renderer, { floorY });
//   stage.set("beach");            // or any id from SCENES
//   ... every frame: stage.update(t, beat, energy)
import * as THREE from "three";

export const SCENES = [
  { id: "studio", label: "Sunny studio" },
  { id: "neon", label: "Neon grid" },
  { id: "beach", label: "Sunset beach" },
  { id: "space", label: "Space station" },
  { id: "city", label: "Rooftop city" },
  { id: "forest", label: "Green park" },
  { id: "disco", label: "Disco club" },
  { id: "snow", label: "Snow peak" },
];

// ---------------------------------------------------------------- helpers
function canvasTex(w, h, draw, { repeat = null, srgb = true } = {}) {
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  draw(c.getContext("2d"), w, h);
  const t = new THREE.CanvasTexture(c);
  if (srgb) t.colorSpace = THREE.SRGBColorSpace;
  if (repeat) { t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(repeat[0], repeat[1]); }
  t.anisotropy = 4;
  return t;
}
function gradient(stops, h = 512) {                 // vertical sky: stops [[0, "#top"], ..., [1, "#bottom"]]
  return canvasTex(4, h, (g, w, hh) => {
    const gr = g.createLinearGradient(0, 0, 0, hh);
    for (const [o, c] of stops) gr.addColorStop(o, c);
    g.fillStyle = gr; g.fillRect(0, 0, w, hh);
  });
}
function rng(seed) {                                 // small deterministic random numbers (same scene every time)
  let s = seed >>> 0;
  return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
}
const mat = (o) => new THREE.MeshStandardMaterial(Object.assign({ roughness: 0.85, metalness: 0 }, o));
const basic = (o) => new THREE.MeshBasicMaterial(o);
function disc(radius, material, y) {
  const m = new THREE.Mesh(new THREE.CircleGeometry(radius, 64), material);
  m.rotation.x = -Math.PI / 2;
  m.position.y = y;
  return m;
}
function glowSprite(color, size, opacity = 1) {
  const tex = canvasTex(128, 128, (g) => {
    const gr = g.createRadialGradient(64, 64, 0, 64, 64, 64);
    gr.addColorStop(0, "rgba(255,255,255,1)"); gr.addColorStop(0.25, "rgba(255,255,255,0.6)");
    gr.addColorStop(1, "rgba(255,255,255,0)");
    g.fillStyle = gr; g.fillRect(0, 0, 128, 128);
  });
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, color, transparent: true, opacity,
    blending: THREE.AdditiveBlending, depthWrite: false }));
  s.scale.set(size, size, 1);
  return s;
}
// soft dark spot under the avatar's feet (cheap grounding instead of real shadows)
export function blobShadow(radius = 0.55, opacity = 0.45) {
  const tex = canvasTex(128, 128, (g) => {
    const gr = g.createRadialGradient(64, 64, 0, 64, 64, 64);
    gr.addColorStop(0, `rgba(0,0,0,${opacity})`); gr.addColorStop(1, "rgba(0,0,0,0)");
    g.fillStyle = gr; g.fillRect(0, 0, 128, 128);
  }, { srgb: false });
  const m = new THREE.Mesh(new THREE.PlaneGeometry(radius * 2, radius * 2),
    new THREE.MeshBasicMaterial({ map: tex, transparent: true, depthWrite: false }));
  m.rotation.x = -Math.PI / 2;
  m.renderOrder = 1;
  return m;
}

// ---------------------------------------------------------------- the scenes
// each builder gets (group, floorY) and returns { sky, fog: [color, near, far], light: {...}, update(t, beat, e) }
const BUILD = {
  studio(G, y0) {
    const floor = mat({ map: canvasTex(512, 512, (g) => {
      const r = rng(7);
      for (let i = 0; i < 8; i++) for (let j = -1; j < 4; j++) {   // j = -1: the staggered columns start above the top
        const l = 52 + r() * 10;
        g.fillStyle = `hsl(30, 45%, ${l}%)`;
        g.fillRect(i * 64, j * 128 + ((i % 2) * 64), 64, 128);
        g.fillStyle = "rgba(60,30,10,0.35)"; g.fillRect(i * 64, j * 128 + ((i % 2) * 64), 2, 128);
        g.fillRect(i * 64, j * 128 + ((i % 2) * 64), 64, 2);
        for (let k = 0; k < 6; k++) { g.fillStyle = `rgba(90,50,20,${0.05 + r() * 0.08})`; g.fillRect(i * 64 + r() * 60, j * 128 + r() * 128, 1 + r() * 2, 20 + r() * 50); }
      }
    }, { repeat: [10, 10] }), roughness: 0.55 });
    G.add(disc(30, floor, y0));
    // back wall with big bright windows, side walls
    const wallMat = mat({ color: 0xf3ece2 });
    const wall = new THREE.Mesh(new THREE.PlaneGeometry(30, 9), wallMat);
    wall.position.set(0, y0 + 4.5, -6);
    G.add(wall);
    for (const x of [-7.5, -2.5, 2.5, 7.5]) {
      const win = new THREE.Mesh(new THREE.PlaneGeometry(4, 5.2), basic({ color: 0xfff6dc }));
      win.position.set(x, y0 + 3.4, -5.98);
      G.add(win);
      for (const dx of [-1, 0, 1]) {
        const bar = new THREE.Mesh(new THREE.PlaneGeometry(0.08, 5.2), basic({ color: 0xc9b9a3 }));
        bar.position.set(x + dx * 1.33, y0 + 3.4, -5.97);
        G.add(bar);
      }
    }
    for (const s of [-1, 1]) {
      const side = new THREE.Mesh(new THREE.PlaneGeometry(20, 9), wallMat);
      side.position.set(s * 9, y0 + 4.5, 2);
      side.rotation.y = -s * Math.PI / 2;
      G.add(side);
    }
    // plants and exercise balls
    const r = rng(3);
    for (const [x, z] of [[-5.5, -4.8], [5.6, -4.6], [-7.5, 1], [7.4, 0.5]]) {
      const pot = new THREE.Mesh(new THREE.CylinderGeometry(0.32, 0.24, 0.55, 20), mat({ color: 0xffffff }));
      pot.position.set(x, y0 + 0.27, z);
      G.add(pot);
      for (let k = 0; k < 7; k++) {
        const leaf = new THREE.Mesh(new THREE.SphereGeometry(0.28 + r() * 0.15, 10, 8), mat({ color: 0x3f9b4b }));
        leaf.position.set(x + (r() - 0.5) * 0.5, y0 + 0.75 + r() * 0.9, z + (r() - 0.5) * 0.5);
        leaf.scale.y = 1.4;
        G.add(leaf);
      }
    }
    const balls = [];
    for (const [x, z, c] of [[-4, -4.2, 0xff6f91], [4.3, -3.9, 0x6fc3ff], [-6.6, -2.5, 0xffd166]]) {
      const b = new THREE.Mesh(new THREE.SphereGeometry(0.33, 32, 20), mat({ color: c, roughness: 0.4 }));
      b.position.set(x, y0 + 0.33, z);
      G.add(b);
      balls.push(b);
    }
    return {
      sky: new THREE.Color(0xf3ece2), fog: [0xf3ece2, 12, 40],
      light: { sky: 0xfff4e6, ground: 0x9a7b5a, hemi: 2.2, key: 0xfff1d6, keyI: 2.2, keyPos: [1, 3, 3] },
      update(t, beat, e) { balls.forEach((b, i) => { b.position.y = y0 + 0.33 + 0.04 * e * Math.abs(Math.sin(Math.PI * (beat + i / 3))); }); },
    };
  },

  neon(G, y0) {
    const sky = gradient([[0, "#05010f"], [0.45, "#1d0838"], [0.72, "#6a1268"], [0.86, "#ff3f8e"], [1, "#ff9a3c"]]);
    // striped sun
    const sun = new THREE.Mesh(new THREE.CircleGeometry(9, 64), basic({ map: canvasTex(256, 256, (g) => {
      const gr = g.createLinearGradient(0, 0, 0, 256);
      gr.addColorStop(0, "#ffe76a"); gr.addColorStop(0.6, "#ff5a8a"); gr.addColorStop(1, "#c22bff");
      g.fillStyle = gr; g.fillRect(0, 0, 256, 256);
      g.globalCompositeOperation = "destination-out";
      for (let i = 0; i < 8; i++) { const yy = 140 + i * 15; g.fillRect(0, yy, 256, 2 + i * 1.3); }
    }), transparent: true, fog: false }));
    sun.position.set(0, y0 + 5, -60);
    G.add(sun);
    const sunGlow = glowSprite(0xff4fa0, 40, 0.5);
    sunGlow.position.set(0, y0 + 5, -61);
    G.add(sunGlow);
    // wireframe mountains
    const r = rng(11);
    for (let k = 0; k < 2; k++) {
      const geo = new THREE.PlaneGeometry(140, 14, 70, 7);
      const pos = geo.attributes.position;
      for (let i = 0; i < pos.count; i++) {
        const x = pos.getX(i), yy = pos.getY(i);
        const edge = Math.min(1, Math.abs(x) / 25);
        pos.setZ(i, (yy + 7) / 14 * (2 + r() * 7) * edge);
      }
      geo.computeVertexNormals();
      const m = new THREE.Mesh(geo, basic({ color: k ? 0xff3fd0 : 0x3fe8ff, wireframe: true, transparent: true, opacity: 0.5 }));
      m.rotation.x = -Math.PI / 2;
      m.position.set(0, y0 - 0.01, -48 - k * 6);
      G.add(m);
    }
    // glowing grid floor that rolls towards the viewer
    const gridTex = canvasTex(256, 256, (g) => {
      g.fillStyle = "#0b0218"; g.fillRect(0, 0, 256, 256);
      g.strokeStyle = "#ff3fd0"; g.lineWidth = 6; g.shadowColor = "#ff3fd0"; g.shadowBlur = 12;
      g.strokeRect(0, 0, 256, 256);
    }, { repeat: [60, 60] });
    const floor = disc(60, basic({ map: gridTex }), y0);
    G.add(floor);
    const pad = disc(1.4, basic({ color: 0x3fe8ff, transparent: true, opacity: 0.25, blending: THREE.AdditiveBlending, depthWrite: false, fog: false }), y0 + 0.005);
    G.add(pad);
    return {
      sky, fog: [0x2a0a3c, 18, 70],
      light: { sky: 0xb48cff, ground: 0x3a0a50, hemi: 1.6, key: 0xff9ad5, keyI: 1.6, keyPos: [-2, 3, 3], rim: 0x3fe8ff },
      update(t, beat, e) {
        gridTex.offset.y = (t * (0.6 + 0.8 * e)) % 1;
        const p = Math.pow(1 - beat, 3);
        pad.material.opacity = 0.15 + 0.5 * p * (0.4 + e);
        pad.scale.setScalar(1 + 0.25 * p);
        sunGlow.material.opacity = 0.35 + 0.25 * p;
      },
    };
  },

  beach(G, y0) {
    const sky = gradient([[0, "#2b1d5c"], [0.35, "#8e3b8a"], [0.62, "#f2617a"], [0.8, "#ffb26b"], [1, "#ffe0a3"]]);
    const sun = new THREE.Mesh(new THREE.CircleGeometry(4, 48), basic({ color: 0xfff1b8, fog: false }));
    sun.position.set(-8, y0 + 3.2, -70);
    G.add(sun);
    const sg = glowSprite(0xffb36b, 30, 0.6);
    sg.position.set(-8, y0 + 3.2, -71);
    G.add(sg);
    // sea with rolling waves
    const seaGeo = new THREE.PlaneGeometry(200, 80, 100, 40);
    const sea = new THREE.Mesh(seaGeo, mat({ color: 0x2f5f9e, roughness: 0.25, metalness: 0.2, flatShading: true }));
    sea.rotation.x = -Math.PI / 2;
    sea.position.set(0, y0 - 0.15, -50);
    G.add(sea);
    const base = Float32Array.from(seaGeo.attributes.position.array);
    // sand
    const sand = disc(40, mat({ map: canvasTex(256, 256, (g) => {
      g.fillStyle = "#e9c795"; g.fillRect(0, 0, 256, 256);
      const r = rng(5);
      for (let i = 0; i < 4000; i++) { g.fillStyle = `rgba(${150 + r() * 80},${110 + r() * 60},${70 + r() * 40},0.25)`; g.fillRect(r() * 256, r() * 256, 1.5, 1.5); }
    }, { repeat: [16, 16] }) }), y0);
    sand.scale.set(1, 0.42, 1);
    sand.position.z = -2;
    G.add(sand);
    const shore = new THREE.Mesh(new THREE.PlaneGeometry(200, 60), mat({ color: 0xd9b07a }));
    shore.rotation.x = -Math.PI / 2;
    shore.position.set(0, y0 - 0.02, 10);
    G.add(shore);
    // palm trees
    const r = rng(9);
    const palms = [];
    for (const [x, z, h] of [[-5.5, -5, 6], [-8, -1.5, 5], [6.5, -6.5, 6.5], [9, -2, 5.2], [-12, -9, 7], [13, -10, 7]]) {
      const palm = new THREE.Group();
      let px = 0, py = 0;
      const lean = (x > 0 ? -1 : 1) * 0.06;
      for (let i = 0; i < 9; i++) {
        const seg = new THREE.Mesh(new THREE.CylinderGeometry(0.16 - i * 0.008, 0.2 - i * 0.008, h / 9, 10), mat({ color: i % 2 ? 0x7a5230 : 0x8d6239 }));
        px += lean * i * 0.25; py += h / 9;
        seg.position.set(px, py - h / 18, 0);
        palm.add(seg);
      }
      const crown = new THREE.Group();
      crown.position.set(px, py, 0);
      for (let k = 0; k < 8; k++) {
        const leaf = new THREE.Mesh(new THREE.ConeGeometry(0.5, 3.2, 4, 1, true), mat({ color: 0x2e7d32, side: THREE.DoubleSide, flatShading: true }));
        leaf.geometry.translate(0, 1.6, 0);
        leaf.scale.set(1, 1, 0.25);
        leaf.rotation.set(0, (k / 8) * Math.PI * 2, 1.15 + r() * 0.25, "YXZ");
        crown.add(leaf);
      }
      palm.add(crown);
      palm.position.set(x, y0, z);
      G.add(palm);
      palms.push(crown);
    }
    return {
      sky, fog: [0xf58c7f, 25, 110],
      light: { sky: 0xffc9a8, ground: 0x7b4a6b, hemi: 2.0, key: 0xffb070, keyI: 2.4, keyPos: [-3, 2, 2] },
      update(t, beat, e) {
        const p = seaGeo.attributes.position;
        for (let i = 0; i < p.count; i++) {
          const x = base[3 * i], yy = base[3 * i + 1];
          p.setZ(i, 0.18 * Math.sin(x * 0.25 + t * 1.3) + 0.12 * Math.sin(yy * 0.4 + t * 0.9));
        }
        p.needsUpdate = true;
        seaGeo.computeVertexNormals();
        palms.forEach((c, i) => { c.rotation.z = 0.05 * Math.sin(t * 0.8 + i) + 0.03 * e * (1 - beat); });
      },
    };
  },

  space(G, y0) {
    const sky = gradient([[0, "#020311"], [0.5, "#0b0f2e"], [0.8, "#2a1650"], [1, "#071a3a"]]);
    const r = rng(21);
    const n = 1800, pos = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      const th = r() * Math.PI * 2, ph = Math.acos(2 * r() - 1), rad = 80 + r() * 40;
      pos.set([rad * Math.sin(ph) * Math.cos(th), Math.abs(rad * Math.cos(ph)) * 0.8 + y0 - 5, rad * Math.sin(ph) * Math.sin(th)], 3 * i);
    }
    const sg = new THREE.BufferGeometry();
    sg.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    const stars = new THREE.Points(sg, new THREE.PointsMaterial({ color: 0xffffff, size: 0.35, sizeAttenuation: true, fog: false }));
    G.add(stars);
    // ringed planet
    const planet = new THREE.Mesh(new THREE.SphereGeometry(9, 48, 32), mat({ map: canvasTex(512, 256, (g) => {
      for (let yy = 0; yy < 256; yy += 4) { g.fillStyle = `hsl(${20 + 25 * Math.sin(yy * 0.08)}, 60%, ${45 + 15 * Math.sin(yy * 0.21)}%)`; g.fillRect(0, yy, 512, 4); }
    }), roughness: 1, fog: false }));
    planet.position.set(22, y0 + 14, -70);
    G.add(planet);
    const ring = new THREE.Mesh(new THREE.RingGeometry(12, 17, 96), basic({ color: 0xd9c49a, side: THREE.DoubleSide, transparent: true, opacity: 0.55, fog: false }));
    ring.position.copy(planet.position);
    ring.rotation.set(1.2, 0.3, 0);
    G.add(ring);
    const moon = new THREE.Mesh(new THREE.SphereGeometry(2, 32, 16), mat({ color: 0xbfc6d6, roughness: 1, fog: false }));
    moon.position.set(-25, y0 + 9, -55);
    G.add(moon);
    // floating platform with glowing rings
    const deck = new THREE.Mesh(new THREE.CylinderGeometry(6, 6.4, 0.5, 6), mat({ color: 0x2a3150, metalness: 0.6, roughness: 0.35, flatShading: true }));
    deck.position.y = y0 - 0.25;
    G.add(deck);
    const rings = [];
    for (const [rad, c] of [[1.3, 0x5ef2ff], [3.2, 0x9b6bff], [5.6, 0x5ef2ff]]) {
      const m = new THREE.Mesh(new THREE.RingGeometry(rad - 0.05, rad, 6), basic({ color: c, transparent: true, opacity: 0.8, side: THREE.DoubleSide }));
      m.rotation.x = -Math.PI / 2;
      m.position.y = y0 + 0.01;
      G.add(m);
      rings.push(m);
    }
    const under = glowSprite(0x6b5bff, 18, 0.35);
    under.position.set(0, y0 - 2, 0);
    G.add(under);
    return {
      sky, fog: [0x0b0f2e, 30, 140],
      light: { sky: 0xa8b8ff, ground: 0x2a1650, hemi: 1.7, key: 0xdfe6ff, keyI: 2.2, keyPos: [3, 4, 2], rim: 0x9b6bff },
      update(t, beat, e) {
        stars.rotation.y = t * 0.01;
        planet.rotation.y = t * 0.03;
        const p = Math.pow(1 - beat, 2);
        rings.forEach((m, i) => { m.material.opacity = 0.35 + 0.6 * p * (i === 0 ? 1 : 0.5 + 0.5 * e); m.rotation.z = t * (i % 2 ? -0.2 : 0.15); });
      },
    };
  },

  city(G, y0) {
    const sky = gradient([[0, "#060816"], [0.55, "#1a1f4a"], [0.85, "#5a3a7a"], [1, "#ff8a5c"]]);
    const r = rng(33);
    const winTex = (lit) => canvasTex(64, 128, (g) => {
      g.fillStyle = "#151a2e"; g.fillRect(0, 0, 64, 128);
      for (let yy = 4; yy < 124; yy += 10) for (let xx = 4; xx < 60; xx += 10) {
        if (r() < lit) { g.fillStyle = ["#ffd98a", "#fff1c7", "#8ad8ff"][Math.floor(r() * 3)]; g.fillRect(xx, yy, 6, 6); }
      }
    });
    const texes = [winTex(0.35), winTex(0.55), winTex(0.2)];
    for (let i = 0; i < 70; i++) {                      // skyline all around, far away
      const a = (i / 70) * Math.PI * 2 + r() * 0.05, d = 34 + r() * 26;
      const w = 3 + r() * 5, h = 6 + r() * 28;
      const tex = texes[i % 3].clone();
      tex.needsUpdate = true;
      tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
      tex.repeat.set(Math.round(w / 2), Math.round(h / 4));
      const b = new THREE.Mesh(new THREE.BoxGeometry(w, h, w), basic({ map: tex, color: 0xb0b8d0 }));
      b.position.set(Math.sin(a) * d, y0 - 12 + h / 2, -Math.cos(a) * d);
      b.lookAt(0, b.position.y, 0);
      G.add(b);
    }
    // rooftop: tiles, low wall, string lights
    G.add(disc(9, mat({ map: canvasTex(128, 128, (g) => {
      g.fillStyle = "#3a3f52"; g.fillRect(0, 0, 128, 128);
      g.strokeStyle = "#2a2e3d"; g.lineWidth = 3; g.strokeRect(0, 0, 128, 128);
    }, { repeat: [8, 8] }) }), y0));
    const parapet = new THREE.Mesh(new THREE.TorusGeometry(9, 0.25, 6, 64), mat({ color: 0x55596b }));
    parapet.rotation.x = Math.PI / 2;
    parapet.position.y = y0 + 0.5;
    G.add(parapet);
    const bulbs = [];
    for (let i = 0; i < 40; i++) {
      const a = (i / 40) * Math.PI * 2;
      const b = new THREE.Mesh(new THREE.SphereGeometry(0.07, 8, 6), basic({ color: 0xffd27a }));
      b.position.set(Math.sin(a) * 6.5, y0 + 2.6 + 0.25 * Math.sin(i * 1.7), -Math.cos(a) * 6.5);
      G.add(b);
      bulbs.push(b);
    }
    const moon = glowSprite(0xdfe8ff, 9, 0.9);
    moon.position.set(14, y0 + 16, -60);
    G.add(moon);
    return {
      sky, fog: [0x1a1f4a, 25, 75],
      light: { sky: 0x8fa0ff, ground: 0x2a1f3a, hemi: 1.7, key: 0xffd9a8, keyI: 1.8, keyPos: [2, 3, 3], rim: 0x6a7dff },
      update(t, beat, e) {
        const on = Math.floor(t * 2) % 2;
        bulbs.forEach((b, i) => b.material.color.setHex(((i + on) % 2 === 0 || beat < 0.25 * e) ? 0xffd27a : 0x8a6a3a));
      },
    };
  },

  forest(G, y0) {
    const sky = gradient([[0, "#3d8be0"], [0.6, "#8cc7ff"], [1, "#e6f4ff"]]);
    G.add(disc(60, mat({ map: canvasTex(256, 256, (g) => {
      g.fillStyle = "#5aa344"; g.fillRect(0, 0, 256, 256);
      const r = rng(13);
      for (let i = 0; i < 3500; i++) { g.fillStyle = `hsla(${90 + r() * 40}, 55%, ${30 + r() * 25}%, 0.5)`; g.fillRect(r() * 256, r() * 256, 1.5, 4); }
    }, { repeat: [24, 24] }) }), y0));
    const r = rng(17);
    for (let i = 0; i < 46; i++) {
      const a = r() * Math.PI * 2, d = 8 + r() * 30;
      if (Math.cos(a) > 0.6 && d < 14) continue;          // keep the view of the avatar free
      const tree = new THREE.Group();
      const h = 1.5 + r() * 2;
      const trunk = new THREE.Mesh(new THREE.CylinderGeometry(0.12, 0.2, h, 8), mat({ color: 0x6b4a2f }));
      trunk.position.y = h / 2;
      tree.add(trunk);
      const leaves = new THREE.Mesh(new THREE.IcosahedronGeometry(1 + r() * 0.9, 0), mat({ color: new THREE.Color().setHSL(0.27 + r() * 0.08, 0.55, 0.32 + r() * 0.12), flatShading: true }));
      leaves.position.y = h + 0.6;
      tree.add(leaves);
      tree.position.set(Math.sin(a) * d, y0, -Math.cos(a) * d);
      tree.scale.setScalar(0.9 + r() * 0.8);
      G.add(tree);
    }
    const clouds = [];
    for (let i = 0; i < 9; i++) {
      const c = new THREE.Group();
      for (let k = 0; k < 5; k++) {
        const s = new THREE.Mesh(new THREE.SphereGeometry(1.4 + r(), 12, 8), mat({ color: 0xffffff, roughness: 1, fog: false }));
        s.position.set(k * 1.5 - 3, r() * 0.8, r() * 1.2);
        c.add(s);
      }
      c.position.set(-60 + r() * 120, y0 + 14 + r() * 8, -45 - r() * 25);
      G.add(c);
      clouds.push(c);
    }
    const flowers = [];
    for (let i = 0; i < 120; i++) {
      const f = new THREE.Mesh(new THREE.SphereGeometry(0.06, 6, 4), basic({ color: [0xff6f91, 0xffd166, 0xffffff, 0xb388ff][i % 4] }));
      const a = r() * Math.PI * 2, d = 2.5 + r() * 12;
      f.position.set(Math.sin(a) * d, y0 + 0.08, -Math.cos(a) * d);
      G.add(f);
      flowers.push(f);
    }
    return {
      sky, fog: [0xcfe8ff, 25, 80],
      light: { sky: 0xeaf6ff, ground: 0x4c7a3a, hemi: 2.3, key: 0xfff4d6, keyI: 2.4, keyPos: [2, 4, 2] },
      update(t, beat, e) {
        clouds.forEach((c, i) => { c.position.x = ((c.position.x + 60 + 0.01 * (1 + i % 3)) % 120) - 60; });
        const p = 1 + 0.6 * e * Math.pow(1 - beat, 3);
        flowers.forEach((f) => f.scale.setScalar(p));
      },
    };
  },

  disco(G, y0) {
    const sky = new THREE.Color(0x07040d);
    // light-up floor tiles
    const tiles = [];
    const N = 9, S = 1.1;
    for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
      const m = new THREE.Mesh(new THREE.PlaneGeometry(S * 0.96, S * 0.96), basic({ color: 0x222222 }));
      m.rotation.x = -Math.PI / 2;
      m.position.set((i - (N - 1) / 2) * S, y0 + 0.003, (j - (N - 1) / 2) * S);
      G.add(m);
      tiles.push(m);
    }
    G.add(disc(30, mat({ color: 0x110d18, roughness: 0.3, metalness: 0.4 }), y0));
    // mirror ball
    const ball = new THREE.Mesh(new THREE.IcosahedronGeometry(0.7, 2), mat({ color: 0xdddddd, metalness: 1, roughness: 0.15, flatShading: true, emissive: 0x333333 }));
    ball.position.set(0, y0 + 4.2, -1);
    G.add(ball);
    const ballGlow = glowSprite(0xffffff, 3, 0.5);
    ballGlow.position.copy(ball.position);
    G.add(ballGlow);
    // sweeping light beams
    const beams = [];
    const cols = [0xff3fd0, 0x3fe8ff, 0xffe14f, 0x7cff6b];
    for (let k = 0; k < 4; k++) {
      const geo = new THREE.ConeGeometry(0.9, 7, 24, 1, true);
      geo.translate(0, -3.5, 0);
      const beam = new THREE.Mesh(geo, basic({ color: cols[k], transparent: true, opacity: 0.16, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide }));
      beam.position.set(-4.5 + k * 3, y0 + 6, -3);
      G.add(beam);
      beams.push(beam);
    }
    // sparkles
    const r = rng(41);
    const n = 300, pos = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) pos.set([(r() - 0.5) * 20, y0 + r() * 7, -10 + r() * 14], 3 * i);
    const sg = new THREE.BufferGeometry();
    sg.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    const sparkles = new THREE.Points(sg, new THREE.PointsMaterial({ color: 0xffffff, size: 0.06, transparent: true, opacity: 0.8 }));
    G.add(sparkles);
    let lastBeat = 0, step = 0;
    return {
      sky, fog: [0x07040d, 10, 30],
      light: { sky: 0xd08cff, ground: 0x200a30, hemi: 1.4, key: 0xffffff, keyI: 1.6, keyPos: [0, 4, 3], rim: 0xff3fd0 },
      update(t, beat, e) {
        if (beat < lastBeat) step++;                    // a new beat
        lastBeat = beat;
        const c = new THREE.Color();
        tiles.forEach((m, i) => {
          const x = i % N, z = Math.floor(i / N);
          const on = ((x + z + step) % 3 === 0) || (e > 0.5 && (x * z + step) % 4 === 0);
          c.setHSL(((x + z) * 0.07 + step * 0.13) % 1, 0.9, on ? 0.35 + 0.25 * (1 - beat) : 0.06);
          m.material.color.copy(c);
        });
        ball.rotation.y = t * 0.6;
        beams.forEach((b, k) => { b.rotation.z = 0.5 * Math.sin(t * (0.7 + 0.2 * k) + k); b.rotation.x = 0.3 * Math.cos(t * 0.5 + k); b.material.opacity = 0.1 + 0.15 * (1 - beat) * (0.5 + e); });
        sparkles.material.opacity = 0.4 + 0.5 * Math.abs(Math.sin(t * 3));
        sparkles.rotation.y = t * 0.05;
      },
    };
  },

  snow(G, y0) {
    const skyCanvas = document.createElement("canvas");
    skyCanvas.width = 256; skyCanvas.height = 256;
    const skyTex = new THREE.CanvasTexture(skyCanvas);
    skyTex.colorSpace = THREE.SRGBColorSpace;
    const drawSky = (t) => {
      const g = skyCanvas.getContext("2d");
      const gr = g.createLinearGradient(0, 0, 0, 256);
      gr.addColorStop(0, "#050a1f"); gr.addColorStop(0.6, "#173057"); gr.addColorStop(1, "#4a6f9e");
      g.fillStyle = gr; g.fillRect(0, 0, 256, 256);
      for (let k = 0; k < 3; k++) {                    // aurora ribbons
        g.beginPath();
        for (let x = 0; x <= 256; x += 8) {
          const yy = 60 + k * 18 + 18 * Math.sin(x * 0.03 + t * 0.4 + k) + 8 * Math.sin(x * 0.07 - t * 0.3);
          if (x === 0) g.moveTo(x, yy); else g.lineTo(x, yy);
        }
        g.strokeStyle = k === 1 ? "rgba(140,90,255,0.35)" : "rgba(80,255,170,0.35)";
        g.lineWidth = 14; g.filter = "blur(6px)"; g.stroke(); g.filter = "none";
      }
      skyTex.needsUpdate = true;
    };
    drawSky(0);
    G.add(disc(60, mat({ color: 0xf2f6ff, roughness: 0.9 }), y0));
    const r = rng(51);
    for (let i = 0; i < 40; i++) {
      const a = r() * Math.PI * 2, d = 9 + r() * 28;
      if (Math.cos(a) > 0.6 && d < 14) continue;
      const tree = new THREE.Group();
      for (let k = 0; k < 3; k++) {
        const cone = new THREE.Mesh(new THREE.ConeGeometry(1.1 - k * 0.28, 1.4, 9), mat({ color: 0x1f5a3a, flatShading: true }));
        cone.position.y = 0.9 + k * 0.75;
        tree.add(cone);
        const cap = new THREE.Mesh(new THREE.ConeGeometry(0.6 - k * 0.15, 0.5, 9), mat({ color: 0xffffff }));
        cap.position.y = 1.4 + k * 0.75;
        tree.add(cap);
      }
      tree.position.set(Math.sin(a) * d, y0, -Math.cos(a) * d);
      tree.scale.setScalar(0.8 + r() * 0.9);
      G.add(tree);
    }
    for (const [x, z, h] of [[-30, -70, 26], [5, -80, 34], [40, -70, 24], [-60, -60, 20]]) {
      const m = new THREE.Mesh(new THREE.ConeGeometry(h * 0.9, h, 7), mat({ color: 0x8aa0c0, flatShading: true }));
      m.position.set(x, y0 + h / 2 - 1, z);
      G.add(m);
      const cap = new THREE.Mesh(new THREE.ConeGeometry(h * 0.35, h * 0.38, 7), mat({ color: 0xffffff, flatShading: true }));
      cap.position.set(x, y0 + h - 1 - h * 0.19, z);
      G.add(cap);
    }
    const n = 1500, pos = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) pos.set([(r() - 0.5) * 30, y0 + r() * 12, -18 + r() * 24], 3 * i);
    const sg = new THREE.BufferGeometry();
    sg.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    const flakes = new THREE.Points(sg, new THREE.PointsMaterial({ color: 0xffffff, size: 0.05, transparent: true, opacity: 0.9 }));
    G.add(flakes);
    let skyT = 0;
    return {
      sky: skyTex, fog: [0x30507e, 20, 90],
      light: { sky: 0xcfe0ff, ground: 0x6a7fa0, hemi: 2.1, key: 0xe8f0ff, keyI: 1.9, keyPos: [-2, 4, 3], rim: 0x80ffc0 },
      update(t, beat, e) {
        const p = flakes.geometry.attributes.position;
        for (let i = 0; i < p.count; i++) {
          let yy = p.getY(i) - 0.012 - 0.01 * e;
          if (yy < y0) yy += 12;
          p.setY(i, yy);
          p.setX(i, p.getX(i) + 0.003 * Math.sin(t + i));
        }
        p.needsUpdate = true;
        if (t - skyT > 0.1) { drawSky(t); skyT = t; }
      },
    };
  },
};

// ---------------------------------------------------------------- the stage: lights + the current scene
export class Stage {
  constructor(scene, renderer, { floorY = 0 } = {}) {
    this.scene = scene;
    this.renderer = renderer;
    this.floorY = floorY;
    this.hemi = new THREE.HemisphereLight(0xffffff, 0x556070, 2.4);
    this.key = new THREE.DirectionalLight(0xffffff, 2.0);
    this.rim = new THREE.DirectionalLight(0xffffff, 0);
    this.rim.position.set(0, 2.5, -3);
    scene.add(this.hemi, this.key, this.rim);
    this.current = null;
    this.id = null;
  }

  set(id) {
    if (id === this.id) return;
    if (this.current) {
      this.scene.remove(this.current.group);
      this.current.group.traverse((o) => {
        if (o.geometry) o.geometry.dispose();
        for (const m of [].concat(o.material || [])) { if (m.map) m.map.dispose(); m.dispose(); }
      });
    }
    this.id = id;
    if (!BUILD[id]) {                                   // "none": the old plain look
      this.current = null;
      this.scene.background = new THREE.Color(0x161a22);
      this.scene.fog = null;
      this.hemi.color.setHex(0xffffff); this.hemi.groundColor.setHex(0x556070); this.hemi.intensity = 2.4;
      this.key.color.setHex(0xffffff); this.key.intensity = 2.0; this.key.position.set(0.6, 1.5, 2.0);
      this.rim.intensity = 0;
      return;
    }
    const group = new THREE.Group();
    group.name = `scene:${id}`;
    const s = BUILD[id](group, this.floorY);
    s.group = group;
    this.scene.add(group);
    this.scene.background = s.sky;
    this.scene.fog = s.fog ? new THREE.Fog(s.fog[0], s.fog[1], s.fog[2]) : null;
    const L = s.light;
    this.hemi.color.setHex(L.sky); this.hemi.groundColor.setHex(L.ground); this.hemi.intensity = L.hemi;
    this.key.color.setHex(L.key); this.key.intensity = L.keyI; this.key.position.set(...L.keyPos);
    this.rim.color.setHex(L.rim || 0xffffff); this.rim.intensity = L.rim ? 1.6 : 0;
    this.baseRim = this.rim.intensity;
    this.current = s;
  }

  update(t, beat = 0, energy = 0) {
    if (!this.current) return;
    this.current.update(t, beat, energy);
    this.rim.intensity = this.baseRim * (1 + 0.8 * energy * Math.pow(1 - beat, 2));
  }
}
