// Scoring for the dance game: how well the player's pose matches the guide's.
//
// Poses are 33 landmarks [x, y, z] in viewer axes (metres; x to the image's right, y up, z towards the camera).
// Both come from MediaPipe (the guide from the instructor's video, the player live), so both carry the same kind
// of depth guess; depth still counts less than up/down and left/right (Z_WEIGHT).
//
// A pose is reduced to the directions of 11 body parts (upper arms, forearms, thighs, shins, shoulder line, hip
// line, torso). Each part scores 1 within TOL_DEG of the guide and falls to 0 at TOL_DEG + RANGE_DEG; parts that
// move in the current move weigh up to twice as much as parts that hold still, and parts the camera cannot see
// weigh little. Every 2 beats the poses of those 2 beats are compared with the guide's, shifted by one common
// delay (the best of EARLY_S late ... LATE_S early: reaction time and camera delay), and summed up into one
// judgement (perfect, great, good, ok, miss). One delay for the whole window, so a still pose cannot pick a
// matching moment for each frame; standing still while the guide moves is capped at "ok" as well.
// Checked on real poses by tests/score_check.py (same move by another person: 90 %+ perfect; a wrong move: mostly
// good or ok; standing still: ok).

export const LIMBS = [            // [from, to, weight]; the first 10 match tools/build_moves.py LIMBS (limb_motion)
  [11, 13, 1.0], [13, 15, 0.8], [12, 14, 1.0], [14, 16, 0.8],
  [23, 25, 0.9], [25, 27, 0.7], [24, 26, 0.9], [26, 28, 0.7],
  [11, 12, 0.35], [23, 24, 0.25],
  ["torso", "torso", 0.5],
];
export const Z_WEIGHT = 0.6;
export const TOL_DEG = 15;
export const RANGE_DEG = 50;
export const FLOOR = 0.25;         // weight of a part that stays as in plain standing (anyone matches it)
export const MOTION_FULL = 0.1;    // limb_motion that counts as moving fully
export const DEV_FULL = 40;        // degrees away from plain standing that count fully (a held boxing guard)
// plain standing, as directions of the LIMBS (viewer axes): arms and legs down, lines to the dancer's right, torso up
const NEUTRAL = [[0, -1, 0], [0, -1, 0], [0, -1, 0], [0, -1, 0], [0, -1, 0], [0, -1, 0], [0, -1, 0], [0, -1, 0],
  [-1, 0, 0], [-1, 0, 0], [0, 1, 0]];
export const EARLY_S = 0.35;     // the player may lag the guide by this much (reaction + camera delay)...
export const LATE_S = 0.12;      // ...or be ahead by this much
export const JUDGE_BEATS = 2;
export const LEVELS = [          // [name, minimum score, points, colour]
  ["PERFECT", 0.80, 100, "#ffe14f"],
  ["GREAT", 0.68, 70, "#5ef2a0"],
  ["GOOD", 0.52, 40, "#5ec8ff"],
  ["OK", 0.34, 15, "#c9a8ff"],
  ["MISS", -1, 0, "#8a90a0"],
];
export const STAR_AT = [0.5, 0.7, 0.85];   // accuracy for 1, 2, 3 stars

// unit directions of the body parts, Float32Array(LIMBS.length * 3)
export function dirs(P, zw = Z_WEIGHT) {
  const out = new Float32Array(LIMBS.length * 3);
  LIMBS.forEach(([a, b], i) => {
    let x, y, z;
    if (a === "torso") {
      x = (P[11][0] + P[12][0] - P[23][0] - P[24][0]) / 2;
      y = (P[11][1] + P[12][1] - P[23][1] - P[24][1]) / 2;
      z = (P[11][2] + P[12][2] - P[23][2] - P[24][2]) / 2;
    } else {
      x = P[b][0] - P[a][0]; y = P[b][1] - P[a][1]; z = P[b][2] - P[a][2];
    }
    z *= zw;
    const n = Math.hypot(x, y, z) || 1;
    out[3 * i] = x / n; out[3 * i + 1] = y / n; out[3 * i + 2] = z / n;
  });
  return out;
}

// weights for a move: a part counts fully when it moves in the move (move.limb_motion from the move builder) or is
// held away from plain standing (mean angle over the cycle); a part that just hangs as in standing counts little,
// since anyone standing still matches it
export function weights(move) {
  const lm = move.limb_motion || [];
  const mot = LIMBS.map((_, i) => (i < 10 ? lm[i] || 0 : Math.max(lm[8] || 0, lm[9] || 0)));   // torso: with the lines
  const dev = new Float32Array(LIMBS.length);
  for (const f of move.frames) {
    const d = dirs(f);
    for (let i = 0; i < LIMBS.length; i++) {
      const c = d[3 * i] * NEUTRAL[i][0] + d[3 * i + 1] * NEUTRAL[i][1] + d[3 * i + 2] * NEUTRAL[i][2];
      dev[i] += Math.acos(Math.max(-1, Math.min(1, c))) * 180 / Math.PI / move.frames.length;
    }
  }
  return Float32Array.from(LIMBS, ([, , w], i) =>
    w * (FLOOR + (1 - FLOOR) * Math.min(1, Math.max(mot[i] / MOTION_FULL, dev[i] / DEV_FULL))));
}

// visibility of each part from the player's 33 visibilities
export function partVis(vis) {
  return Float32Array.from(LIMBS, ([a, b]) => (a === "torso" ? Math.min(vis[11], vis[12], vis[23], vis[24]) : Math.min(vis[a], vis[b])));
}

const partScore = (cos) => {
  const ang = Math.acos(Math.max(-1, Math.min(1, cos))) * 180 / Math.PI;
  return Math.max(0, Math.min(1, 1 - (ang - TOL_DEG) / RANGE_DEG));
};

// match of two direction sets (0..1); pv: part visibilities of the player (optional)
export function match(dp, dg, w, pv = null) {
  let s = 0, sw = 0;
  for (let i = 0; i < LIMBS.length; i++) {
    const cos = dp[3 * i] * dg[3 * i] + dp[3 * i + 1] * dg[3 * i + 1] + dp[3 * i + 2] * dg[3 * i + 2];
    const wi = w[i] * (pv ? (pv[i] >= 0.5 ? 1 : 0.25) : 1);
    s += wi * partScore(cos);
    sw += wi;
  }
  return sw > 0 ? s / sw : 0;
}

// per-part scores (for feedback on which body part is off)
export function partScores(dp, dg) {
  return Array.from(LIMBS, (_, i) => partScore(dp[3 * i] * dg[3 * i] + dp[3 * i + 1] * dg[3 * i + 1] + dp[3 * i + 2] * dg[3 * i + 2]));
}

// how much a set of direction samples moves: mean angle (degrees) from their average, weighted
export function spread(samples, w) {
  if (samples.length < 2) return 0;
  const n = LIMBS.length, mean = new Float32Array(n * 3);
  for (const d of samples) for (let k = 0; k < n * 3; k++) mean[k] += d[k];
  let s = 0, sw = 0;
  for (let i = 0; i < n; i++) {
    const m = Math.hypot(mean[3 * i], mean[3 * i + 1], mean[3 * i + 2]) || 1;
    let a = 0;
    for (const d of samples) {
      const c = (d[3 * i] * mean[3 * i] + d[3 * i + 1] * mean[3 * i + 1] + d[3 * i + 2] * mean[3 * i + 2]) / m;
      a += Math.acos(Math.max(-1, Math.min(1, c))) * 180 / Math.PI;
    }
    s += w[i] * a / samples.length;
    sw += w[i];
  }
  return s / sw;
}

// one judgement from the samples of a window. samples: [{b: song beat of the pose, dp: dirs, pv: part visibility}];
// guideDirs(beat) gives the guide's dirs; spb: seconds per beat
export function judge(samples, w, guideDirs, spb) {
  if (!samples.length) return { value: 0, level: LEVELS[4], seen: false, lag: 0 };
  let best = -1, bestLag = 0, bestDg = null;
  for (let lag = -EARLY_S; lag <= LATE_S + 1e-6; lag += 0.05) {
    const dg = samples.map((s) => guideDirs(s.b + lag / spb));
    const m = samples.map((s, i) => match(s.dp, dg[i], w, s.pv)).sort((a, b) => a - b);
    const keep = m.slice(Math.floor(m.length * 0.2));            // forgive a few bad frames
    const v = keep.reduce((a, b) => a + b, 0) / keep.length;
    if (v > best) { best = v; bestLag = lag; bestDg = dg; }
  }
  let value = best, still = false;
  const gs = spread(bestDg, w), ps = spread(samples.map((s) => s.dp), w);
  if (gs > 8 && ps < 0.35 * gs) { value = Math.min(value, 0.42); still = true; }   // the guide moves, the player does not
  const level = LEVELS.find((l) => value >= l[1]);
  return { value, level, seen: true, still, lag: +bestLag.toFixed(2), guideSpread: gs, playerSpread: ps };
}

// adaptive steps: a step's accuracy (points / 100 per judgement) decides the tier of the next step
export const PASS = 0.6;          // matched well: the next step is one tier harder (and a step counts as learned)
export const DROP = 0.4;          // below this: the next step is one tier easier
export const MASTER = 0.85;       // a step danced this well counts as mastered
export function nextTier(tier, acc) { return acc >= PASS ? Math.min(4, tier + 1) : acc < DROP ? Math.max(1, tier - 1) : tier; }

export function multiplier(combo) { return combo >= 16 ? 4 : combo >= 8 ? 3 : combo >= 4 ? 2 : 1; }
export function stars(acc) { return STAR_AT.filter((a) => acc >= a).length; }
export function grade(acc) { return acc >= 0.92 ? "S" : acc >= 0.85 ? "A" : acc >= 0.7 ? "B" : acc >= 0.5 ? "C" : "D"; }
