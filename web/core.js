// Same maths as src/islvit/models/pose.py and data/extract_frames.py; tests/web_parity.mjs checks they agree.
export const N_POINTS = 75, T = 16, FEAT = 192;
const BODY = [0, 2, 5, 9, 10, 11, 12, 13, 14, 15, 16];
const HANDS = [33, 54];                       // first index of each 21-point hand slot
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const median = (v) => { const s = [...v].sort((a, b) => a - b), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };

/** MediaPipe results -> 75 [x, y, visibility] points. x is scaled by the aspect ratio so distances are true. */
export function toPoints(pose, hands, aspect) {
  const k = Array.from({ length: N_POINTS }, () => [0, 0, 0]);
  if (pose) pose.forEach((p, i) => { k[i] = [p.x * aspect, p.y, p.visibility ?? 1]; });
  const hs = hands.map((h) => h.map((p) => [p.x * aspect, p.y, 1]));
  if (!hs.length) return k;
  const wrists = [k[15], k[16]];
  const cost = hs.map((h) => (wrists[0][2] > 0.1 && wrists[1][2] > 0.1)
    ? wrists.map((w) => dist(h[0], w)) : [aspect - h[0][0], h[0][0]]);   // no body: the person's left hand is on the image's right
  let slots;
  if (hs.length === 1) slots = [cost[0][0] <= cost[0][1] ? 0 : 1];
  else slots = cost[0][0] + cost[1][1] <= cost[0][1] + cost[1][0] ? [0, 1] : [1, 0];
  slots.forEach((s, i) => hs[i].forEach((p, j) => { k[HANDS[s] + j] = p; }));
  return k;
}

function fillGaps(kps) {
  const out = kps.map((f) => f.map((p) => [...p]));
  for (const h of HANDS) {
    const seen = kps.map((f, i) => (f[h][2] > 0.5 ? i : -1)).filter((i) => i >= 0);
    if (!seen.length || seen.length === kps.length) continue;
    kps.forEach((f, t) => {
      if (f[h][2] > 0.5) return;
      const next = seen.find((i) => i > t), prev = seen.filter((i) => i < t).pop();
      const a = prev ?? next, b = next ?? prev, r = a === b ? 0 : (t - a) / (b - a);
      for (let j = h; j < h + 21; j++) for (const c of [0, 1]) out[t][j][c] = kps[a][j][c] * (1 - r) + kps[b][j][c] * r;
      for (let j = h; j < h + 21; j++) out[t][j][2] = 0.5;
    });
  }
  return out;
}

/** T frames of 75 points -> Float32Array(T * 192). */
export function features(raw) {
  const kps = fillGaps(raw), ok = kps.filter((f) => f[11][2] > 0.3 && f[12][2] > 0.3);
  let cx = 0.5, cy = 0.5, width = 0.3;
  if (ok.length) {
    cx = median(ok.map((f) => (f[11][0] + f[12][0]) / 2));
    cy = median(ok.map((f) => (f[11][1] + f[12][1]) / 2));
    width = median(ok.map((f) => dist(f[11], f[12])));
  }
  width = Math.max(width, 0.05);
  const out = new Float32Array(kps.length * FEAT);
  let o = 0;
  for (const f of kps) {
    for (const i of [...BODY, ...Array.from({ length: 42 }, (_, j) => 33 + j)]) {
      const seen = f[i][2] > 0;
      out[o++] = seen ? (f[i][0] - cx) / width : 0;
      out[o++] = seen ? (f[i][1] - cy) / width : 0;
    }
    for (const h of HANDS) {
      const size = Math.max(...Array.from({ length: 21 }, (_, j) => dist(f[h + j], f[h])));
      const seen = f[h][2] > 0 && size > 1e-4;
      for (let j = 0; j < 21; j++) {
        out[o++] = seen ? (f[h + j][0] - f[h][0]) / size : 0;
        out[o++] = seen ? (f[h + j][1] - f[h][1]) / size : 0;
      }
    }
    for (const h of HANDS) out[o++] = f[h][2];
  }
  return out;
}

/** Pick T frames spread evenly in time from [{t, k}]. */
export function sample(frames, n = T) {
  const t0 = frames[0].t, t1 = frames[frames.length - 1].t;
  return Array.from({ length: n }, (_, i) => {
    const want = t0 + ((t1 - t0) * i) / (n - 1);
    return frames.reduce((a, b) => (Math.abs(b.t - want) < Math.abs(a.t - want) ? b : a)).k;
  });
}

/** Is a hand raised? Resting hands hang about two shoulder widths below the shoulders. */
export function isSigning(k) {
  if (!(k[33][2] > 0 || k[54][2] > 0)) return false;
  if (k[11][2] <= 0.3 || k[12][2] <= 0.3) return true;
  const y = (k[11][1] + k[12][1]) / 2, w = Math.max(dist(k[11], k[12]), 0.05);
  return HANDS.some((h) => k[h][2] > 0 && k[h][1] < y + 1.5 * w);
}

export function softmax(logits, temperature = 1) {
  const m = Math.max(...logits), e = Array.from(logits, (v) => Math.exp((v - m) / temperature)), s = e.reduce((a, b) => a + b);
  return e.map((v) => v / s);
}

const gap = (k, i) => Math.max(dist(k[11], k[12]), 0.05) * i;
export const bodySeen = (k) => k[11][2] > 0.5 && k[12][2] > 0.5;

/** Remove hands the tracker imagined: a real hand is next to the body's own wrist point (99.6% of real signing). */
export function realHands(k) {
  if (!bodySeen(k)) return k;
  const out = [...k];
  HANDS.forEach((h, i) => { if (k[h][2] > 0 && dist(k[h], k[15 + i]) > gap(k, 0.6)) for (let j = h; j < h + 21; j++) out[j] = [0, 0, 0]; });
  return out;
}

/** How far the hands moved between two pictures, in shoulder widths. */
function moved(a, b) {
  const mid = (k, h) => [0, 1].map((c) => { let s = 0; for (let j = h; j < h + 21; j++) s += k[j][c]; return s / 21; });
  return Math.max(0, ...HANDS.map((h) => (a.k[h][2] > 0 && b.k[h][2] > 0 ? dist(mid(a.k, h), mid(b.k, h)) / gap(b.k, 1) : 0)));
}
const speed = (a, b) => moved(a, b) / Math.max((b.t - a.t) / 1000, 0.01);

/**
 * Cuts a stream of {t (ms), k} into signs. A sign starts when a real hand is up for 150 ms and
 * ends when the hands go down, or when they stay still for 0.6 s (so hands need not be lowered between words).
 */
export class Cutter {
  constructor() { this.reset(); }
  reset() { this.recent = []; this.sign = null; this.up = 0; this.held = false; }
  /** -> {state: 'body' | 'idle' | 'sign' | 'held', done?: frames of a finished sign} */
  push(f) {
    const k = realHands(f.k); f = { t: f.t, k };
    const last = this.recent[this.recent.length - 1];
    if (last && f.t - last.t > 700) this.reset();
    this.recent = this.recent.filter((r) => f.t - r.t < 500);
    const moved = this.recent.length ? speed(this.recent.find((r) => f.t - r.t <= 160) ?? f, f) : 0;
    this.recent.push(f);
    if (!bodySeen(k)) { const done = this.finish(f.t); this.up = 0; return { state: 'body', done }; }
    const up = isSigning(k);
    if (this.sign) {
      this.sign.push(f);
      if (up) this.lastUp = f.t;
      if (moved > 0.35) this.lastMove = f.t;
      const still = f.t - this.lastMove > 600, down = f.t - this.lastUp > 350, long = f.t - this.sign[0].t > 6000;
      if (!still && !down && !long) return { state: 'sign' };
      this.held = up;
      return { state: up ? 'held' : 'idle', done: this.finish(down ? this.lastUp + 300 : f.t - (still ? 300 : 0)) };
    }
    if (!up) { this.up = 0; this.held = false; return { state: 'idle' }; }
    if (this.held && moved < 0.6) return { state: 'held' };
    this.up ||= f.t;
    if (!this.held && f.t - this.up < 150) return { state: 'idle' };
    this.sign = this.recent.filter((r) => r.t >= this.up - 300); this.held = false; this.up = 0;
    this.lastUp = this.lastMove = f.t;
    return { state: 'sign' };
  }
  /** Frames of the sign so far, up to time `end`; null when too short or too still to be a sign (99% of real signs pass). */
  finish(end = Infinity) {
    const s = this.sign?.filter((f) => f.t <= end); this.sign = null;
    if (!s || s.length < 6 || s[s.length - 1].t - s[0].t < 500) return null;
    const up = s.filter((f) => isSigning(f.k));
    return up.length && up[up.length - 1].t - up[0].t >= 250 && up.some((a) => up.some((b) => moved(a, b) >= 0.1)) ? s : null;
  }
}

export const HAND_FEAT = 170;
/** One picture -> hand shapes for letters and numbers. Same maths as src/islvit/models/hands.py. */
export function handFeatures(k) {
  const on = HANDS.map((h) => k[h][2] > 0), own = [], both = [];
  const all = HANDS.flatMap((h, i) => (on[i] ? k.slice(h, h + 21) : []));
  const [x0, x1, y0, y1] = all.length ? [Math.min(...all.map((p) => p[0])), Math.max(...all.map((p) => p[0])), Math.min(...all.map((p) => p[1])), Math.max(...all.map((p) => p[1]))] : [0, 0, 0, 0];
  const size = Math.max(x1 - x0, y1 - y0, 1e-4);
  HANDS.forEach((h, i) => {
    const far = Math.max(1e-4, ...Array.from({ length: 21 }, (_, j) => dist(k[h + j], k[h])));
    for (let j = h; j < h + 21; j++) {
      own.push(...(on[i] ? [(k[j][0] - k[h][0]) / far, (k[j][1] - k[h][1]) / far] : [0, 0]));
      both.push(...(on[i] ? [(k[j][0] - (x0 + x1) / 2) / size, (k[j][1] - (y0 + y1) / 2) / size] : [0, 0]));
    }
  });
  return new Float32Array([...own, ...both, ...on.map(Number)]);
}

/** Turns per-picture letter chances into typed letters: one letter once it has been steady for `hold` ms. */
export class Speller {
  constructor(names, hold = 450, sure = 0.7, smooth = 150) { this.names = names; this.smooth = smooth; this.hold = hold; this.sure = sure; this.reset(); }
  reset() { this.avg = null; this.t = 0; this.top = null; this.since = 0; this.typed = null; this.gone = 0; }
  /** p: chances, or null when no hand is seen -> {top, chance, add?, space?} */
  push(t, p) {
    if (!p) {
      this.gone ||= t; this.top = null; this.avg = null;
      const space = this.typed !== null && t - this.gone > 1200;
      if (t - this.gone > 250 && this.typed) this.typed = '';     // the same letter may now be typed again
      if (space) this.typed = null;
      return { top: null, chance: 0, space };
    }
    this.gone = 0;
    const w = this.avg ? 1 - Math.exp(-(t - this.t) / this.smooth) : 1;
    this.avg = this.avg ? this.avg.map((v, i) => v * (1 - w) + p[i] * w) : [...p]; this.t = t;
    const i = this.avg.indexOf(Math.max(...this.avg)), top = this.names[i], chance = this.avg[i];
    if (top === 'none' || chance < this.sure) { this.top = null; if (top === 'none' && this.typed) this.typed = ''; return { top: null, chance }; }
    if (top !== this.top) { this.top = top; this.since = t; }
    if (t - this.since >= this.hold && this.typed !== top) { this.typed = top; return { top, chance, add: top }; }
    return { top, chance };
  }
}
