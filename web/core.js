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
