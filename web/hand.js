// The 21 hand points that MediaPipe finds and the model reads, drawn as the site's emblem.
// This is a drawing of an open hand, not a recording of any sign.

const P = [[100, 220], [70, 200], [50, 175], [38, 150], [28, 128], [75, 140], [68, 100], [64, 75], [61, 52], [100, 135], [100, 92], [100, 64], [100, 38],
  [123, 140], [129, 100], [133, 75], [136, 54], [143, 152], [153, 122], [159, 102], [164, 82]];
const BONES = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12], [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20]];
const TIPS = new Set([4, 8, 12, 16, 20]);
const NS = 'http://www.w3.org/2000/svg';
const calm = matchMedia('(prefers-reduced-motion: reduce)');

/** Draws the hand into `host`. With `live`, it breathes slowly and leans towards the pointer. */
export function hand(host, { live = false, label = '' } = {}) {
  const svg = document.createElementNS(NS, 'svg');
  svg.setAttribute('viewBox', '0 0 200 240'); svg.classList.add('hand');
  if (label) { svg.setAttribute('role', 'img'); svg.setAttribute('aria-label', label); } else svg.setAttribute('aria-hidden', 'true');
  const id = `g${Math.random().toString(36).slice(2, 8)}`;
  svg.innerHTML = `<defs><linearGradient id="${id}" gradientUnits="userSpaceOnUse" x1="100" y1="230" x2="150" y2="40"><stop offset="0" stop-color="var(--violet)"/><stop offset="1" stop-color="var(--cyan)"/></linearGradient></defs>`;
  const g = document.createElementNS(NS, 'g');
  const lines = BONES.map(([a, b], i) => {
    const l = document.createElementNS(NS, 'line');
    l.setAttribute('stroke', `url(#${id})`); l.setAttribute('pathLength', 1); l.classList.add('bone'); l.style.setProperty('--i', i);
    g.append(l); return [l, a, b];
  });
  const dots = P.map((_, i) => {
    const c = document.createElementNS(NS, 'circle');
    c.setAttribute('r', TIPS.has(i) ? 4.2 : 2.4); c.classList.add(TIPS.has(i) ? 'tip' : 'joint'); c.style.setProperty('--i', i);
    g.append(c); return c;
  });
  svg.append(g); host.replaceChildren(svg);

  const place = (pts) => {
    lines.forEach(([l, a, b]) => { l.setAttribute('x1', pts[a][0]); l.setAttribute('y1', pts[a][1]); l.setAttribute('x2', pts[b][0]); l.setAttribute('y2', pts[b][1]); });
    dots.forEach((c, i) => { c.setAttribute('cx', pts[i][0]); c.setAttribute('cy', pts[i][1]); });
  };
  place(P);
  if (!live) return;

  // A spring follows the pointer, so the hand eases towards it instead of snapping.
  let want = [0, 0], at = [0, 0], vel = [0, 0], seen = true, raf = 0, last = performance.now();
  const onMove = (e) => {
    const r = host.getBoundingClientRect();
    want = [Math.max(-1, Math.min(1, (e.clientX - (r.left + r.width / 2)) / (r.width * 1.5))), Math.max(-1, Math.min(1, (e.clientY - (r.top + r.height / 2)) / (r.height * 1.5)))];
  };
  const frame = (now) => {
    const dt = Math.min(0.05, (now - last) / 1000); last = now;
    for (let k = 0; k < 2; k++) { vel[k] += ((want[k] - at[k]) * 60 - vel[k] * 11) * dt; at[k] += vel[k] * dt; }
    const t = now / 1000;
    place(P.map(([x, y], i) => {
      const lift = i ? (240 - y) / 240 : 0;                            // fingertips move most, the wrist stays put
      return [x + at[0] * 14 * lift + Math.sin(t * 0.9 + i * 0.7) * 1.6 * lift, y + at[1] * 8 * lift + Math.cos(t * 0.7 + i) * 1.4 * lift];
    }));
    g.setAttribute('transform', `rotate(${at[0] * 5} 100 220)`);
    raf = seen && !document.hidden ? requestAnimationFrame(frame) : 0;
  };
  const go = () => { if (!raf && seen && !calm.matches && !document.hidden) { last = performance.now(); raf = requestAnimationFrame(frame); } };
  new IntersectionObserver(([e]) => { seen = e.isIntersecting; go(); }).observe(host);
  addEventListener('pointermove', onMove, { passive: true });
  document.addEventListener('visibilitychange', go);
  go();
}
