// Small SVG charts drawn from the learner's own records. No chart library.

const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const day = (t, o) => new Date(t).toLocaleDateString([], o);

/** Vertical bars, one per day. Each bar has a text alternative in its title. */
export function bars(rows, { value, label, title, max, highlightLast = true }) {
  const w = 320, h = 140, pad = 22, n = rows.length, gap = 8, bw = (w - gap * (n - 1)) / n;
  const top = Math.max(max ?? 0, ...rows.map(value), 1);
  const cols = rows.map((r, i) => {
    const v = value(r), bh = Math.max(v ? 4 : 2, ((h - pad - 10) * v) / top), x = i * (bw + gap), y = h - pad - bh;
    return `<g class="bar${i === n - 1 && highlightLast ? ' now' : ''}${v ? '' : ' zero'}"><title>${esc(title(r))}</title>
      <rect x="${x}" y="${y}" width="${bw}" height="${bh}" rx="${Math.min(6, bw / 2)}" style="--i:${i}"/>
      <text x="${x + bw / 2}" y="${h - 6}" text-anchor="middle">${esc(label(r))}</text>
      ${v ? `<text class="v" x="${x + bw / 2}" y="${y - 6}" text-anchor="middle">${v}</text>` : ''}</g>`;
  });
  return `<svg class="chart bars" viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(rows.map(title).join('. '))}">${cols.join('')}</svg>`;
}

/** A line through daily accuracy. Days without practice leave a gap rather than counting as 0%. */
export function line(rows, { title }) {
  const w = 640, h = 200, l = 36, r = 8, t = 12, b = 26;
  const xs = (i) => l + ((w - l - r) * i) / Math.max(rows.length - 1, 1), ys = (v) => t + (h - t - b) * (1 - v);
  const grid = [0, 0.5, 1].map((v) => `<line class="grid" x1="${l}" x2="${w - r}" y1="${ys(v)}" y2="${ys(v)}"/><text class="axis" x="${l - 8}" y="${ys(v) + 4}" text-anchor="end">${v * 100}%</text>`).join('');
  const segs = []; let cur = [];
  rows.forEach((d, i) => { if (d.tries) cur.push([xs(i), ys(d.right / d.tries), d, i]); else if (cur.length) { segs.push(cur); cur = []; } });
  if (cur.length) segs.push(cur);
  const paths = segs.map((s) => `<path class="stroke" d="M${s.map(([x, y]) => `${x},${y}`).join('L')}"/>`).join('');
  const areas = segs.filter((s) => s.length > 1).map((s) => `<path class="area" d="M${s[0][0]},${ys(0)}L${s.map(([x, y]) => `${x},${y}`).join('L')}L${s[s.length - 1][0]},${ys(0)}Z"/>`).join('');
  const dots = segs.flat().map(([x, y, d]) => `<circle cx="${x}" cy="${y}" r="3.5"><title>${esc(title(d))}</title></circle>`).join('');
  const ticks = rows.map((d, i) => (i % 7 === rows.length % 7 || i === rows.length - 1 ? `<text class="axis" x="${xs(i)}" y="${h - 6}" text-anchor="middle">${esc(day(d.day, { day: 'numeric', month: 'short' }))}</text>` : '')).join('');
  const said = segs.flat().map(([, , d]) => title(d)).join('. ') || 'No practice in this period.';
  return `<svg class="chart line" viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(said)}"><defs><linearGradient id="lineFill" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="var(--violet)" stop-opacity=".35"/><stop offset="1" stop-color="var(--violet)" stop-opacity="0"/></linearGradient></defs>${grid}${areas}${paths}${dots}${ticks}</svg>`;
}

/** A ring showing a share from 0 to 1, with words inside. */
export function ring(share, inner, label) {
  const r = 52, c = 2 * Math.PI * r;
  return `<svg class="chart ring" viewBox="0 0 128 128" role="img" aria-label="${esc(label)}"><circle class="track" cx="64" cy="64" r="${r}"/>
    <circle class="fill${share > 0 ? '' : ' zero'}" cx="64" cy="64" r="${r}" stroke-dasharray="${c}" style="--off:${c * (1 - Math.min(1, share))}px" transform="rotate(-90 64 64)"/>
    <foreignObject x="14" y="34" width="100" height="60"><div class="ring-in" xmlns="http://www.w3.org/1999/xhtml">${inner}</div></foreignObject></svg>`;
}

/** The last 12 weeks as a grid of days, darker on days with more practice. */
export function heat(days) {
  const now = new Date(); now.setHours(0, 0, 0, 0);
  const start = new Date(now); start.setDate(start.getDate() - 83 - ((start.getDay() + 6) % 7));
  const cells = [], s = 13, g = 3;
  let col = 0;
  for (let d = new Date(start); d <= now; d.setDate(d.getDate() + 1)) {
    const row = (d.getDay() + 6) % 7, n = days.get(+d) ?? 0, lv = n === 0 ? 0 : n < 5 ? 1 : n < 15 ? 2 : 3;
    if (row === 0 && cells.length) col++;
    cells.push(`<rect x="${col * (s + g)}" y="${row * (s + g)}" width="${s}" height="${s}" rx="3" class="l${lv}"><title>${esc(day(+d, { weekday: 'short', day: 'numeric', month: 'short' }))}: ${n ? `${n} practised` : 'no practice'}</title></rect>`);
  }
  const active = [...days.values()].filter(Boolean).length;
  return `<svg class="chart heat" viewBox="0 0 ${(col + 1) * (s + g)} ${7 * (s + g)}" role="img" aria-label="Practice on ${active} of the last 84 days">${cells.join('')}</svg>`;
}
