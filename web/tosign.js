// The "Text to sign" page: plays one video after another for what was typed.
import { clip, plan, youtube } from './signs.js';

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const NAME = { words: 'Word', letters: 'Letter', numbers: 'Number' };
const video = $('signVideo');
let steps = [], at = 0, shown = null;

function play(i, start = true) {
  at = i;
  const s = steps[i];
  for (const b of $('signPlan').querySelectorAll('[data-step]')) b.toggleAttribute('aria-current', +b.dataset.step === i);
  $('signPlan').querySelector('[aria-current]')?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  $('signNow').textContent = s.sign;
  $('signOf').textContent = `${NAME[s.kind]}${s.spelling ? ` in “${s.said}”` : ''} · ${i + 1} of ${steps.length}`;
  $('signSource').textContent = `Video: ${s.clip.source}.${s.clip.checked ? '' : ' Signs differ by region, and the studio may expect another version of this one.'}`;
  video.src = s.clip.src; video.playbackRate = +$('signSpeed').value;      // a new src resets the speed in some browsers
  video.setAttribute('aria-label', `${NAME[s.kind]} ${s.sign} in Indian Sign Language`);
  if (start) video.play().catch(() => {});                                  // blocked or replaced by the next one
  if (steps[i + 1]) fetch(steps[i + 1].clip.src).catch(() => {});           // ready before it is needed
}
video.onplay = () => { video.playbackRate = +$('signSpeed').value; $('signPlay').lastElementChild.textContent = 'Pause'; };
video.onpause = () => { $('signPlay').lastElementChild.textContent = video.ended && at === steps.length - 1 ? 'Play again' : 'Play'; };
video.onended = () => { if (at + 1 < steps.length) play(at + 1); else if ($('signLoop').checked) play(0); else $('signPlay').lastElementChild.textContent = 'Play again'; };
video.onerror = () => { if (video.getAttribute('src')) $('signSource').textContent = 'This video could not load. Check your internet connection.'; };
$('signPlay').onclick = () => { if (!video.paused) video.pause(); else if (video.ended) play(0); else video.play().catch(() => {}); };
$('signSpeed').onchange = () => { video.playbackRate = +$('signSpeed').value; };
$('signPlan').onclick = (e) => { const b = e.target.closest('[data-step]'); if (b) play(+b.dataset.step); };

/** Show the signs for the text in the address (#/sign/<text>). words: the signs the site knows. */
export function renderToSign(words, text) {
  text = (text ?? '').slice(0, 200);
  if (text === shown) return;
  shown = text; steps = [];
  $('signText').value = text;
  const parts = plan(text, words).map((p) => {
    const signs = p.signs.map((s) => ({ ...s, clip: clip(s.sign, s.kind), said: p.said, spelling: p.type === 'spell' && p.signs.length > 1 }));
    return { ...p, signs, missing: signs.filter((s) => !s.clip) };
  });
  const html = parts.map((p) => {
    const buttons = p.signs.filter((s) => s.clip).map((s) => `<button type="button" data-step="${steps.push(s) - 1}">${esc(s.sign)}</button>`).join('');
    const note = p.type === 'drop' ? 'not signed' : p.type === 'spell' && p.signs.length > 1 ? 'spelled' : '';
    const search = p.missing.length || (p.type === 'spell' && /\p{L}{2}/u.test(p.said)) ? `<a href="${youtube(p.said)}" target="_blank" rel="noopener noreferrer">Look for its sign on ISLRTC’s YouTube</a>` : '';
    return `<li class="${p.type}"><span class="said">${esc(p.said)}${note ? ` <small>${note}</small>` : ''}</span>${buttons ? `<span class="steps">${buttons}</span>` : ''}${search}</li>`;
  }).join('');
  $('signPlan').innerHTML = html;
  $('signEmpty').hidden = !!steps.length; $('signPlayer').hidden = !steps.length;
  $('signEmpty').textContent = text.trim() && !steps.length ? 'There is nothing to show for that. Use English letters and numbers.' : 'The signs play here.';
  if (steps.length) play(0); else stopSigns();
}
/** Leaving the page. */
export function stopSigns() { video.pause(); }
