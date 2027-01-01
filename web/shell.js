// The app shell: pages, navigation, theme, and the practice runs (daily challenge, sprint, lessons)
// that drive the recognition studio in app.js. Recognition itself is untouched: this file only
// chooses which sign to ask for next and records how each attempt went.
import * as rec from './app.js';
import { buildLessons, dailySigns, LESSONS } from './content.js';
import { NAMES, openSign, quizClick, quizKey, renderHome, renderLearn, renderPractice, renderProgress, startQuiz } from './pages.js';
import * as store from './store.js';
import { signedIn } from './account.js';
import { signsReady } from './signs.js';
import { renderToSign, stopSigns } from './tosign.js';

const $ = (id) => document.getElementById(id);
const calm = matchMedia('(prefers-reduced-motion: reduce)');
const app = { lessons: [], words: [] };
await signsReady;
try { const meta = await rec.metaReady; app.lessons = buildLessons(meta); app.words = meta.words.names; } catch (e) {
  console.error(e);
  app.lessons = LESSONS.filter((l) => l.kind !== 'words');      // letters and numbers still work without the word list
}

/* ---------- theme ---------- */
function theme(t) {
  document.documentElement.dataset.theme = t;
  const next = t === 'dark' ? 'light' : 'dark';
  $('theme').setAttribute('aria-label', `Switch to ${next} theme`);
  $('theme').innerHTML = `<svg aria-hidden="true"><use href="#i-${next === 'light' ? 'sun' : 'moon'}"/></svg><span>${next === 'light' ? 'Light' : 'Dark'} theme</span>`;
  document.querySelector('meta[name=theme-color]').content = t === 'dark' ? '#090B14' : '#F4F6FB';
}
theme(document.documentElement.dataset.theme || 'dark');
$('theme').onclick = () => { const t = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark'; store.set('theme', t); theme(t); };

/* ---------- pages ---------- */
const VIEWS = ['home', 'studio', 'sign', 'learn', 'practice', 'progress'];
const TITLES = { home: 'Home', studio: 'Recognition studio', sign: 'Text to sign', learn: 'Learn', practice: 'Practice arena', progress: 'Progress' };
let shown = null;
const parse = () => { const [, v = '', ...rest] = location.hash.replace(/^#/, '').split('/'); return { view: VIEWS.includes(v) ? v : 'home', arg: rest.length ? decodeURIComponent(rest.join('/')) : null }; };

function render(view, arg) {
  if (view === 'home') renderHome(app);
  if (view === 'sign') renderToSign(app.words, arg);
  if (view === 'learn') renderLearn(app, arg);
  if (view === 'practice') renderPractice(app);
  if (view === 'progress') renderProgress(app);
}

function show() {
  const { view, arg } = parse(), key = `${view}/${arg}`;
  if (key === shown) return;
  const from = shown?.split('/')[0];
  if (from === 'studio' && view !== 'studio') { if (run.type) finish(false); rec.endPractice(); rec.stopCamera(); }
  if (from === 'sign' && view !== 'sign') stopSigns();
  const swap = () => {
    for (const s of document.querySelectorAll('[data-view]')) s.hidden = s.dataset.view !== view;
    for (const a of document.querySelectorAll('[data-route]')) a.removeAttribute('aria-current');
    document.querySelector(`[data-route=${view}]`)?.setAttribute('aria-current', 'page');
    document.title = `${TITLES[view]} · Indian Sign Language to text`;
    render(view, arg);
    if (from !== view) scrollTo({ top: 0 });
  };
  const sameView = from === view;
  if (shown && !sameView && document.startViewTransition && !calm.matches) document.startViewTransition(swap); else swap();
  if (shown && !sameView) $('app').focus({ preventScroll: true });
  shown = key;
  if (view === 'studio') rec.ensureLoaded();
}
addEventListener('hashchange', show);
const go = (hash) => { if (location.hash !== hash) location.hash = hash; show(); };
document.addEventListener('isl:leave', () => go('#/'));       // signing out: end the run and stop the camera

// Pages follow the records: anything that changes progress redraws the page on screen.
document.addEventListener('isl:store', () => { const { view, arg } = parse(); if (view !== 'studio') render(view, arg); });

/* ---------- name ---------- */
$('nameEdit').onclick = () => { $('nameForm').hidden = false; $('nameEdit').hidden = true; $('nameInput').value = store.get('name'); $('nameInput').focus(); };
$('nameForm').onsubmit = (e) => { e.preventDefault(); store.set('name', $('nameInput').value.trim().slice(0, 30)); $('nameForm').hidden = true; $('nameEdit').hidden = false; $('nameEdit').focus(); };

/* ---------- practice runs that drive the studio ---------- */
let run = {}, clock = 0;
const shuffle = (a) => { const b = [...a]; for (let i = b.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [b[i], b[j]] = [b[j], b[i]]; } return b; };

/** type: daily | lesson | single | random | sprint. list: the signs to ask for, in order (none for random and sprint). */
async function start(type, kind, list = null, title = NAMES[type]) {
  if (run.type) finish(false);
  go('#/studio');
  await rec.metaReady;
  rec.setMode(kind);                       // may end an earlier practice; the new run starts after it
  $('done').hidden = true;
  run = { type, kind, list, title, i: 0, right: 0, tries: 0, skipped: 0, ends: 0 };
  rec.hooks.advanceMs = type === 'sprint' ? 700 : 1500;
  rec.hooks.next = () => {
    if (run.list) { run.i++; if (run.i >= run.list.length) { run.finishing = true; return null; } return run.list[run.i]; }
    if (run.type === 'sprint' && run.ends && Date.now() >= run.ends) { run.finishing = true; return null; }
    return undefined;                      // a random sign of the same kind
  };
  rec.practise(list ? list[0] : undefined);
  if (type === 'sprint' && rec.cameraOn()) beginClock();
  hud();
}
function beginClock() {
  if (run.type !== 'sprint' || run.ends) return;
  run.ends = Date.now() + 60000;
  clearInterval(clock);
  clock = setInterval(() => { if (Date.now() >= run.ends) { run.finishing = true; rec.endPractice(); } else hud(); }, 250);
}
function hud() {
  const on = !!run.type; $('hud').hidden = !on; if (!on) return;
  $('hudTitle').textContent = run.title;
  let share = 0;
  if (run.list) { $('hudMeta').textContent = run.list.length > 1 ? `${Math.min(run.i + 1, run.list.length)} of ${run.list.length}` : ''; share = run.i / run.list.length; }
  else if (run.type === 'sprint') {
    const left = run.ends ? Math.max(0, run.ends - Date.now()) : 60000;
    $('hudMeta').textContent = run.ends ? `0:${String(Math.ceil(left / 1000)).padStart(2, '0')}` : 'Clock starts with your camera';
    share = 1 - left / 60000;
  } else $('hudMeta').textContent = plural(run.tries, 'try', 'tries');
  $('hudBar').style.setProperty('--w', `${share * 100}%`);
  $('hudScore').textContent = `${run.right} right${run.skipped ? `, ${run.skipped} skipped` : ''}`;
  $('hudSkip').hidden = run.type === 'single';
}
const plural = (n, one, many) => `${n} ${n === 1 ? one : many}`;

/** End the run, save it, and show the summary over the camera if the studio is on screen. */
function finish(showIt = true) {
  if (!run.type) return;
  clearInterval(clock);
  const r = run; run = {}; rec.hooks.next = null; rec.hooks.advanceMs = 2200; hud();
  const total = r.list ? r.list.length : r.tries;
  const reachedEnd = !!r.finishing;
  if (r.tries || r.skipped) store.addChallenge({ type: r.type, kind: r.kind, right: r.right, tries: r.tries, skipped: r.skipped, total, done: r.list ? reachedEnd : true });
  if (!showIt || (!r.tries && !r.skipped)) return;
  $('doneTitle').textContent = r.type === 'sprint' ? `${plural(r.right, 'sign', 'signs')} in 60 seconds` : reachedEnd ? `${r.title} complete` : `${r.title} ended`;
  $('doneText').textContent = r.list
    ? `${r.right} of ${r.list.length} read correctly${r.skipped ? `, ${r.skipped} skipped` : ''}. ${r.tries} ${r.tries === 1 ? 'try' : 'tries'} in all.`
    : `${r.right} correct from ${plural(r.tries, 'try', 'tries')}${r.skipped ? `, ${r.skipped} skipped` : ''}.`;
  $('doneAgain').onclick = () => start(r.type, r.kind, r.list && r.type === 'lesson' ? shuffle(r.list) : r.list, r.title);
  $('done').hidden = false; $('doneAgain').focus({ preventScroll: true });
}

document.addEventListener('isl:attempt', (e) => {
  const d = e.detail;
  store.addAttempt({ sign: d.sign, kind: d.kind, ok: d.ok, got: d.got, src: run.type ?? 'practice' });
  if (run.type) { run.tries++; if (d.ok) run.right++; hud(); }
});
document.addEventListener('isl:practice-end', () => { if (run.type) finish(parse().view === 'studio'); });
document.addEventListener('isl:camera', (e) => { if (e.detail.state === 'live') beginClock(); });
$('hudEnd').onclick = () => { run.finishing = run.type === 'sprint' || run.type === 'random'; rec.endPractice(); };
$('hudSkip').onclick = () => {
  if (!run.type) return;
  run.skipped++;
  const n = rec.hooks.next();
  if (n === null) rec.endPractice(); else rec.practise(n);
  hud();
};
$('doneClose').onclick = () => { $('done').hidden = true; $('camera').focus(); };

function lessonRun(id) {
  const l = app.lessons.find((x) => x.id === id); if (!l) return;
  const stats = store.signStats(), todo = l.signs.filter((s) => store.statusOf(stats, s, l.kind) !== 'mastered');
  start('lesson', l.kind, shuffle(todo.length ? todo : l.signs).slice(0, 10), l.name);
}

/* ---------- clicks anywhere in the pages ---------- */
document.addEventListener('click', (e) => {
  const t = e.target.closest('button, a'); if (!t) return;
  if (t.dataset.sign) openSign(app, t.dataset.sign, t.dataset.kind);
  if (t.dataset.lessonPractise) lessonRun(t.dataset.lessonPractise);
  if (t.dataset.practiseOne) { $('sheet').close(); start('single', t.dataset.kind, [t.dataset.practiseOne], `Practise “${t.dataset.practiseOne}”`); }
  if ('daily' in t.dataset) start('daily', 'words', dailySigns(app.lessons));
  if ('close' in t.dataset) $('sheet').close();
  if (t.dataset.goal) { store.set('goal', Math.max(5, Math.min(100, store.get('goal') + Number(t.dataset.goal)))); }
  if ('reset' in t.dataset && confirm(`Clear all your progress ${signedIn() ? 'in your account, on every device' : 'in this browser'}? This cannot be undone.`)) store.reset(signedIn());
});
$('sheet').addEventListener('click', (e) => { if (e.target === $('sheet')) $('sheet').close(); });
$('startRandom').onclick = () => start('random', document.querySelector('input[name=randomKind]:checked').value);
$('startSprint').onclick = () => start('sprint', document.querySelector('input[name=sprintKind]:checked').value);
$('startQuiz').onclick = startQuiz;
$('quiz').addEventListener('click', quizClick);
document.addEventListener('keydown', (e) => { if (parse().view === 'practice' && !e.target.closest('input, textarea')) quizKey(e); });
$('signForm').onsubmit = (e) => { e.preventDefault(); const t = $('signText').value.trim(); go(t ? `#/sign/${encodeURIComponent(t)}` : '#/sign'); };
$('sheet').addEventListener('close', () => $('sheet').querySelector('video')?.pause());
$('search').oninput = () => renderLearn(app, parse().arg);

show();
document.documentElement.classList.add('ready');
