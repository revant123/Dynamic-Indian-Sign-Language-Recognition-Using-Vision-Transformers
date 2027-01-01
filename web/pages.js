// Home, Learn, Practice and Progress pages. Everything shown is worked out from model/meta.json,
// content.js and the learner's own records in store.js.
import { ACHIEVEMENTS, GLOSSES, LEVELS, dailySigns, howTo, lessonOf } from './content.js';
import { bars, heat, line, ring } from './charts.js';
import { hand } from './hand.js';
import { sentence } from './sentence.js';
import { clip, youtube } from './signs.js';
import * as store from './store.js';
import { signedIn } from './account.js';

const $ = (id) => document.getElementById(id);
export const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const pct = (v) => `${Math.round(v * 100)}%`;
const icon = (id) => `<svg aria-hidden="true"><use href="#i-${id}"/></svg>`;
const KIND = { words: 'word', letters: 'letter', numbers: 'number' };
const plural = (n, one, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;
const ago = (t) => {
  const d = Math.round((store.dayKey(Date.now()) === store.dayKey(t) ? 0 : (Date.now() - t) / 864e5) + 0.49);
  return d === 0 ? `Today, ${new Date(t).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}` : d === 1 ? 'Yesterday' : new Date(t).toLocaleDateString([], { day: 'numeric', month: 'short' });
};

/** A progress bar with mastered and learning parts. */
function track(mastered, learning, total, label) {
  const m = total ? (mastered / total) * 100 : 0, l = total ? (learning / total) * 100 : 0;
  return `<div class="track" role="img" aria-label="${esc(label)}"><i class="m" style="--w:${m}%"></i><i class="l" style="--w:${l}%;--x:${m}%"></i></div>`;
}

/** The lesson to carry on with: the last one opened, unless it is finished, then the first unfinished one. */
function continueLesson(sum, lessons) {
  const by = new Map(sum.byLesson.map((b) => [b.lesson.id, b]));
  const last = lessons.find((l) => l.id === sum.lastLesson);
  if (last && by.get(last.id).share < 1) return by.get(last.id);
  return sum.byLesson.find((b) => b.share < 1) ?? sum.byLesson[0];
}

/* ===================== HOME ===================== */
let handDrawn = false;
export function renderHome(app) {
  const { lessons } = app, sum = store.summary(lessons);
  const h = new Date().getHours(), hello = h < 12 ? 'Good morning' : h < 17 ? 'Good afternoon' : 'Good evening';
  $('homeTitle').textContent = sum.name ? `${hello}, ${sum.name}.` : `${hello}.`;
  $('nameEdit').textContent = sum.name ? 'Change your name' : 'Add your name';
  const left = Math.max(0, sum.goal - sum.todayRight);
  $('homeLede').textContent = !sum.tries && !sum.quizzes.length
    ? 'Learn Indian Sign Language with a studio that reads your signs as you make them. Start with the alphabet, or open the studio and sign.'
    : left ? `${plural(left, 'more correct sign')} ${left === 1 ? 'reaches' : 'reach'} today’s goal of ${sum.goal}.` : 'You reached today’s goal. Every sign from here is extra practice.';
  if (!handDrawn) { hand($('heroHand'), { live: true, label: 'A hand drawn as 21 connected points' }); handDrawn = true; }

  const cont = continueLesson(sum, lessons);
  $('heroContinue').textContent = sum.tries ? `Continue ${cont.lesson.name.toLowerCase()}` : 'Start the alphabet';
  $('heroContinue').href = `#/learn/${sum.tries ? cont.lesson.id : 'alphabet'}`;

  $('goal').innerHTML = `${ring(sum.todayRight / sum.goal, `<b>${sum.todayRight}</b><span>of ${sum.goal}</span>`, `${sum.todayRight} of ${sum.goal} correct signs today`)}
    <div><h2>Today’s goal</h2><p>${sum.todayRight >= sum.goal ? 'Reached. Well signed.' : `${plural(sum.goal, 'correct sign')} a day.`}</p>
    <div class="stepper" role="group" aria-label="Daily goal"><button type="button" class="btn icon small ghost" data-goal="-5" aria-label="Lower the goal by 5">−</button><span>${sum.goal}</span><button type="button" class="btn icon small ghost" data-goal="5" aria-label="Raise the goal by 5">+</button></div></div>`;
  const overall = sum.total ? sum.mastered / sum.total : 0;
  $('stats').innerHTML = `
    <div class="stat"><dt>${icon('flame')}Streak</dt><dd><b>${sum.streak}</b> ${sum.streak === 1 ? 'day' : 'days'}</dd></div>
    <div class="stat"><dt>${icon('spark')}Signs mastered</dt><dd><b>${sum.mastered}</b> of ${sum.total}</dd></div>
    <div class="stat wide"><dt>${icon('chart')}Overall progress</dt><dd><b>${(overall * 100).toFixed(overall && overall < 0.1 ? 1 : 0)}%</b>${track(sum.mastered, 0, sum.total, `${sum.mastered} of ${sum.total} signs mastered`)}</dd></div>`;

  const c = cont.lesson, nextSigns = c.signs.filter((s) => store.statusOf(sum.stats, s, c.kind) !== 'mastered').slice(0, 8);
  $('continueCard').innerHTML = `<h2 class="label" id="continueTitle">${sum.tries ? 'Continue learning' : 'Start here'}</h2>
    <p class="big-name">${esc(c.name)}</p><p class="muted">${esc(c.blurb)}</p>
    ${track(cont.mastered, cont.learning, c.signs.length, `${cont.mastered} mastered and ${cont.learning} being learnt, of ${c.signs.length}`)}
    <p class="small muted">${cont.mastered} of ${c.signs.length} mastered${cont.learning ? `, ${cont.learning} in progress` : ''}</p>
    <ul class="glyphs">${nextSigns.map((s) => `<li><button type="button" data-sign="${esc(s)}" data-kind="${c.kind}" class="${c.kind === 'words' ? 'w' : ''}">${esc(s)}</button></li>`).join('')}</ul>
    <div class="row"><button class="btn primary" type="button" data-lesson-practise="${c.id}">${icon('camera')}Practise with camera</button><a class="btn ghost" href="#/learn/${c.id}">Open lesson</a></div>`;

  dailyCard($('dailyCard'), app, sum, 'dailyTitle');

  const week = store.daily(7), any = week.some((d) => d.tries || d.quiz);
  $('weekChart').innerHTML = any
    ? bars(week, { value: (d) => d.right, label: (d) => new Date(d.day).toLocaleDateString([], { weekday: 'narrow' }), title: (d) => `${new Date(d.day).toLocaleDateString([], { weekday: 'long' })}: ${d.right} correct of ${d.tries} tries${d.quiz ? `, ${d.quiz} quiz questions` : ''}`, max: sum.goal })
      + `<p class="small muted">${week.reduce((s, d) => s + d.right, 0)} correct signs in the last 7 days.</p>`
    : `<div class="empty"><p>Your week fills in as you practise.</p><a class="btn small" href="#/practice">Go to practice</a></div>`;

  const recs = sum.byLesson.filter((b) => b.lesson.id !== c.id && b.share < 1).sort((a, b) => a.lesson.level - b.lesson.level || a.share - b.share).slice(0, 3);
  $('recommend').innerHTML = recs.map((b) => lessonRow(b)).join('');

  const earned = ACHIEVEMENTS.filter((a) => a.test(sum)).map((a) => ({ ...a, on: true })), locked = ACHIEVEMENTS.filter((a) => !a.test(sum));
  $('recentAwards').innerHTML = [...earned.slice(-3).reverse(), ...locked.slice(0, Math.max(1, 4 - Math.min(3, earned.length)))].map(award).join('');
}

const lessonRow = (b) => `<li><a href="#/learn/${b.lesson.id}"><span class="lr-name">${esc(b.lesson.name)}</span>
  <span class="lr-meta">${LEVELS[b.lesson.level]} · ${plural(b.lesson.signs.length, 'sign')}</span>${track(b.mastered, b.learning, b.lesson.signs.length, `${b.mastered} of ${b.lesson.signs.length} mastered`)}</a></li>`;
const award = (a) => `<li class="award${a.on ? ' on' : ''}">${icon('trophy')}<b>${esc(a.name)}</b><span>${a.on ? 'Earned' : esc(a.about)}</span></li>`;

function dailyCard(el, app, sum, titleId) {
  const words = dailySigns(app.lessons), today = sum.challenges.filter((c) => c.type === 'daily' && c.t >= new Date().setHours(0, 0, 0, 0)).pop();
  el.innerHTML = `<h2 class="label" id="${titleId}">${icon('spark')}Daily challenge</h2>
    <p class="big-name">${today?.done ? `Done today: ${today.right} of ${today.total}` : 'Five words for today'}</p>
    <ol class="daily-list">${words.map((w) => `<li>${esc(w)}</li>`).join('')}</ol>
    <p class="small muted">${today?.done ? 'A new set arrives tomorrow. You can play this one again.' : 'Sign each word to the camera. Everyone gets the same five today.'}</p>
    <button class="btn ${today?.done ? '' : 'primary'}" type="button" data-daily>${icon('play')}${today?.done ? 'Play again' : 'Start the challenge'}</button>`;
}

/* ===================== LEARN ===================== */
export function renderLearn(app, arg) {
  const { lessons } = app, sum = store.summary(lessons);
  const active = lessons.find((l) => l.id === arg) ?? lessons[0];
  if (arg && active && store.get('lastLesson') !== active.id) store.set('lastLesson', active.id);
  $('lessonNav').innerHTML = sum.byLesson.map((b) => `<li><a href="#/learn/${b.lesson.id}"${b.lesson.id === active.id ? ' aria-current="page"' : ''}>
    <span>${esc(b.lesson.name)}</span><small>${b.mastered}/${b.lesson.signs.length}</small>${track(b.mastered, b.learning, b.lesson.signs.length, `${b.mastered} of ${b.lesson.signs.length} mastered`)}</a></li>`).join('');
  const q = $('search').value.trim().toLowerCase();
  if (q) { searchResults(app, q, sum); return; }
  const b = sum.byLesson.find((x) => x.lesson.id === active.id);
  $('lesson').innerHTML = `<header class="lesson-head">
      <div><p class="level l${active.level}">${LEVELS[active.level]}</p><h2 class="lesson-title">${esc(active.name)}</h2><p class="muted">${esc(active.blurb)}</p></div>
      <div class="lesson-side"><p><b>${b.mastered}</b> of ${active.signs.length} mastered</p>${track(b.mastered, b.learning, active.signs.length, `${b.mastered} of ${active.signs.length} mastered`)}
      <button class="btn primary" type="button" data-lesson-practise="${active.id}">${icon('camera')}Practise this lesson</button></div>
    </header>
    <ul class="sign-grid ${active.kind}">${active.signs.map((s) => signCard(s, active, sum)).join('')}</ul>
    <p class="small muted footnote">Levels are a rough guide by topic. Choose a sign to watch a video of it.</p>`;
}

function signCard(s, lesson, sum) {
  const st = store.statusOf(sum.stats, s, lesson.kind), n = sum.stats.get(`${lesson.kind}:${s}`)?.right ?? 0;
  const label = st === 'mastered' ? 'Mastered' : st === 'learning' ? `${Math.min(n, store.MASTERED_AT)} of ${store.MASTERED_AT} right` : 'New';
  return `<li><button type="button" class="sign-card ${st}" data-sign="${esc(s)}" data-kind="${lesson.kind}">
    <span class="glyph">${esc(s)}</span><span class="sc-foot"><span class="state">${label}</span><span class="dots" aria-label="Level ${lesson.level} of 3">${[1, 2, 3].map((i) => `<i class="${i <= lesson.level ? 'on' : ''}"></i>`).join('')}</span></span></button></li>`;
}

function searchResults(app, q, sum) {
  const hits = [];
  for (const l of app.lessons) if (!l.track) for (const s of l.signs) if (s.toLowerCase().includes(q)) hits.push([s, l]);
  hits.sort((a, b) => b[0].toLowerCase().startsWith(q) - a[0].toLowerCase().startsWith(q));
  $('lesson').innerHTML = `<header class="lesson-head"><div><h2 class="lesson-title">${hits.length ? plural(hits.length, 'sign') : 'No matches'}</h2>
    <p class="muted">${hits.length ? `Matching “${esc($('search').value.trim())}”.` : `“${esc($('search').value.trim())}” is not a sign the studio knows yet. `}</p>${hits.length ? '' : `<div class="row"><a class="btn primary" href="#/sign/${encodeURIComponent(q)}">${icon('video')}See it fingerspelled</a><a class="btn" href="${youtube(q)}" target="_blank" rel="noopener noreferrer">Search ISLRTC on YouTube</a></div>`}</div></header>
    <ul class="sign-grid">${hits.slice(0, 80).map(([s, l]) => signCard(s, l, sum)).join('')}</ul>`;
}

/** The detail sheet for one sign. */
export function openSign(app, sign, kind) {
  const lesson = lessonOf(app.lessons, sign, kind), sum = store.summary(app.lessons), st = sum.stats.get(`${kind}:${sign}`);
  const status = store.statusOf(sum.stats, sign, kind), ours = clip(sign, kind);
  $('sheetBody').innerHTML = `<button class="btn icon ghost close" type="button" data-close aria-label="Close">${icon('x')}</button>
    <div class="sheet-art">${ours ? `<video src="${ours.src}" autoplay loop muted playsinline controls aria-label="${esc(sign)} in Indian Sign Language"></video>` : `<div class="sheet-hand"></div><span class="glyph ${kind === 'words' ? 'w' : ''}">${esc(sign)}</span>`}</div>
    <div class="sheet-copy">
      <p class="level l${lesson?.level ?? 2}">${lesson ? `${esc(lesson.name)} · ${LEVELS[lesson.level]}` : 'Sign'}</p>
      <h2 id="sheetTitle" class="lesson-title">${esc(sign)}</h2>
      <p>${esc(howTo(kind))}</p>
      <dl class="mini"><div><dt>Status</dt><dd>${status === 'mastered' ? 'Mastered' : status === 'learning' ? 'Learning' : 'Not tried yet'}</dd></div>
        <div><dt>Correct readings</dt><dd>${st?.right ?? 0} of ${st?.tries ?? 0} tries</dd></div></dl>
      <p class="small muted">${ours ? `Video: ${ours.source}.${ours.checked ? '' : ' Signs differ by region, and the studio may expect another version of this one.'}` : 'We have no video of this sign yet. The button searches the official ISLRTC channel.'}</p>
      <div class="row"><button class="btn primary" type="button" data-practise-one="${esc(sign)}" data-kind="${kind}">${icon('camera')}Practise with camera</button>
      ${ours ? '' : `<a class="btn" href="${youtube(kind === 'words' ? sign : `${KIND[kind]} ${sign}`)}" target="_blank" rel="noopener noreferrer">${icon('video')}Search ISLRTC on YouTube</a>`}</div>
    </div>`;
  const art = $('sheetBody').querySelector('.sheet-hand'); if (art) hand(art);
  const d = $('sheet'); if (!d.open) d.showModal();
}

/* ===================== PRACTICE ===================== */
export function renderPractice(app) {
  const sum = store.summary(app.lessons);
  dailyCard($('dailyArena'), app, sum, 'dailyArenaTitle');
  const rows = [...sum.challenges.map((c) => ({ t: c.t, name: NAMES[c.type] ?? 'Practice', what: c.kind ? `${KIND[c.kind]}s` : '', score: c.type === 'sprint' ? `${c.right} in 60 s` : `${c.right} of ${c.total ?? c.tries}`, sub: c.skipped ? `${c.skipped} skipped` : '' })),
    ...sum.quizzes.map((q) => ({ t: q.t, name: 'Sentence quiz', what: '', score: `${q.right} of ${q.total}`, sub: '' }))].sort((a, b) => b.t - a.t).slice(0, 8);
  $('results').innerHTML = rows.length
    ? `<table class="results-table"><thead><tr><th scope="col">When</th><th scope="col">Practice</th><th scope="col">Score</th></tr></thead><tbody>${rows.map((r) => `<tr><td>${ago(r.t)}</td><td>${esc(r.name)}${r.what ? ` <span class="muted">· ${r.what}</span>` : ''}</td><td><b>${esc(r.score)}</b>${r.sub ? ` <span class="muted">${esc(r.sub)}</span>` : ''}</td></tr>`).join('')}</tbody></table>`
    : '<div class="empty"><p>Finish a challenge or a quiz and your scores appear here.</p></div>';
}
export const NAMES = { daily: 'Daily challenge', sprint: '60-second sprint', random: 'Sign it', lesson: 'Lesson practice', single: 'One sign' };

/* ---------- sentence quiz: answers come from sentence.js, the studio's own rules ---------- */
const shuffle = (a) => { const b = [...a]; for (let i = b.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [b[i], b[j]] = [b[j], b[i]]; } return b; };
const toTokens = (g) => g.map((w) => ({ w }));
const english = (g) => sentence(toTokens(g));
const ASKS = new Set(['What', 'Where', 'Which', 'Why']), TIMES = new Set(['Yesterday', 'Today', 'Tomorrow', 'Tonight']);
function why(g) {
  if (g.some((w) => ASKS.has(w))) return 'In ISL the question word goes at the end of the sentence.';
  if (TIMES.has(g[0]) || g.some((w) => TIMES.has(w))) return 'In ISL the time comes first, and the verb comes last.';
  return 'In ISL the verb or describing word usually comes last.';
}
function questions() {
  const pool = shuffle(GLOSSES), out = [];
  for (const g of pool.slice(0, 8)) {
    const right = english(g);
    if (out.length % 2 === 0 || g.length < 3) {
      const wrong = shuffle(GLOSSES.filter((x) => english(x) !== right)).slice(0, 3).map(english);
      out.push({ ask: 'What does this signed sentence mean?', gloss: g, options: shuffle([right, ...wrong]), right, why: why(g) });
    } else {
      const moved = [g[g.length - 1], ...g.slice(0, -1)], swapped = [...g.slice(1), g[0]];
      const opts = [g, moved, swapped].map((o) => o.join(' · ')).filter((o, i, a) => a.indexOf(o) === i);
      out.push({ ask: `How would you sign “${right}”?`, options: shuffle(opts), right: g.join(' · '), why: why(g) });
    }
  }
  return out;
}

let quiz = null;
export function startQuiz() { quiz = { qs: questions(), i: 0, right: 0, picked: null }; drawQuiz(); $('quiz').hidden = false; $('quiz').scrollIntoView({ behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth', block: 'start' }); }
function drawQuiz() {
  const el = $('quiz');
  if (quiz.i >= quiz.qs.length) {
    store.addQuiz({ right: quiz.right, total: quiz.qs.length });
    el.innerHTML = `<div class="quiz-end"><h2 class="lesson-title">${quiz.right} of ${quiz.qs.length} right</h2>
      <p class="muted">${quiz.right === quiz.qs.length ? 'Every one. Your ISL word order is solid.' : 'Remember: time first, then who, then what, and the verb or question word last.'}</p>
      <div class="row"><button class="btn primary" type="button" data-quiz="again">Try another quiz</button><button class="btn ghost" type="button" data-quiz="close">Close</button></div></div>`;
    el.querySelector('button').focus(); return;
  }
  const q = quiz.qs[quiz.i], done = quiz.picked !== null;
  el.innerHTML = `<div class="quiz-top"><span class="muted">Question ${quiz.i + 1} of ${quiz.qs.length}</span><span class="muted">${quiz.right} right</span></div>
    <div class="hud-bar"><i style="--w:${(quiz.i / quiz.qs.length) * 100}%"></i></div>
    <h2 class="quiz-q">${esc(q.ask)}</h2>
    ${q.gloss ? `<ol class="gloss">${q.gloss.map((w) => `<li>${esc(w)}</li>`).join('')}</ol>` : ''}
    <div class="options">${q.options.map((o, i) => {
      const cls = done ? (o === q.right ? ' right' : o === quiz.picked ? ' wrong' : '') : '';
      return `<button type="button" class="option${cls}" data-option="${i}"${done ? ' disabled' : ''}><span class="key">${i + 1}</span>${esc(o)}</button>`;
    }).join('')}</div>
    <p class="quiz-why" role="status">${done ? `${quiz.picked === q.right ? 'Correct.' : `Not quite. The answer is “${esc(q.right)}”.`} ${esc(q.why)}` : ''}</p>
    ${done ? `<button class="btn primary" type="button" data-quiz="next">${quiz.i + 1 === quiz.qs.length ? 'See my score' : 'Next question'}</button>` : ''}`;
  (done ? el.querySelector('[data-quiz=next]') : el.querySelector('.option'))?.focus();
}
export function quizClick(e) {
  const o = e.target.closest('[data-option]'), act = e.target.closest('[data-quiz]');
  if (o && quiz && quiz.picked === null) { const q = quiz.qs[quiz.i]; quiz.picked = q.options[+o.dataset.option]; if (quiz.picked === q.right) quiz.right++; drawQuiz(); }
  if (act?.dataset.quiz === 'next') { quiz.i++; quiz.picked = null; drawQuiz(); }
  if (act?.dataset.quiz === 'again') startQuiz();
  if (act?.dataset.quiz === 'close') { $('quiz').hidden = true; $('startQuiz').focus(); }
}
export function quizKey(e) {
  if (!quiz || $('quiz').hidden || quiz.picked !== null) return;
  const n = Number(e.key); if (n >= 1 && n <= quiz.qs[quiz.i]?.options.length) $('quiz').querySelector(`[data-option="${n - 1}"]`)?.click();
}

/* ===================== PROGRESS ===================== */
export function renderProgress(app) {
  const sum = store.summary(app.lessons), body = $('progressBody');
  if (!sum.tries && !sum.quizzes.length) {
    body.innerHTML = `<div class="empty big"><div class="empty-hand"></div><h2>Nothing to show yet</h2>
      <p>Your progress is worked out from your practice. Make your first sign in the practice arena and this page fills in.</p>
      <div class="row"><a class="btn primary" href="#/practice">Go to practice</a><a class="btn" href="#/learn">Browse lessons</a></div></div>`;
    hand(body.querySelector('.empty-hand')); return;
  }
  const month = store.daily(30), week = store.daily(7);
  const perDay = new Map(); for (const a of [...sum.attempts, ...sum.quizzes]) { const d = new Date(a.t); d.setHours(0, 0, 0, 0); perDay.set(+d, (perDay.get(+d) ?? 0) + (a.total ?? 1)); }
  const activeMonth = month.filter((d) => d.tries || d.quiz).length, metGoal = week.filter((d) => d.right >= sum.goal).length;
  const weak = sum.byLesson.filter((b) => b.tries >= 3).sort((a, b) => a.right / a.tries - b.right / b.tries).slice(0, 3);
  const earned = ACHIEVEMENTS.map((a) => ({ ...a, on: a.test(sum) }));
  body.innerHTML = `
  <div class="pg-top">
    <div class="pg-ring">${ring(sum.total ? sum.mastered / sum.total : 0, `<b>${sum.mastered}</b><span>mastered</span>`, `${sum.mastered} of ${sum.total} signs mastered`)}<p class="muted small">of ${sum.total} signs</p></div>
    <dl class="pg-stats">
      <div><dt>Accuracy</dt><dd>${sum.accuracy == null ? '–' : pct(sum.accuracy)}</dd><p>${sum.right} correct of ${sum.tries} camera tries</p></div>
      <div><dt>Streak</dt><dd>${plural(sum.streak, 'day')}</dd><p>Best: ${plural(sum.bestStreak, 'day')}</p></div>
      <div><dt>Days practised</dt><dd>${activeMonth} of 30</dd><p>In the last 30 days</p></div>
    </dl>
  </div>
  <section class="panel pg-heat"><h2>Consistency</h2><p class="muted small">The last 12 weeks. Darker days had more practice.</p>${heat(perDay)}</section>
  <section class="panel pg-line"><h2>Accuracy over time</h2><p class="muted small">Share of camera tries read correctly each day, last 30 days.</p>${line(month, { title: (d) => `${new Date(d.day).toLocaleDateString([], { day: 'numeric', month: 'short' })}: ${pct(d.right / d.tries)} of ${d.tries}` })}</section>
  <section class="panel pg-goal"><h2>Weekly goal</h2><p class="muted small">Goal of ${sum.goal} correct signs met on ${metGoal} of the last 7 days.</p>
    ${bars(week, { value: (d) => d.right, label: (d) => new Date(d.day).toLocaleDateString([], { weekday: 'narrow' }), title: (d) => `${new Date(d.day).toLocaleDateString([], { weekday: 'long' })}: ${d.right} correct`, max: sum.goal })}</section>
  <section class="panel pg-lessons"><h2>Signs mastered by lesson</h2>
    <ul class="lesson-bars">${sum.byLesson.map((b) => `<li><a href="#/learn/${b.lesson.id}">${esc(b.lesson.name)}</a><span class="muted">${b.mastered}/${b.lesson.signs.length}</span>${track(b.mastered, b.learning, b.lesson.signs.length, `${b.mastered} of ${b.lesson.signs.length} mastered`)}</li>`).join('')}</ul></section>
  <section class="panel pg-weak"><h2>Needs more practice</h2>
    ${weak.length ? `<ol class="weak">${weak.map((b) => `<li><b>${esc(b.lesson.name)}</b><span>${pct(b.right / b.tries)} of ${b.tries} tries read correctly</span><button class="btn small" type="button" data-lesson-practise="${b.lesson.id}">Practise</button></li>`).join('')}</ol>`
      : '<p class="muted">Once you have tried a few signs in a lesson, the weakest lessons are listed here.</p>'}</section>
  <section class="panel pg-history"><h2>Practice history</h2>
    <table class="results-table"><thead><tr><th scope="col">When</th><th scope="col">Sign</th><th scope="col">Result</th></tr></thead>
    <tbody>${sum.attempts.slice(-12).reverse().map((a) => `<tr><td>${ago(a.t)}</td><td><b>${esc(a.sign)}</b> <span class="muted">· ${KIND[a.kind]}</span></td><td>${a.ok ? '<span class="ok">Read correctly</span>' : a.got ? `Read as ${esc(a.got)}` : 'Not read'}</td></tr>`).join('') || '<tr><td colspan="3" class="muted">No camera practice yet.</td></tr>'}</tbody></table></section>
  <section class="pg-awards"><h2>Achievements</h2><ul class="awards all">${earned.map((a) => `<li class="award${a.on ? ' on' : ''}">${icon('trophy')}<b>${esc(a.name)}</b><span>${esc(a.about)}</span></li>`).join('')}</ul></section>
  <p class="small muted">${signedIn() ? 'Progress is saved to your account.' : 'Progress is kept in this browser only.'} <button class="link" type="button" data-reset>Clear my progress</button></p>`;
}
