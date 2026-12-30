// The learner's own progress, kept in this browser (localStorage). account.js copies it to their account when they sign in.
// Every number on the dashboard and progress pages is worked out from these records, so a new learner sees empty states.

const KEY = 'isl-academy-v1';
const MASTER = 3;                          // correct readings that make a sign "mastered"
const DAY = 864e5;

// at: when each setting changed. user: whose progress this is, null without an account. cleared: when progress was last cleared.
// sent: everything up to this time is in the account. guest: using the site without an account.
const blank = () => ({ v: 1, name: '', goal: 10, theme: null, attempts: [], quizzes: [], challenges: [], lastLesson: null, at: {}, user: null, guest: false, cleared: 0, sent: 0 });
const SETTINGS = ['name', 'goal', 'lastLesson'], RECORDS = ['attempts', 'quizzes', 'challenges'];
let state = blank();
function read() { try { state = { ...blank(), ...JSON.parse(localStorage.getItem(KEY) ?? '{}') }; } catch { /* private mode or bad data: start fresh */ } }
read();
// Another tab changed something, perhaps signed out: follow it, so this tab does not write old records back.
addEventListener('storage', (e) => { if (e.key === KEY || e.key === null) { state = blank(); read(); document.dispatchEvent(new CustomEvent('isl:store')); } });

function save() {
  try { localStorage.setItem(KEY, JSON.stringify(state)); } catch { /* storage full or blocked: keep working in memory */ }
  document.dispatchEvent(new CustomEvent('isl:store'));
}

export const get = (k) => state[k];
export function set(k, v) { state[k] = v; state.at[k] = Date.now(); save(); }
/** Clear all progress. With keepAccount, the account is cleared too the next time it is saved. */
export function reset(keepAccount = false) {
  const now = Date.now(), { theme, user, guest } = state;
  state = { ...blank(), theme, guest, ...(keepAccount && { user, cleared: now, at: { name: now, goal: now, lastLesson: now } }) };
  save();
}

/* ---------- account ---------- */
/** What the account does not have yet, or null. */
export function unsent() {
  const { sent } = state, out = { user: state.user, cleared: state.cleared, settings: {} };
  for (const k of RECORDS) out[k] = state[k].filter((r) => r.t > sent);
  for (const k of SETTINGS) if (state.at[k] > sent) out.settings[k] = { v: state[k], at: state.at[k] };
  return state.cleared > sent || Object.keys(out.settings).length || RECORDS.some((k) => out[k].length) ? out : null;
}
/** Everything up to time t is now in the account. */
export function markSent(t) { state.sent = t; try { localStorage.setItem(KEY, JSON.stringify(state)); } catch { /* sent again next time, which is harmless */ } }
/** Join the account's progress with what is in this browser. Another person's leftover progress is dropped, not joined. */
export function join(account) {
  if (state.user && state.user !== account.user) state = { ...blank(), theme: state.theme };
  if (!state.user) state.sent = 0;
  state.user = account.user; state.guest = false;
  state.cleared = Math.max(state.cleared, account.cleared);
  for (const k of RECORDS) {
    const all = new Map([...account[k], ...state[k]].map((r) => [r.t, r]));
    state[k] = [...all.values()].filter((r) => r.t > state.cleared).sort((a, b) => a.t - b.t);
  }
  for (const k of SETTINGS) { const s = account.settings[k]; if (s && s.at >= (state.at[k] ?? 0)) { state[k] = s.v; state.at[k] = s.at; } }
  save();
}

/** One camera attempt at a practice sign. */
export function addAttempt({ sign, kind, ok, got = null, src = 'practice' }) {
  state.attempts.push({ t: Date.now(), sign, kind, ok: !!ok, got, src });
  if (state.attempts.length > 5000) state.attempts.splice(0, state.attempts.length - 5000);
  save();
}
export function addQuiz({ right, total }) { state.quizzes.push({ t: Date.now(), right, total }); save(); }
export function addChallenge(c) { state.challenges.push({ t: Date.now(), ...c }); if (state.challenges.length > 200) state.challenges.shift(); save(); }

export const dayKey = (t) => { const d = new Date(t); return `${d.getFullYear()}-${d.getMonth() + 1}-${d.getDate()}`; };
const startOfDay = (t = Date.now()) => { const d = new Date(t); d.setHours(0, 0, 0, 0); return +d; };

/** Correct and total readings for each sign, keyed "kind:sign". */
export function signStats() {
  const m = new Map();
  for (const a of state.attempts) {
    const k = `${a.kind}:${a.sign}`, s = m.get(k) ?? { tries: 0, right: 0, last: 0 };
    s.tries++; if (a.ok) s.right++; s.last = a.t; m.set(k, s);
  }
  return m;
}
export function statusOf(stats, sign, kind) {
  const s = stats.get(`${kind}:${sign}`);
  return !s ? 'new' : s.right >= MASTER ? 'mastered' : 'learning';
}

/** Days with any practice or quiz, as day keys. */
function activeDays() {
  return new Set([...state.attempts, ...state.quizzes].map((a) => dayKey(a.t)));
}
function streaks() {
  const days = activeDays();
  let best = 0, run = 0;
  const sorted = [...days].map((k) => { const [y, m, d] = k.split('-').map(Number); return +new Date(y, m - 1, d); }).sort((a, b) => a - b);
  sorted.forEach((t, i) => { run = i && Math.round((t - sorted[i - 1]) / DAY) === 1 ? run + 1 : 1; best = Math.max(best, run); });
  let now = 0, t = startOfDay();
  if (!days.has(dayKey(t))) t -= DAY;                 // today not practised yet: yesterday keeps the streak alive
  while (days.has(dayKey(t))) { now++; t -= DAY; }
  return { now, best };
}

/** Counts per day for the last n days, oldest first. */
export function daily(n) {
  const out = [];
  for (let i = n - 1; i >= 0; i--) {
    const from = startOfDay() - i * DAY, to = from + DAY;
    const a = state.attempts.filter((x) => x.t >= from && x.t < to), q = state.quizzes.filter((x) => x.t >= from && x.t < to);
    out.push({ day: from, tries: a.length, right: a.filter((x) => x.ok).length, quiz: q.reduce((s, x) => s + x.total, 0) });
  }
  return out;
}

/** Everything the dashboard, progress page and achievements need. */
export function summary(lessons = []) {
  const stats = signStats(), today = startOfDay();
  const mastered = [...stats.values()].filter((s) => s.right >= MASTER).length;
  const total = lessons.filter((l) => !l.track).reduce((n, l) => n + l.signs.length, 0);
  const { now, best } = streaks();
  const right = state.attempts.filter((a) => a.ok).length;
  const lettersRight = new Set(state.attempts.filter((a) => a.ok && a.kind === 'letters').map((a) => a.sign)).size;
  const byLesson = lessons.map((l) => {
    let m = 0, learning = 0, tries = 0, ok = 0;
    for (const s of l.signs) {
      const st = stats.get(`${l.kind}:${s}`);
      if (!st) continue;
      tries += st.tries; ok += st.right;
      if (st.right >= MASTER) m++; else learning++;
    }
    return { lesson: l, mastered: m, learning, tries, right: ok, share: l.signs.length ? m / l.signs.length : 0 };
  });
  return {
    name: state.name, goal: state.goal, stats, mastered, total, right,
    tries: state.attempts.length, accuracy: state.attempts.length ? right / state.attempts.length : null,
    todayRight: state.attempts.filter((a) => a.t >= today && a.ok).length,
    todayTries: state.attempts.filter((a) => a.t >= today).length,
    streak: now, bestStreak: best, lettersRight, byLesson,
    dailyDone: state.challenges.filter((c) => c.type === 'daily' && c.done).length,
    dailyToday: state.challenges.some((c) => c.type === 'daily' && c.done && c.t >= today),
    perfectQuiz: state.quizzes.filter((q) => q.total && q.right === q.total).length,
    attempts: state.attempts, quizzes: state.quizzes, challenges: state.challenges, lastLesson: state.lastLesson,
    activeDays: activeDays(),
  };
}

export const MASTERED_AT = MASTER;
