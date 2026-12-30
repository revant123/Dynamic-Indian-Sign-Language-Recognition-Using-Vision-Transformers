// Accounts and saved progress. GET: who is signed in, with their progress. POST {action}: signup, signin, signout, save.
// Needs DATABASE_URL (any Postgres). Without it the first page is skipped and the site is open to everyone.
import { createHash, randomBytes, scrypt, timingSafeEqual } from 'node:crypto';
import { promisify } from 'node:util';
import pg from 'pg';

const COOKIE = '__Host-isl', DAYS = 30, KEEP = 5000;        // KEEP matches the limit in store.js
const COST = { N: 2 ** 17, r: 8, p: 1, maxmem: 2 ** 28 };
const derive = promisify(scrypt);
const sha = (s) => createHash('sha256').update(s).digest('hex');
const DUMMY = `${'0'.repeat(32)}:${'0'.repeat(64)}`;        // checked for unknown names, so they take as long as real ones

async function hashPassword(password, salt = randomBytes(16).toString('hex')) {
  return `${salt}:${(await derive(password.normalize('NFKC'), salt, 32, COST)).toString('hex')}`;
}
const samePassword = async (password, saved) => timingSafeEqual(Buffer.from(await hashPassword(password, saved.split(':')[0])), Buffer.from(saved));

class Refused extends Error { constructor(status, message) { super(message); this.status = status; } }
const reply = (body, status = 200, cookie) => Response.json(body, { status, headers: { 'Cache-Control': 'no-store', ...(cookie !== undefined && { 'Set-Cookie': `${COOKIE}=${cookie}; Path=/; HttpOnly; Secure; SameSite=Strict; Max-Age=${cookie ? DAYS * 86400 : 0}` }) } });

let ready;
const setUp = (db) => ready ??= db.query(`
  select pg_advisory_xact_lock(4751);
  create table if not exists users (id bigint generated always as identity primary key, name text unique not null, password text not null,
    settings jsonb not null default '{}', cleared bigint not null default 0, created timestamptz not null default now());
  create table if not exists sessions (token text primary key, user_id bigint not null references users on delete cascade, expires timestamptz not null);
  create table if not exists records (user_id bigint not null references users on delete cascade, kind text not null, t bigint not null, data jsonb not null,
    primary key (user_id, kind, t));
  create table if not exists tries (who text not null, at timestamptz not null default now());
  create index if not exists tries_who on tries (who, at);`).catch((e) => { ready = undefined; throw e; });

/** Count this try, and refuse when there were too many in the last 15 minutes. */
async function limit(db, who, most) {
  await db.query("delete from tries where at < now() - interval '15 minutes'");
  await db.query('insert into tries (who) values ($1)', [who]);
  const { rows } = await db.query("select count(*)::int as n from tries where who = $1 and at > now() - interval '15 minutes'", [who]);
  if (rows[0].n > most) throw new Refused(429, 'Too many tries. Wait 15 minutes, then try again.');
}

const tokenOf = (request) => request.headers.get('cookie')?.match(new RegExp(`(?:^|; )${COOKIE}=([\\w-]+)`))?.[1];
async function userOf(db, request) {
  const { rows } = await db.query('select u.id, u.name from sessions s join users u on u.id = s.user_id where s.token = $1 and s.expires > now()', [sha(tokenOf(request) ?? '')]);
  return rows[0];
}

async function progress(db, user) {
  const { rows: [u] } = await db.query('select settings, cleared::float8 as cleared from users where id = $1', [user.id]);
  const { rows } = await db.query('select kind, t::float8 as t, data from records where user_id = $1 order by t', [user.id]);
  const out = { user: user.name, settings: u.settings, cleared: u.cleared, attempts: [], quizzes: [], challenges: [] };
  for (const r of rows) out[r.kind].push({ t: r.t, ...r.data });
  return out;
}

async function enter(db, body, ip, isNew) {
  const name = String(body.name ?? '').trim().toLowerCase(), password = String(body.password ?? '');
  if (!/^[a-z0-9_.-]{3,20}$/.test(name)) throw new Refused(400, 'Use 3 to 20 letters, numbers, dots, dashes or underscores for the username.');
  if (password.length < 8 || password.length > 200) throw new Refused(400, 'Use at least 8 characters for the password.');
  await limit(db, `ip:${sha(ip)}`, 100);                     // a whole classroom can share one address
  let user;
  if (isNew) {
    const { rows } = await db.query('insert into users (name, password) values ($1, $2) on conflict do nothing returning id, name', [name, await hashPassword(password)]);
    if (!rows[0]) throw new Refused(409, 'That username is taken. Choose another, or sign in.');
    user = rows[0];
  } else {
    await limit(db, `user:${name}`, 10);
    const { rows } = await db.query('select id, name, password from users where name = $1', [name]);
    if (!await samePassword(password, rows[0]?.password ?? DUMMY) || !rows[0]) throw new Refused(401, 'The username or password is wrong.');
    user = rows[0];
    await db.query('delete from tries where who = $1', [`user:${name}`]);
  }
  const token = randomBytes(32).toString('base64url');
  await db.query('delete from sessions where expires < now()');
  await db.query(`insert into sessions values ($1, $2, now() + interval '${DAYS} days')`, [sha(token), user.id]);
  return reply(await progress(db, user), 200, token);
}

/* ---------- what a browser may save: only known fields, in known shapes ---------- */
const text = (v, n) => (typeof v === 'string' && v ? v.slice(0, n) : null);
const count = (v) => (Number.isFinite(v) ? Math.max(0, Math.min(1e5, Math.round(v))) : 0);
const kindOf = (v) => (['words', 'letters', 'numbers'].includes(v) ? v : null);
const SHAPES = {
  attempts: (r) => text(r.sign, 60) && kindOf(r.kind) && { sign: text(r.sign, 60), kind: r.kind, ok: r.ok === true, got: text(r.got, 60), src: text(r.src, 20) },
  quizzes: (r) => ({ right: count(r.right), total: count(r.total) }),
  challenges: (r) => text(r.type, 20) && { type: text(r.type, 20), kind: kindOf(r.kind), right: count(r.right), tries: count(r.tries), skipped: count(r.skipped), total: count(r.total), done: r.done === true },
};
const SETTINGS = { name: (v) => String(v).slice(0, 30), goal: (v) => Math.max(5, Math.min(100, count(v))), lastLesson: (v) => text(v, 60) };

async function save(db, user, body) {
  const now = Date.now(), time = (v) => (Number.isFinite(v) ? Math.max(0, Math.min(now, Math.round(v))) : 0);
  await db.query('begin');
  const { rows: [u] } = await db.query('select settings, cleared::float8 as cleared from users where id = $1 for update', [user.id]);
  const cleared = Math.max(u.cleared, time(body.cleared)), settings = u.settings;
  for (const [k, clean] of Object.entries(SETTINGS)) {        // the newest change wins, whichever device made it
    const s = body.settings?.[k];
    if (s && (!settings[k] || time(s.at) > settings[k].at)) settings[k] = { v: clean(s.v), at: time(s.at) };
  }
  await db.query('update users set settings = $2, cleared = $3 where id = $1', [user.id, settings, cleared]);
  if (cleared > u.cleared) await db.query('delete from records where user_id = $1 and t <= $2', [user.id, cleared]);
  for (const [kind, shape] of Object.entries(SHAPES)) {
    const rows = [];
    for (const r of Array.isArray(body[kind]) ? body[kind].slice(-KEEP) : []) {
      const data = r && Number.isSafeInteger(r.t) && r.t > cleared && r.t < now + 864e5 && shape(r);
      if (data) rows.push({ t: r.t, data });
    }
    if (!rows.length) continue;
    await db.query('insert into records select $1, $2, t, data from jsonb_to_recordset($3) as r(t bigint, data jsonb) on conflict do nothing', [user.id, kind, JSON.stringify(rows)]);
    await db.query('delete from records where user_id = $1 and kind = $2 and t <= (select t from records where user_id = $1 and kind = $2 order by t desc offset $3 limit 1)', [user.id, kind, KEEP]);
  }
  await db.query('commit');
  return reply({ ok: true });
}

async function handle(request, db) {
  if (request.method === 'GET') {
    const user = await userOf(db, request);
    return user ? reply(await progress(db, user)) : reply({ user: null }, 200, '');
  }
  const body = await request.json().catch(() => null);
  if (!body || typeof body !== 'object') throw new Refused(400, 'This request could not be read.');
  if (body.action === 'signup' || body.action === 'signin') return enter(db, body, request.headers.get('x-real-ip') ?? '', body.action === 'signup');
  if (body.action === 'signout') { await db.query('delete from sessions where token = $1', [sha(tokenOf(request) ?? '')]); return reply({ ok: true }, 200, ''); }
  if (body.action !== 'save') throw new Refused(400, 'This request could not be read.');
  const user = await userOf(db, request);
  if (!user || user.name !== body.user) throw new Refused(401, 'Please sign in again.');
  return save(db, user, body);
}

export default {
  async fetch(request) {
    if (!['GET', 'POST'].includes(request.method)) return reply({ error: 'Not allowed.' }, 405);
    if (!process.env.DATABASE_URL) return reply({ error: 'Accounts are not set up on this site yet.' }, 503);
    if (request.method === 'GET' && !tokenOf(request)) return reply({ user: null });       // most visitors: no database needed
    // Browsers cannot send this type from another site without asking first, so other sites cannot act for a user.
    if (request.method === 'POST' && !request.headers.get('content-type')?.startsWith('application/json')) return reply({ error: 'This request could not be read.' }, 415);
    const db = new pg.Client({ connectionString: process.env.DATABASE_URL, connectionTimeoutMillis: 10000 });
    db.on('error', (e) => console.error('database connection', e.message));
    try {
      await db.connect(); await setUp(db);
      return await handle(request, db);
    } catch (e) {
      if (e instanceof Refused) return reply({ error: e.message }, e.status);
      console.error(e);
      return reply({ error: 'Something went wrong on our side. Please try again.' }, 500);
    } finally { await db.end().catch(() => {}); }             // also undoes a half-finished save
  },
};
