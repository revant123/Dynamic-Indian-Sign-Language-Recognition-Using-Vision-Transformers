// Accounts and saved progress. Needs an empty Postgres: TEST_DATABASE_URL=postgres://... node --test tests/accounts.test.mjs
import assert from 'node:assert/strict';
import { test } from 'node:test';

const url = process.env.TEST_DATABASE_URL, opts = { skip: !url && 'set TEST_DATABASE_URL' };
process.env.DATABASE_URL = url ?? '';
const { default: api } = await import('../web/api/account.js');
const pw = 'correct horse', id = Date.now().toString(36);

function browser() {
  let cookie = '';
  return async (body, headers = {}) => {
    const r = await api.fetch(new Request('https://x.test/api/account', body ? { method: 'POST', body: JSON.stringify(body), headers: { 'content-type': 'application/json', cookie, ...headers } } : { headers: { cookie } }));
    const set = r.headers.get('set-cookie'); if (set) { assert.match(set, /^__Host-isl=.*HttpOnly; Secure; SameSite=Strict/); cookie = set.split(';')[0]; }
    return { status: r.status, ...(await r.json()) };
  };
}
const attempt = (t, x = {}) => ({ t, sign: 'Cow', kind: 'words', ok: true, got: 'Cow', src: 'daily', ...x });

test('sign up, save, and see the same progress on another device', opts, async () => {
  const a = browser(), b = browser(), name = `a_${id}`, t = Date.now() - 1000;
  assert.equal((await a({ action: 'signup', name: name.toUpperCase(), password: pw })).user, name);
  const save = { action: 'save', user: name, attempts: [attempt(t), attempt(t + 1, { ok: false, got: '<b>' }), { t: t + 2, kind: 'x' }, null], quizzes: [{ t, right: 7, total: 8 }], challenges: [], settings: { goal: { v: 25, at: t } } };
  assert.equal((await a(save)).status, 200); assert.equal((await a(save)).status, 200);       // sending twice adds nothing
  const got = await b({ action: 'signin', name, password: pw });
  assert.deepEqual(got.attempts, [attempt(t), attempt(t + 1, { ok: false, got: '<b>' })]);
  assert.deepEqual(got.quizzes, [{ t, right: 7, total: 8 }]); assert.equal(got.settings.goal.v, 25);
  await b({ action: 'save', user: name, settings: { goal: { v: 5, at: t - 50 } } });
  assert.equal((await a()).settings.goal.v, 25);                                             // an older change does not win
  await b({ action: 'save', user: name, cleared: t, attempts: [attempt(t)] });
  assert.deepEqual((await a()).attempts.map((r) => r.t), [t + 1]);                           // cleared records stay cleared
});

test('people cannot reach each other’s progress', opts, async () => {
  const a = browser(), b = browser();
  await a({ action: 'signup', name: `b_${id}`, password: pw }); await b({ action: 'signup', name: `c_${id}`, password: pw });
  await a({ action: 'save', user: `b_${id}`, attempts: [attempt(Date.now() - 5)] });
  assert.equal((await b()).attempts.length, 0);
  assert.equal((await b({ action: 'save', user: `b_${id}`, attempts: [attempt(1)] })).status, 401);
  assert.equal((await browser()({ action: 'save', user: `b_${id}` })).status, 401);
  await a({ action: 'signout' }); assert.equal((await a()).user, null);
});

test('refuses bad names, short and wrong passwords, taken names, other sites, and guessing', opts, async () => {
  const a = browser(), name = `d_${id}`;
  assert.equal((await a({ action: 'signup', name: 'a b', password: pw })).status, 400);
  assert.equal((await a({ action: 'signup', name, password: 'short' })).status, 400);
  assert.equal((await a({ action: 'signup', name, password: pw })).status, 200);
  assert.equal((await a({ action: 'signup', name, password: pw })).status, 409);
  assert.equal((await a({ action: 'signout' }, { 'content-type': 'text/plain' })).status, 415);
  assert.equal((await a({ action: 'signin', name: `no_${id}`, password: pw })).status, 401);
  for (let i = 0; i < 10; i++) assert.equal((await a({ action: 'signin', name, password: 'wrong password' })).status, 401);
  assert.equal((await a({ action: 'signin', name, password: pw })).status, 429);
});
