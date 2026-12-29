// Signing in, and keeping this browser's progress and the account's the same. The server side is api/account.js.
import * as store from './store.js';

const $ = (id) => document.getElementById(id);
let active = false;                      // is there a working session? a stored user alone may mean it ran out
export const signedIn = () => active && !!store.get('user');

async function call(body, extra) {
  let r, data;
  try {
    r = await fetch('/api/account', body && { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), ...extra });
    data = await r.json();
  } catch { throw new Error('Could not reach the server. Check your internet connection and try again.'); }
  if (!r.ok) throw Object.assign(new Error(data.error), { status: r.status });
  return data;
}

/* ---------- saving ---------- */
let timer = 0, sending = null, saved = true;
/** Save whatever the account does not have yet. */
async function send(extra) {
  await sending?.catch(() => {});
  const body = signedIn() && store.unsent();
  if (!body) return;
  const now = Date.now();
  sending = call({ action: 'save', ...body }, extra);
  try { await sending; if (store.get('user') === body.user) store.markSent(now); saved = true; }
  catch (e) { saved = false; if (e.status === 401) active = false; throw e; }
  finally { sending = null; draw(); }
}
const later = () => { clearTimeout(timer); timer = setTimeout(() => send().catch(() => {}), 1500); };
let known = store.get('user');
document.addEventListener('isl:store', () => {
  if (store.get('user') !== known) { known = store.get('user'); active = !!known; }      // signed in or out, here or in another tab
  draw(); if (signedIn() && store.unsent()) later();
});
addEventListener('online', later);
document.addEventListener('visibilitychange', () => { if (document.hidden) send({ keepalive: true }).catch(() => {}); else later(); });

/* ---------- the panel ---------- */
let isNew = false;
function draw() {
  const user = store.get('user'), on = signedIn();
  $('accountOpen').lastElementChild.textContent = on ? user : 'Sign in';
  $('accountOpen').setAttribute('aria-label', on ? `Your account, ${user}` : 'Sign in');
  $('privacy').textContent = on ? 'Your video stays on this device. Your progress is saved to your account.' : 'Your video and progress stay on this device.';
  $('accountForm').hidden = on; $('accountMine').hidden = !on;
  $('account').setAttribute('aria-labelledby', on ? 'accountWho' : 'accountTitle');
  $('accountWho').textContent = user ?? '';
  $('accountSaved').textContent = saved ? 'Your progress is saved to your account. Sign in on any device to carry on.' : 'Your latest practice is not saved yet. It will be sent when you are back online.';
  $('accountTitle').textContent = $('accountGo').textContent = isNew ? 'Create account' : 'Sign in';
  $('accountText').textContent = user && !on ? `You were signed out. Sign in as ${user} to keep saving your progress.` : 'Keep your progress on every device. Practice already in this browser is added to your account.';
  $('accountPassword').autocomplete = isNew ? 'new-password' : 'current-password';
  $('passwordHelp').textContent = isNew ? 'At least 8 characters. Keep it safe: a forgotten password cannot be reset.' : '';
  $('accountSwitch').textContent = isNew ? 'I already have an account' : 'Create a new account';
}
$('accountOpen').onclick = () => { $('accountError').textContent = ''; draw(); if (!signedIn() && store.get('user')) $('accountName').value = store.get('user'); $('account').showModal(); };
$('accountClose').onclick = $('accountProgress').onclick = () => $('account').close();
$('account').addEventListener('click', (e) => { if (e.target === $('account')) $('account').close(); });
$('accountSwitch').onclick = () => { isNew = !isNew; $('accountError').textContent = ''; draw(); $('accountName').focus(); };
$('accountShow').onchange = () => { $('accountPassword').type = $('accountShow').checked ? 'text' : 'password'; };
$('accountForm').onsubmit = async (e) => {
  e.preventDefault(); $('accountError').textContent = ''; $('accountGo').disabled = true; $('accountGo').textContent = 'Please wait…';
  try {
    const mine = await call({ action: isNew ? 'signup' : 'signin', name: $('accountName').value, password: $('accountPassword').value });
    active = true; store.join(mine);
    $('accountForm').reset(); $('accountPassword').type = 'password'; isNew = false; draw(); $('accountProgress').focus();
  } catch (err) { draw(); $('accountError').textContent = err.message; $('accountName').focus(); } finally { $('accountGo').disabled = false; }
};
$('accountOut').onclick = async () => {
  $('accountOut').disabled = true;
  try {
    clearTimeout(timer); await send(); await call({ action: 'signout' });
    active = false; store.reset(); $('accountName').focus();      // the next person at this computer starts clean
  } catch { $('accountSaved').textContent = 'Could not save your latest practice and sign out. Check your internet connection and try again.'; }
  $('accountOut').disabled = false;
};

call().then((mine) => {
  $('accountOpen').hidden = false;
  if (mine.user) { active = true; store.join(mine); } else draw();
}).catch((e) => {
  if (e.status === 503) return;                                // this copy of the site has no accounts
  $('accountOpen').hidden = false;
  if (store.get('user')) { active = true; saved = false; }     // offline for now: keep trying to save
  draw();
});
