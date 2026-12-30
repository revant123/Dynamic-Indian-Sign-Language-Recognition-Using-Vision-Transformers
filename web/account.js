// The first page: signing in opens the rest of the site. Also keeps this browser's progress and the account's the same.
// The server side is api/account.js.
import { hand } from './hand.js';
import * as store from './store.js';

const $ = (id) => document.getElementById(id);
let active = !!store.get('user');        // is there a working session? believed until the server says it ran out
let noAccounts = false;                  // this copy of the site has no accounts, so it is open to everyone
export const signedIn = () => active && !!store.get('user');

async function call(body, extra) {
  let r, data;
  try {
    r = await fetch('/api/account', body && { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), ...extra });
    data = await r.json().catch((e) => { if (r.ok) throw e; });
  } catch { throw new Error('Could not reach the server. Check your internet connection and try again.'); }
  if (!r.ok) throw Object.assign(new Error(data?.error ?? 'Something went wrong on our side. Please try again.'), { status: r.status });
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

/* ---------- the first page, and the account panel inside ---------- */
// The first page is a way in, not a lock: the pages behind it are public files. Each person's progress is protected by the server.
function gate() {
  const inside = noAccounts || signedIn() || store.get('guest'), html = document.documentElement;
  if (inside === html.hasAttribute('data-inside')) return;
  html.toggleAttribute('data-inside', inside);
  if (!inside) { document.dispatchEvent(new CustomEvent('isl:leave')); for (const d of document.querySelectorAll('dialog[open]')) d.close(); }
  scrollTo({ top: 0 });
  $(inside ? 'app' : 'accountName').focus({ preventScroll: true });
}
let isNew = false;
function draw() {
  const user = store.get('user'), on = signedIn();
  gate();
  $('accountOpen').hidden = !on && (noAccounts || !store.get('guest'));
  $('accountOpen').lastElementChild.textContent = on ? user : 'Sign in';
  $('accountOpen').setAttribute('aria-label', on ? `Your account, ${user}` : 'Sign in or create an account');
  $('privacy').textContent = on ? 'Your video stays on this device. Your progress is saved to your account.' : 'Your video and progress stay on this device.';
  $('accountWho').textContent = user ?? '';
  $('accountSaved').textContent = saved ? 'Your progress is saved to your account. Sign in on any device to carry on.' : 'Your latest practice is not saved yet. It will be sent when you are back online.';
  $('accountTitle').textContent = $('accountGo').textContent = isNew ? 'Create account' : 'Sign in';
  $('accountText').textContent = user && !on ? `You were signed out. Sign in as ${user} to keep saving your progress.` : isNew ? 'It is free. Any practice already in this browser is added to your account.' : 'Sign in to open the studio and your progress.';
  if (user && !on && !$('accountName').value) $('accountName').value = user;
  $('accountPassword').autocomplete = isNew ? 'new-password' : 'current-password';
  $('passwordHelp').textContent = isNew ? 'At least 8 characters. Keep it safe: a forgotten password cannot be reset.' : '';
  $('accountSwitch').textContent = isNew ? 'I already have an account' : 'Create a new account';
}
// A guest goes back to the first page to sign in. Their practice so far joins the account.
$('accountOpen').onclick = () => { if (signedIn()) $('account').showModal(); else store.set('guest', false); };
$('accountGuest').onclick = () => store.set('guest', true);
$('accountClose').onclick = $('accountProgress').onclick = () => $('account').close();
$('account').addEventListener('click', (e) => { if (e.target === $('account')) $('account').close(); });
$('accountSwitch').onclick = () => { isNew = !isNew; $('accountError').textContent = ''; draw(); $('accountName').focus(); };
$('accountShow').onchange = () => { $('accountPassword').type = $('accountShow').checked ? 'text' : 'password'; };
$('accountForm').onsubmit = async (e) => {
  e.preventDefault(); $('accountError').textContent = ''; $('accountGo').disabled = true; $('accountGo').textContent = 'Please wait…';
  try {
    const mine = await call({ action: isNew ? 'signup' : 'signin', name: $('accountName').value, password: $('accountPassword').value });
    active = true; store.join(mine);
    $('accountForm').reset(); $('accountPassword').type = 'password'; isNew = false; draw();
  } catch (err) { draw(); $('accountError').textContent = err.message; $('accountName').focus(); } finally { $('accountGo').disabled = false; }
};
$('accountOut').onclick = async () => {
  $('accountOut').disabled = true;
  try {
    document.dispatchEvent(new CustomEvent('isl:leave'));          // ends a running practice, so its result is saved too
    clearTimeout(timer); await send(); await call({ action: 'signout' });
    active = false; store.reset();                                 // the next person at this computer starts clean
  } catch { $('accountSaved').textContent = 'Could not save your latest practice and sign out. Check your internet connection and try again.'; }
  $('accountOut').disabled = false;
};

if (new URLSearchParams(location.search).has('guest')) {        // a shared link such as /?guest#/studio opens the site as a guest
  history.replaceState(null, '', location.pathname + location.hash);
  if (!store.get('user')) store.set('guest', true);
}
hand($('welcomeHand'), { live: true });
draw();
call().then((mine) => {
  if (mine.user) { active = true; store.join(mine); } else { active = false; draw(); }
}).catch((e) => {
  if (e.status === 503 || e.status === 404) { noAccounts = true; active = false; }      // no database, or a plain file server
  else if (store.get('user')) saved = false;                                            // offline for now: keep trying to save
  draw();
});
