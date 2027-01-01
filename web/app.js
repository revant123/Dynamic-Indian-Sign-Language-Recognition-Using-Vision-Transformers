import { FilesetResolver, HandLandmarker, PoseLandmarker } from 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0/vision_bundle.mjs';
import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.mjs';
import { Cutter, FEAT, HAND_FEAT, Speller, T, bodySeen, features, handFeatures, isSigning, realHands, sample, softmax, toPoints } from './core.js';
import { sentence } from './sentence.js';
import { clip, youtube } from './signs.js';

ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
ort.env.wasm.numThreads = 1;
const MODELS = 'https://storage.googleapis.com/mediapipe-models/';
const $ = (id) => document.getElementById(id);
const video = $('video'), overlay = $('overlay'), ctx = overlay.getContext('2d');
const calm = matchMedia('(prefers-reduced-motion: reduce)');
let meta, nets, mode = 'words', pose, hands, clock = 0, run = 0, stream = null;
const emit = (name, detail) => document.dispatchEvent(new CustomEvent(name, { detail }));

/** The word lists load first (small); the models load when the studio is first opened. */
export const metaReady = fetch('model/meta.json').then((r) => r.json());
/** Set by the practice arena: what to show after a correct sign (null ends the run), and how long to wait. */
export const hooks = { next: null, advanceMs: 2200 };

/** A short pop that shows what just changed. */
function pop(el) { if (!calm.matches) el.animate([{ scale: 0.85, opacity: 0.3 }, { scale: 1, opacity: 1 }], { duration: 260, easing: 'cubic-bezier(.2,.8,.2,1)' }); }
function hint(text) { $('hintBox').hidden = !text; $('hint').textContent = text ?? ''; }
function status(text) { if ($('status').textContent !== text) $('status').textContent = text; }

async function load() {
  const files = await FilesetResolver.forVisionTasks('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0/wasm');
  const make = async (Kind, path, extra) => {
    const opts = (delegate) => ({ baseOptions: { modelAssetPath: MODELS + path, delegate }, runningMode: 'VIDEO', ...extra });
    try { return await Kind.createFromOptions(files, opts('GPU')); } catch { return Kind.createFromOptions(files, opts('CPU')); }
  };
  const net = (name) => ort.InferenceSession.create(`model/${name}.onnx`);
  let words, letters, numbers;
  const step = (p) => p.then((v) => { $('loading').value++; return v; });
  [meta, words, letters, numbers, pose, hands] = await Promise.all([
    metaReady, net('words'), net('letters'), net('numbers'),
    make(PoseLandmarker, 'pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task', { numPoses: 1 }),
    make(HandLandmarker, 'hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task',
      { numHands: 2, minHandDetectionConfidence: 0.5, minHandPresenceConfidence: 0.5 }),
  ].map(step));
  nets = { words, letters, numbers };
}

/** Body and hand points in the picture now showing. */
function look() {
  clock = Math.max(clock + 1, performance.now());     // MediaPipe needs a clock that only goes forward
  const p = pose.detectForVideo(video, clock).landmarks[0], h = hands.detectForVideo(video, clock).landmarks;
  draw(h);
  return toPoints(p, h, video.videoWidth / video.videoHeight);
}

/** Show the trackers an empty picture, so they do not carry the last person over into a new video. */
function forget() {
  const empty = Object.assign(document.createElement('canvas'), { width: 64, height: 48 });
  empty.getContext('2d').fillRect(0, 0, 64, 48);
  for (let i = 0; i < 3; i++) { clock = Math.max(clock + 1, performance.now()); pose.detectForVideo(empty, clock); hands.detectForVideo(empty, clock); }
}

function draw(found) {
  if (overlay.width !== video.videoWidth) { overlay.width = video.videoWidth; overlay.height = video.videoHeight; }
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  const w = overlay.width, at = (p) => [p.x * w, p.y * overlay.height];
  ctx.lineWidth = w / 150; ctx.lineCap = 'round'; ctx.strokeStyle = 'rgb(167 139 250 / .95)';
  ctx.shadowColor = 'rgb(139 92 246 / .8)'; ctx.shadowBlur = w / 80;
  for (const h of found) {
    ctx.beginPath(); for (const { start, end } of HandLandmarker.HAND_CONNECTIONS) { ctx.moveTo(...at(h[start])); ctx.lineTo(...at(h[end])); } ctx.stroke();
    ctx.fillStyle = '#f8fafc';
    for (let i = 0; i < 21; i++) { ctx.beginPath(); ctx.arc(...at(h[i]), w / 260, 0, 7); ctx.fill(); }
    ctx.fillStyle = '#22d3ee';
    for (const i of [4, 8, 12, 16, 20]) { ctx.beginPath(); ctx.arc(...at(h[i]), w / 110, 0, 7); ctx.fill(); }
  }
  ctx.shadowBlur = 0;
}

/** Chances for every word, best first. "none" means the hands are not making a sign it knows. */
async function classify(frames) {
  const x = new ort.Tensor('float32', features(sample(frames)), [1, T, FEAT]);
  const p = softmax((await nets.words.run({ x })).logits.data, meta.words.temperature);
  const all = p.map((v, i) => [meta.words.names[i], v]).sort((a, b) => b[1] - a[1]);
  return { none: all[0][0] === 'none', top: all.filter(([w]) => w !== 'none').slice(0, 3) };
}

/** Chances for each letter or number in one picture; null when no hand is seen. */
async function readHand(raw) {
  const k = realHands(raw);
  if (bodySeen(k) && !isSigning(k)) return null;          // hands resting
  if (!(k[33][2] > 0 || k[54][2] > 0)) return null;
  const x = new ort.Tensor('float32', handFeatures(k), [1, HAND_FEAT]);
  return softmax((await nets[mode].run({ x })).logits.data);
}

/* ---------- words so far and the sentence ---------- */
const tokens = [];                       // {w} for a sign, {w, spelled: true} for typed letters or numbers
let added = false;                       // did the answer on screen add the last word?
let open = false;                        // may the next letter join the last spelled word?
function render() {
  $('transcript').replaceChildren(...tokens.map((t, i) => {
    const li = document.createElement('li'), b = document.createElement('button');
    b.textContent = t.w; b.setAttribute('aria-label', `Remove ${t.w}`); b.insertAdjacentHTML('beforeend', '<svg aria-hidden="true"><use href="#i-x"/></svg>');
    b.onclick = () => { tokens.splice(i, 1); added = open = false; render(); ($('transcript').querySelectorAll('button')[Math.min(i, tokens.length - 1)] ?? $('camera')).focus(); };
    li.append(b); return li;
  }));
  $('sentence').textContent = tokens.length ? sentence(tokens) : 'Your sentence appears here.';
  $('sentence').classList.toggle('empty', !tokens.length);
  for (const id of ['undo', 'clear', 'speak', 'copy']) $(id).disabled = !tokens.length;
}
function addWord(w) { if (target) return; tokens.push({ w }); added = true; open = false; render(); pop($('transcript').lastElementChild); }
function replaceWord(w) { if (added) tokens.pop(); addWord(w); }
function addLetter(c) {
  if (target) return;
  const last = tokens[tokens.length - 1];
  if (open && last?.spelled) last.w += c; else tokens.push({ w: c, spelled: true });
  open = true; added = false; render();
}

/* ---------- practice: signs made here are checked against `target` and stay out of the sentence ---------- */
let target = null, won = false, score = 0;
function practise(w) {
  const names = meta[mode].names.filter((n) => n !== 'none' && n !== target);
  target = w ?? names[Math.floor(Math.random() * names.length)]; won = false;
  const b = document.createElement('b'); b.textContent = target;
  $('target').replaceChildren(mode === 'words' ? 'Sign this word:' : mode === 'letters' ? 'Sign this letter:' : 'Sign this number:', b); pop(b);
  $('practiceNote').textContent = stream ? '' : 'Start your camera to try it.'; $('practiceNote').className = 'note';
  $('next').textContent = 'Another one'; $('endPractice').hidden = false;
  const ours = clip(target, mode);                       // our own video if there is one, else a search of ISLRTC's channel
  $('how').hidden = !!ours; $('showSign').hidden = !ours;
  $('how').href = youtube(mode === 'words' ? target : `${mode.slice(0, -1)} ${target}`);
  $('howVideo').hidden = true; $('showSign').textContent = 'Show me the sign';
  if (ours) { $('howVideo').src = ours.src; $('howVideo').setAttribute('aria-label', `${target} in Indian Sign Language`); } else $('howVideo').removeAttribute('src');
  emit('isl:target', { target, kind: mode });
}
function endPractice() {
  target = null; score = 0; $('target').textContent = 'Get a sign to make, and see if it is read correctly.'; $('practiceNote').textContent = ''; $('practiceNote').className = 'note';
  $('next').textContent = 'Start practising'; $('endPractice').hidden = $('how').hidden = $('showSign').hidden = $('howVideo').hidden = true; $('howVideo').pause();
  emit('isl:practice-end');
}
function judge(w, top = []) {
  if (!target || won) return;
  won = w === target;
  emit('isl:attempt', { sign: target, kind: mode, ok: won, got: w ?? null, close: !won && top.some(([t]) => t === target) });
  $('practiceNote').className = won ? 'note right' : 'note';
  $('practiceNote').textContent = won ? `Correct! ${++score} right so far.` : top.some(([t]) => t === target) ? `Close. “${target}” was one of my best 3 guesses. Try again.` : w ? `I read that as “${w}”. Try again.` : 'I could not tell. Try again.';
  if (won) { const was = target; pop($('practiceNote')); setTimeout(() => { if (won && target === was) advance(was); }, hooks.advanceMs); }     // hands-free: the user sits away from the screen
}
/** After a correct sign: the next one from the practice arena's list, a random one, or the end of the run. */
function advance(was) { const n = hooks.next ? hooks.next(was) : undefined; if (n === null) endPractice(); else practise(n); }

function setMatches(top, title, choose) {
  choose &&= !target;
  $('topTitle').textContent = title; $('topTitle').hidden = !top.length; $('topHelp').hidden = !choose;
  $('top').replaceChildren(...top.map(([w, p]) => {
    const li = document.createElement('li'), d = document.createElement(choose ? 'button' : 'div'), a = document.createElement('span'), b = document.createElement('span'), i = document.createElement('i');
    a.textContent = w; b.textContent = `${Math.round(p * 100)}%`; i.style.width = `${p * 100}%`;
    d.append(a, b, i); li.append(d);
    if (choose) d.onclick = () => { replaceWord(w); $('word').textContent = w; $('detail').textContent = 'You chose this word.'; };
    return li;
  }));
}
function say(word, detail) {
  $('word').textContent = word; $('detail').textContent = detail; $('caption').textContent = word === '–' ? '' : word;
  if (word === '–') return;
  pop($('caption')); clearTimeout(say.timer); $('view').dataset.state = 'found'; say.timer = setTimeout(() => { if ($('view').dataset.state === 'found') $('view').dataset.state = 'ready'; }, 900);
}
function blank(detail = 'The answer and its confidence appear here.') { say('–', detail); setMatches([], 'Best 3 matches', false); added = false; gauge(null); }

/** The confidence ring: how sure the model is about this one sign. */
function gauge(p) {
  const g = $('gauge'); if (!g) return;
  g.style.setProperty('--p', p ?? 0);
  g.dataset.level = p == null ? 'none' : p >= (meta?.words.sure ?? 0.7) ? 'sure' : p >= (meta?.words.ok ?? 0.5) ? 'ok' : 'low';
  $('gaugeValue').textContent = p == null ? '–' : `${Math.round(p * 100)}%`;
}

/** Recognition history for this visit only (not saved). */
const KIND = { words: 'Word', letters: 'Letter', numbers: 'Number' };
function log(w, p, how) {
  const li = document.createElement('li'), b = document.createElement('b'), s = document.createElement('span'), m = document.createElement('meter'), time = document.createElement('time');
  b.textContent = w; s.textContent = `${KIND[mode]} · ${how}`; m.min = 0; m.max = 1; m.value = p; m.title = `${Math.round(p * 100)}% confident`;
  time.textContent = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
  li.append(b, s, m, time); $('history').prepend(li);
  while ($('history').children.length > 30) $('history').lastElementChild.remove();
  $('historyEmpty').hidden = true;
  emit('isl:sign', { w, p, kind: mode, how });
}

/** Show the answer for a finished sign. Nothing is added when the hands were not making a known sign. */
function answer({ none, top }, detail, early) {
  const [w, p] = top[0];
  if (none || p < meta.words.ok) {
    if (early) { judge(early); return; }
    if (none || p < 0.2) { blank('That did not look like a sign I know, so nothing was added.'); return; }
    added = false; gauge(p); say('Not sure', target ? 'Sign it again.' : 'Choose the right word below, or sign it again.'); setMatches(top, 'It may be one of these', true); judge(null, top); return;
  }
  if (early && w !== early) replaceWord(w); else if (!early) { added = false; addWord(w); }
  gauge(p); if (!early) log(w, p, 'Full sign'); else if (w !== early) log(w, p, 'Corrected');
  say(w, `${Math.round(p * 100)}% confident. ${early ? (w === early ? 'Answered early, and the full sign agrees.' : `Corrected from “${early}” after the full sign.`) : detail}`);
  setMatches(top, 'Best 3 matches', true); judge(w, top);
}

const nextFrame = () => new Promise((r) => requestAnimationFrame(r));
const dim = Object.assign(document.createElement('canvas'), { width: 16, height: 12 }), dimCtx = dim.getContext('2d', { willReadFrequently: true });
function tooDark() {
  dimCtx.drawImage(video, 0, 0, 16, 12);
  const d = dimCtx.getImageData(0, 0, 16, 12).data; let s = 0;
  for (let i = 0; i < d.length; i += 4) s += d[i] + d[i + 1] + d[i + 2];
  return s / (d.length / 4) / 3 < 35;
}
// [steady for ms, lowest chance, smoothing ms], tuned on real spelling and on videos of people not signing
const TYPING = { words: [0, 1, 1], letters: [200, 0.55, 80], numbers: [300, 0.7, 80] };
const STATUS = {
  words: { body: 'Move back until I can see your head and both shoulders.', idle: 'Ready. Sign one word.', sign: 'Watching your sign…', held: 'Ready for the next word. Move your hands to sign, or lower them.' },
  letters: 'Hold each letter still until it is typed. Lower your hands to end the word.',
  numbers: 'Hold each number still until it is typed. Lower your hands to end the number.',
};

function typed(r) {
  if (r.space) open = false;
  if (r.add) { addLetter(r.add); say(r.add, `${Math.round(r.chance * 100)}% confident.`); gauge(r.chance); log(r.add, r.chance, 'Held still'); judge(r.add); } else if (r.top) $('detail').textContent = `Reading ${r.top}… hold still.`;
}

/** Live ticks for what the camera can see. */
function check(k) {
  const seen = k ? { body: bodySeen(k), hand: k[33][2] > 0 || k[54][2] > 0, light: !dark } : {};
  for (const li of $('checks').children) li.classList.toggle('on', !!seen[li.dataset.check]);
}
let dark = false;

async function live(id) {
  const cut = new Cutter(), spell = new Speller(meta[mode].names, ...TYPING[mode]);
  forget();
  let votes = [], early = null, lastGuess = 0, lastTime = -1, darkAt = 0;
  while (run === id) {
    await nextFrame();
    if (run !== id || video.readyState < 2 || video.currentTime === lastTime) continue;   // only new camera pictures
    lastTime = video.currentTime;
    const t = performance.now(), k = look();
    if (t - darkAt > 1000) { darkAt = t; dark = tooDark(); }
    check(k);
    if (mode !== 'words') {
      typed(spell.push(t, await readHand(k)));
      if (run !== id) return;
      status(dark ? 'It is very dark. Turn on a light so I can see your hands.' : target ? `Sign and hold: ${target}` : STATUS[mode]);
      continue;
    }
    const { state, done } = cut.push({ t, k });
    status(dark && state !== 'sign' ? 'It is very dark. Turn on a light so I can see your hands.' : target && state !== 'body' ? `Sign: ${target}` : STATUS.words[state]);
    if (state === 'sign') { if (!early) $('view').dataset.state = 'sign'; } else if ($('view').dataset.state === 'sign') $('view').dataset.state = 'ready';
    if (done) {
      const r = await classify(done);
      if (run !== id) return;
      answer(r, `Answered after the full sign (${((done[done.length - 1].t - done[0].t) / 1000).toFixed(1)} s).`, early);
    }
    if (state !== 'sign') { votes = []; early = null; continue; }
    const s = cut.sign, took = t - s[0].t;
    if (early || took < 700 || s.length < 8 || t - lastGuess < 120) continue;
    lastGuess = t;
    const r = await classify(s);
    if (run !== id) return;
    votes = [...votes, !r.none && r.top[0][1] >= meta.words.sure ? r.top[0][0] : null].slice(-4);
    if (votes.length === 4 && votes[0] && votes.every((v) => v === votes[0])) {
      early = votes[0]; added = false; addWord(early); gauge(r.top[0][1]); log(early, r.top[0][1], 'Early answer');
      say(early, `${Math.round(r.top[0][1] * 100)}% confident. Early answer after ${(took / 1000).toFixed(1)} s, before the sign ended.`);
      setMatches(r.top, 'Best 3 matches', true);
    }
  }
}

const seek = (t) => new Promise((ok, bad) => {
  const timer = setTimeout(() => bad(new Error('This video could not be read.')), 8000);
  video.addEventListener('seeked', () => { clearTimeout(timer); ok(); }, { once: true });
  video.currentTime = t;
});

/** Uploaded video: read it evenly from start to end, and answer every sign (or letter) found in it. */
async function analyse(id) {
  const D = video.duration;
  if (!Number.isFinite(D) || D <= 0) throw new Error('This video could not be read.');
  if (D > 60) throw new Error('Please upload a video under 1 minute.');
  const n = Math.max(24, Math.round(D * 12)), cut = new Cutter(), spell = new Speller(meta[mode].names, ...TYPING[mode]);
  forget();
  let found = 0, body = false, hand = false;
  const finish = async (frames) => {
    const r = await classify(frames);
    if (run !== id) return;
    let note = 'Answered after the full sign.';
    for (let c = frames.length - 1; c >= 6; c--) {          // earliest point from which the answer stays the same and sure
      const g = await classify(frames.slice(0, c));
      if (run !== id) return;
      if (g.none || g.top[0][0] !== r.top[0][0] || g.top[0][1] < meta.words.sure) break;
      note = `Sure after seeing only the first ${Math.round((c / frames.length) * 100)}% of the sign.`;
    }
    answer(r, note, null); found++;
  };
  $('reading').value = 0; $('reading').hidden = false; status('Reading the video…'); camState('reading');
  for (let i = 0; i < n; i++) {
    await seek(Math.min(D - 0.01, (D * (i + 0.5)) / n));
    if (run !== id) return;
    const t = video.currentTime * 1000, k = look();
    body ||= bodySeen(k); hand ||= k[33][2] > 0 || k[54][2] > 0;
    if (mode === 'words') { const { done } = cut.push({ t, k }); if (done) await finish(done); }
    else { const r = spell.push(t, await readHand(k)); typed(r); if (r.add) found++; }
    if (run !== id) return;
    $('reading').value = (i + 1) / n;
  }
  if (mode === 'words') { const last = cut.finish(); if (last) await finish(last); }
  if (run !== id) return;
  open = false;
  if (!found) blank(!hand ? 'No hands were found in this video.' : mode === 'words' && !body ? 'I could not see the head and both shoulders in this video.' : 'No sign I know was found in this video.');
  $('reading').hidden = true; status('Done.'); camState('off');
}

function stop() {
  run++;
  stream?.getTracks().forEach((t) => t.stop()); stream = null;
  if (video.src) { URL.revokeObjectURL(video.src); video.removeAttribute('src'); }
  video.srcObject = null; ctx.clearRect(0, 0, overlay.width, overlay.height);
  $('camera').lastElementChild.textContent = 'Start camera'; $('view').classList.remove('mirror'); $('view').dataset.state = 'off'; status('');
  $('reading').hidden = $('checks').hidden = true; dark = false; check();
  blank(); open = false; if (loading) camState(nets ? 'off' : 'loading');
}
const CAM = { off: 'Camera off', loading: 'Loading model', live: 'Live', reading: 'Reading video', blocked: 'Camera blocked', error: 'Model not loaded' };
function camState(s) { const c = $('camState'); if (!c) return; c.dataset.state = s; c.lastElementChild.textContent = CAM[s]; emit('isl:camera', { state: s }); }
const fail = (e) => { stop(); hint(e.message); };

$('camera').onclick = async () => {
  if (stream) { stop(); hint('Camera stopped.'); return; }
  stop(); const id = run;
  try {
    const s = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' } });
    if (run !== id) { s.getTracks().forEach((t) => t.stop()); return; }
    stream = s; video.srcObject = s; await video.play();
    $('camera').lastElementChild.textContent = 'Stop camera'; $('view').classList.add('mirror'); $('view').dataset.state = 'ready'; $('checks').hidden = false; hint(null); camState('live');
    if (target) $('practiceNote').textContent = '';
    await live(id);
  } catch (e) { if (run === id) { fail(e.name === 'NotAllowedError' ? new Error('Camera access was blocked. Allow it in your browser, or upload a video.') : e.name === 'NotFoundError' ? new Error('No camera was found. Connect one, or upload a video.') : e); if (e.name === 'NotAllowedError') camState('blocked'); } }
};
async function openVideo(f) {
  if (!f || $('file').disabled) return;
  stop(); const id = run;
  try {
    video.src = URL.createObjectURL(f);
    await new Promise((ok, bad) => { video.onloadeddata = ok; video.onerror = () => bad(new Error('Your browser cannot open this video. Try an MP4 (H.264) file, such as one recorded on a phone.')); });
    video.onerror = null; hint(null); await analyse(id);
  } catch (e) { if (run === id) fail(e); }
}
$('file').onchange = () => { const f = $('file').files[0]; $('file').value = ''; openVideo(f); };
$('view').ondragover = (e) => { e.preventDefault(); $('view').classList.add('drop'); };
$('view').ondragleave = () => $('view').classList.remove('drop');
$('view').ondrop = (e) => { e.preventDefault(); $('view').classList.remove('drop'); openVideo(e.dataTransfer.files[0]); };
$('clear').onclick = () => { tokens.length = 0; added = open = false; render(); };
$('undo').onclick = () => { tokens.pop(); added = open = false; render(); };
$('speak').onclick = () => { speechSynthesis.cancel(); const u = new SpeechSynthesisUtterance($('sentence').textContent); u.lang = 'en-IN'; speechSynthesis.speak(u); };
$('copy').onclick = async () => {
  const label = $('copy').lastElementChild;
  try { await navigator.clipboard.writeText($('sentence').textContent); label.textContent = 'Copied'; } catch { label.textContent = 'Could not copy'; }
  setTimeout(() => { label.textContent = 'Copy'; }, 1500);
};
$('showSign').onclick = () => {
  const v = $('howVideo'); v.hidden = !v.hidden; $('showSign').textContent = v.hidden ? 'Show me the sign' : 'Hide the video';
  if (v.hidden) v.pause(); else v.play().catch(() => {});
};
$('next').onclick = () => practise();
$('endPractice').onclick = () => { endPractice(); $('next').focus(); };
if (!('speechSynthesis' in window)) $('speak').hidden = true;
for (const b of document.querySelectorAll('input[name=mode]')) b.onchange = () => {
  const on = !!stream; stop(); mode = b.value; endPractice(); hint(nets ? START : loading ? 'Loading the model…' : 'Open the studio to load the model.');
  if (on) $('camera').click();
};

const START = 'Start your camera, or drop a video here.';
metaReady.then((m) => { meta ??= m; }).catch(() => {});

let loading = null;
/** Loads MediaPipe and the three models once, the first time the studio is opened. */
export function ensureLoaded() {
  if (loading) return loading;
  camState('loading'); hint('Loading the model…'); $('loading').hidden = false; $('loading').value = 0;
  loading = load().then(() => {
    hint(START); $('loading').hidden = true; camState('off');
    $('camera').disabled = $('file').disabled = $('next').disabled = false; render();
    $('scores').replaceChildren(...meta.scores.map(([name, v]) => {
      const tr = document.createElement('tr'), th = document.createElement('th'), td = document.createElement('td');
      th.scope = 'row'; th.textContent = name; td.textContent = v; tr.append(th, td); return tr;
    }));
    emit('isl:ready');
  }).catch((e) => {
    console.error(e); loading = null; $('loading').hidden = true; camState('error');
    hint('The model could not load. Check your internet connection and open the studio again.');
  });
  return loading;
}

/** Switch between words, letters and numbers, as the buttons above the camera do. */
export function setMode(m) {
  const b = document.querySelector(`input[name=mode][value=${m}]`);
  if (b && !b.checked) { b.checked = true; b.onchange(); }
}
export const currentMode = () => mode;
export const cameraOn = () => !!stream;
/** Stop the camera or a video that is being read, for example when leaving the studio. */
export function stopCamera() { if (stream || video.src) { stop(); hint(nets ? 'Camera stopped.' : null); } }
export { practise, endPractice };
export const practising = () => target;

mode = document.querySelector('input[name=mode]:checked').value;      // browsers may restore the last choice
render();
