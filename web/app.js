import { FilesetResolver, HandLandmarker, PoseLandmarker } from 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0/vision_bundle.mjs';
import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.mjs';
import { Cutter, FEAT, HAND_FEAT, Speller, T, bodySeen, features, handFeatures, isSigning, realHands, sample, softmax, toPoints } from './core.js';
import { sentence } from './sentence.js';

ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
ort.env.wasm.numThreads = 1;
const MODELS = 'https://storage.googleapis.com/mediapipe-models/';
const $ = (id) => document.getElementById(id);
const video = $('video'), overlay = $('overlay'), ctx = overlay.getContext('2d');
let meta, nets, mode = 'words', pose, hands, clock = 0, run = 0, stream = null;

async function load() {
  const files = await FilesetResolver.forVisionTasks('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0/wasm');
  const make = async (Kind, path, extra) => {
    const opts = (delegate) => ({ baseOptions: { modelAssetPath: MODELS + path, delegate }, runningMode: 'VIDEO', ...extra });
    try { return await Kind.createFromOptions(files, opts('GPU')); } catch { return Kind.createFromOptions(files, opts('CPU')); }
  };
  const net = (name) => ort.InferenceSession.create(`model/${name}.onnx`);
  let words, letters, numbers;
  [meta, words, letters, numbers, pose, hands] = await Promise.all([
    fetch('model/meta.json').then((r) => r.json()), net('words'), net('letters'), net('numbers'),
    make(PoseLandmarker, 'pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task', { numPoses: 1 }),
    make(HandLandmarker, 'hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task',
      { numHands: 2, minHandDetectionConfidence: 0.5, minHandPresenceConfidence: 0.5 }),
  ]);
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
  ctx.fillStyle = '#4cc79b';
  const r = overlay.width / 160;
  for (const h of found) for (const p of h) { ctx.beginPath(); ctx.arc(p.x * overlay.width, p.y * overlay.height, r, 0, 7); ctx.fill(); }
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
  $('transcript').textContent = tokens.map((t) => t.w).join(' · ') || '–';
  $('sentence').textContent = tokens.length ? sentence(tokens) : 'Your sentence appears here.';
  $('undo').disabled = $('clear').disabled = $('speak').disabled = !tokens.length;
}
function addWord(w) { tokens.push({ w }); added = true; open = false; render(); }
function replaceWord(w) { if (added) tokens.pop(); addWord(w); }
function addLetter(c) {
  const last = tokens[tokens.length - 1];
  if (open && last?.spelled) last.w += c; else tokens.push({ w: c, spelled: true });
  open = true; added = false; render();
}

function setMatches(top, title, choose) {
  $('topTitle').textContent = title; $('topHelp').hidden = !choose;
  $('top').replaceChildren(...top.map(([w, p]) => {
    const li = document.createElement('li'), d = document.createElement(choose ? 'button' : 'div'), a = document.createElement('span'), b = document.createElement('span'), i = document.createElement('i');
    a.textContent = w; b.textContent = `${Math.round(p * 100)}%`; i.style.width = `${p * 100}%`;
    d.append(a, b, i); li.append(d);
    if (choose) d.onclick = () => { replaceWord(w); $('word').textContent = w; $('detail').textContent = 'You chose this word.'; };
    return li;
  }));
}
function say(word, detail) { $('word').textContent = word; $('detail').textContent = detail; }
function blank(detail = 'The answer and its confidence appear here.') { say('–', detail); setMatches([], 'Best 3 matches', false); added = false; }

/** Show the answer for a finished sign. Nothing is added when the hands were not making a known sign. */
function answer({ none, top }, detail, early) {
  const [w, p] = top[0];
  if (none || p < meta.words.ok) {
    if (early) return;
    if (none || p < 0.2) { blank('That did not look like a sign I know, so nothing was added.'); return; }
    added = false; say('Not sure', 'Choose the right word below, or sign it again.'); setMatches(top, 'It may be one of these', true); return;
  }
  if (early && w !== early) replaceWord(w); else if (!early) { added = false; addWord(w); }
  say(w, `${Math.round(p * 100)}% confident. ${early ? (w === early ? 'Answered early, and the full sign agrees.' : `Corrected from “${early}” after the full sign.`) : detail}`);
  setMatches(top, 'Best 3 matches', true);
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
  if (r.add) { addLetter(r.add); say(r.add, `${Math.round(r.chance * 100)}% confident.`); } else if (r.top) $('detail').textContent = `Reading ${r.top}… hold still.`;
}

async function live(id) {
  const cut = new Cutter(), spell = new Speller(meta[mode].names, ...TYPING[mode]);
  forget();
  let votes = [], early = null, lastGuess = 0, lastTime = -1, dark = false, darkAt = 0;
  while (run === id) {
    await nextFrame();
    if (run !== id || video.readyState < 2 || video.currentTime === lastTime) continue;   // only new camera pictures
    lastTime = video.currentTime;
    const t = performance.now(), k = look();
    if (t - darkAt > 1000) { darkAt = t; dark = tooDark(); }
    if (mode !== 'words') {
      typed(spell.push(t, await readHand(k)));
      if (run !== id) return;
      $('status').textContent = dark ? 'It is very dark. Turn on a light so I can see your hands.' : STATUS[mode];
      continue;
    }
    const { state, done } = cut.push({ t, k });
    $('status').textContent = dark && state !== 'sign' ? 'It is very dark. Turn on a light so I can see your hands.' : STATUS.words[state];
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
      early = votes[0]; added = false; addWord(early);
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
  for (let i = 0; i < n; i++) {
    await seek(Math.min(D - 0.01, (D * (i + 0.5)) / n));
    if (run !== id) return;
    const t = video.currentTime * 1000, k = look();
    body ||= bodySeen(k); hand ||= k[33][2] > 0 || k[54][2] > 0;
    if (mode === 'words') { const { done } = cut.push({ t, k }); if (done) await finish(done); }
    else { const r = spell.push(t, await readHand(k)); typed(r); if (r.add) found++; }
    if (run !== id) return;
    $('status').textContent = `Reading the video… ${Math.round(((i + 1) / n) * 100)}%`;
  }
  if (mode === 'words') { const last = cut.finish(); if (last) await finish(last); }
  if (run !== id) return;
  open = false;
  if (!found) blank(!hand ? 'No hands were found in this video.' : mode === 'words' && !body ? 'I could not see the head and both shoulders in this video.' : 'No sign I know was found in this video.');
  $('status').textContent = 'Done.';
}

function stop() {
  run++;
  stream?.getTracks().forEach((t) => t.stop()); stream = null;
  if (video.src) { URL.revokeObjectURL(video.src); video.removeAttribute('src'); }
  video.srcObject = null; ctx.clearRect(0, 0, overlay.width, overlay.height);
  $('camera').textContent = 'Start camera'; $('view').classList.remove('mirror'); $('status').textContent = '';
  blank(); open = false;
}
const fail = (e) => { stop(); $('hint').hidden = false; $('hint').textContent = e.message; };

$('camera').onclick = async () => {
  if (stream) { stop(); $('hint').hidden = false; $('hint').textContent = 'Camera stopped.'; return; }
  stop(); const id = run;
  try {
    const s = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' } });
    if (run !== id) { s.getTracks().forEach((t) => t.stop()); return; }
    stream = s; video.srcObject = s; await video.play();
    $('camera').textContent = 'Stop camera'; $('view').classList.add('mirror'); $('hint').hidden = true;
    await live(id);
  } catch (e) { if (run === id) fail(e.name === 'NotAllowedError' ? new Error('Camera access was blocked. Allow it in your browser, or upload a video.') : e); }
};
$('file').onchange = async () => {
  const f = $('file').files[0]; if (!f) return;
  $('file').value = ''; stop(); const id = run;
  try {
    video.src = URL.createObjectURL(f);
    await new Promise((ok, bad) => { video.onloadeddata = ok; video.onerror = () => bad(new Error('Your browser cannot open this video. Try an MP4 (H.264) file, such as one recorded on a phone.')); });
    video.onerror = null; $('hint').hidden = true; await analyse(id);
  } catch (e) { if (run === id) fail(e); }
};
$('clear').onclick = () => { tokens.length = 0; added = open = false; render(); };
$('undo').onclick = () => { tokens.pop(); added = open = false; render(); };
$('speak').onclick = () => { speechSynthesis.cancel(); const u = new SpeechSynthesisUtterance($('sentence').textContent); u.lang = 'en-IN'; speechSynthesis.speak(u); };
if (!('speechSynthesis' in window)) $('speak').hidden = true;
for (const b of document.querySelectorAll('input[name=mode]')) b.onchange = () => {
  const on = !!stream; stop(); mode = b.value; $('hint').hidden = false; $('hint').textContent = 'Start your camera or upload a video.';
  if (on) $('camera').click();
};

mode = document.querySelector('input[name=mode]:checked').value;      // browsers may restore the last choice
load().then(() => {
  $('hint').textContent = 'Start your camera or upload a video.';
  $('camera').disabled = $('file').disabled = false; render();
  $('words').textContent = meta.words.names.filter((w) => w !== 'none').join(', ');
  $('count').textContent = meta.words.names.length - 1;
  $('scores').replaceChildren(...meta.scores.map(([name, v]) => {
    const tr = document.createElement('tr'), th = document.createElement('th'), td = document.createElement('td');
    th.scope = 'row'; th.textContent = name; td.textContent = v; tr.append(th, td); return tr;
  }));
}).catch((e) => { console.error(e); $('hint').textContent = 'The model could not load. Check your internet connection and reload the page.'; });
