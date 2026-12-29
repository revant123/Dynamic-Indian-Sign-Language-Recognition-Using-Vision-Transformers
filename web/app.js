import { FilesetResolver, HandLandmarker, PoseLandmarker } from 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0/vision_bundle.mjs';
import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.mjs';
import { FEAT, T, features, isSigning, sample, softmax, toPoints } from './core.js';

ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
ort.env.wasm.numThreads = 1;
const MODELS = 'https://storage.googleapis.com/mediapipe-models/';
const SURE = 0.8, OK = 0.45;             // answer early above SURE; below OK say "not sure"
const $ = (id) => document.getElementById(id);
const video = $('video'), overlay = $('overlay'), ctx = overlay.getContext('2d');
let meta, session, pose, hands, clock = 0, run = 0, stream = null;
const words = [];

async function load() {
  const files = await FilesetResolver.forVisionTasks('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0/wasm');
  const make = async (Kind, path, extra) => {
    const opts = (delegate) => ({ baseOptions: { modelAssetPath: MODELS + path, delegate }, runningMode: 'VIDEO', ...extra });
    try { return await Kind.createFromOptions(files, opts('GPU')); } catch { return Kind.createFromOptions(files, opts('CPU')); }
  };
  [meta, session, pose, hands] = await Promise.all([
    fetch('model/meta.json').then((r) => r.json()),
    ort.InferenceSession.create('model/model.onnx'),
    make(PoseLandmarker, 'pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task', { numPoses: 1 }),
    make(HandLandmarker, 'hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task',
      { numHands: 2, minHandDetectionConfidence: 0.4, minHandPresenceConfidence: 0.4 }),
  ]);
}

/** Body and hand points in the picture now showing. */
function look() {
  clock = Math.max(clock + 1, performance.now());     // MediaPipe needs a clock that only goes forward
  const p = pose.detectForVideo(video, clock).landmarks[0], h = hands.detectForVideo(video, clock).landmarks;
  draw(h);
  return toPoints(p, h, video.videoWidth / video.videoHeight);
}

function draw(found) {
  if (overlay.width !== video.videoWidth) { overlay.width = video.videoWidth; overlay.height = video.videoHeight; }
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  ctx.fillStyle = '#4cc79b';
  const r = overlay.width / 160;
  for (const h of found) for (const p of h) { ctx.beginPath(); ctx.arc(p.x * overlay.width, p.y * overlay.height, r, 0, 7); ctx.fill(); }
}

async function classify(frames) {
  const x = new ort.Tensor('float32', features(sample(frames)), [1, T, FEAT]);
  const { logits } = await session.run({ x });
  const p = softmax(logits.data, meta.temperature);
  return p.map((v, i) => [meta.classes[i], v]).sort((a, b) => b[1] - a[1]).slice(0, 3);
}

function show(top, detail, final) {
  const sure = top[0][1] >= OK;
  $('word').textContent = sure ? top[0][0] : (final ? 'Not sure' : '…');
  $('detail').textContent = sure ? `${Math.round(top[0][1] * 100)}% confident. ${detail}` : (final ? 'Try again with your hands and shoulders clearly in view.' : 'Watching the sign…');
  $('topTitle').textContent = final ? (sure ? 'Best 3 matches' : 'It may be one of these') : 'Best 3 matches so far';
  $('topHelp').hidden = !final;
  $('top').replaceChildren(...top.map(([w, p]) => {
    const li = document.createElement('li'), d = document.createElement(final ? 'button' : 'div'), a = document.createElement('span'), b = document.createElement('span'), i = document.createElement('i');
    a.textContent = w; b.textContent = `${Math.round(p * 100)}%`; i.style.width = `${p * 100}%`;
    d.append(a, b, i); li.append(d);
    if (final) d.onclick = () => { if (added) words.pop(); addWord(w); $('word').textContent = w; $('detail').textContent = 'You chose this word.'; };
    return li;
  }));
}

let added = false;                       // is the last word in the list the answer now on screen?
function addWord(w) { words.push(w); added = true; $('transcript').textContent = words.join(' · '); }
function clearTop() { $('top').replaceChildren(); $('topTitle').textContent = 'Best 3 matches'; $('topHelp').hidden = true; }
const nextFrame = () => new Promise((r) => requestAnimationFrame(r));

/** Live camera: a sign starts when a hand goes up and ends when the hands go down. */
async function live(id) {
  let recent = [], sign = null, lastSeen = 0, lastGuess = 0, votes = [], early = null;
  while (run === id) {
    await nextFrame();
    if (run !== id || video.readyState < 2) continue;
    const t = performance.now(), k = look();
    recent.push({ t, k }); recent = recent.filter((f) => t - f.t < 400);
    if (isSigning(k)) {
      if (!sign) { sign = [...recent]; votes = []; early = null; added = false; lastGuess = t; $('status').textContent = 'Watching your sign…'; } else sign.push({ t, k });
      lastSeen = t;
    } else if (sign) sign.push({ t, k });
    if (!sign) { $('status').textContent = 'Ready. Raise your hands and sign one word.'; continue; }
    const took = t - sign[0].t, over = t - lastSeen > 400 || took > 5000;
    if (over) {
      if (took > 900) {
        const top = await classify(sign), good = top[0][1] >= OK;
        if (run !== id) return;
        if (early && good && top[0][0] !== early) { words.pop(); addWord(top[0][0]); show(top, `Corrected from “${early}” after the full sign.`, true); }
        else if (early) { if (good) show(top, 'Answered early, and the full sign agrees.', true); }
        else { show(top, `Answered after the full sign (${(took / 1000).toFixed(1)} s).`, true); if (good) addWord(top[0][0]); }
      }
      sign = null;
    } else if (took > 700 && t - lastGuess > 150 && !early) {
      lastGuess = t;
      const top = await classify(sign);
      if (run !== id) return;
      votes.push(top[0][1] >= SURE ? top[0][0] : null); votes = votes.slice(-3);
      if (votes.length === 3 && votes[0] && votes.every((v) => v === votes[0])) {
        early = votes[0]; addWord(early); show(top, `Early answer after ${(took / 1000).toFixed(1)} s, before the sign ended.`, false);
      } else show(top, 'Still watching.', false);
    }
  }
}

const seek = (t) => new Promise((ok, bad) => {
  const timer = setTimeout(() => bad(new Error('This video could not be read.')), 8000);
  video.addEventListener('seeked', () => { clearTimeout(timer); ok(); }, { once: true });
  video.currentTime = t;
});

/** Uploaded video: read it evenly, keep the part where hands are raised, and find the earliest steady answer. */
async function analyse(id) {
  const D = video.duration;
  if (!Number.isFinite(D) || D <= 0) throw new Error('This video could not be read.');
  if (D > 20) throw new Error('Please upload a clip of one word, under 20 seconds.');
  const n = Math.min(90, Math.max(24, Math.round(D * 12))), frames = [];
  for (let i = 0; i < n; i++) {
    await seek(Math.min(D - 0.01, (D * (i + 0.5)) / n));
    if (run !== id) return;
    frames.push({ t: video.currentTime * 1000, k: look() });
    $('status').textContent = `Reading the video… ${Math.round(((i + 1) / n) * 100)}%`;
  }
  const up = frames.map((f, i) => (isSigning(f.k) ? i : -1)).filter((i) => i >= 0);
  if (up.length < 3) { $('status').textContent = ''; $('word').textContent = 'No sign found'; $('detail').textContent = 'No raised hands were found. Check that the hands and shoulders are visible.'; clearTop(); return; }
  const a = frames[up[0]].t - 300, b = frames[up[up.length - 1]].t + 300, sign = frames.filter((f) => f.t >= a && f.t <= b);
  const top = await classify(sign);
  let from = null;                       // earliest point from which the answer stays the same and sure
  for (let c = sign.length; c >= 5; c--) {
    const g = await classify(sign.slice(0, c));
    if (g[0][0] !== top[0][0] || g[0][1] < SURE) break;
    from = c;
  }
  if (run !== id) return;
  const pct = from && Math.round((from / sign.length) * 100);
  show(top, from && pct < 100 ? `Sure after seeing only the first ${pct}% of the sign.` : 'Needed the full sign.', true);
  if (top[0][1] >= OK) addWord(top[0][0]);
  $('status').textContent = 'Done.';
}

function stop() {
  run++;
  stream?.getTracks().forEach((t) => t.stop()); stream = null;
  if (video.src) { URL.revokeObjectURL(video.src); video.removeAttribute('src'); }
  video.srcObject = null; ctx.clearRect(0, 0, overlay.width, overlay.height);
  $('camera').textContent = 'Start camera'; $('view').classList.remove('mirror'); $('status').textContent = '';
  $('word').textContent = '–'; $('detail').textContent = 'The answer and its confidence appear here.'; clearTop(); added = false;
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
$('clear').onclick = () => { words.length = 0; added = false; $('transcript').textContent = '–'; };

load().then(() => {
  $('hint').textContent = 'Start your camera or upload a video.';
  $('camera').disabled = $('file').disabled = false;
  $('words').textContent = [...meta.classes].sort((a, b) => a.localeCompare(b)).join(', ');
  $('scores').replaceChildren(...meta.scores.map(([name, v]) => {
    const tr = document.createElement('tr'), th = document.createElement('th'), td = document.createElement('td');
    th.scope = 'row'; th.textContent = name; td.textContent = v; tr.append(th, td); return tr;
  }));
}).catch((e) => { console.error(e); $('hint').textContent = 'The model could not load. Check your internet connection and reload the page.'; });
