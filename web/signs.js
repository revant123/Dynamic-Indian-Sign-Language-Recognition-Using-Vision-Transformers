// The reference videos in signs/ and the "Text to sign" planner. The videos are cut from the project's own
// datasets by src/islvit/data/reference_clips.py. plan() has no page code, so tests/test_web.py can run it.
import { VERB } from './sentence.js';

let index = { words: {}, letters: {}, numbers: {} };
/** Resolves once the list of videos is known. Without it the site still works and falls back to YouTube. */
export const signsReady = globalThis.document ? fetch('signs/signs.json').then((r) => (r.ok ? r.json() : index)).then((j) => { index = j; }).catch((e) => console.error(e)) : null;

const SOURCE = { islrtc: 'ISLRTC dictionary', isl_connect: 'ISL-Connect dataset', include: 'INCLUDE dataset', isl_fingerspelling: 'ISH News, from the ISL-Fingerspelling dataset (CC BY-NC 4.0, non-commercial use)' };
/** {src, source, checked} of our own video of a sign, or null. checked: the studio's model reads this video as this sign. */
export function clip(sign, kind) {
  const c = index[kind]?.[sign];
  return c ? { src: `signs/${c.file}`, source: SOURCE[c.from], checked: c.checked } : null;
}

/** Only for signs without a video of ours: search inside ISLRTC's own channel, not all of YouTube. */
export const youtube = (text) => `https://www.youtube.com/@ISLRTC/search?query=${encodeURIComponent(text)}`;

/* ---------- text -> signs ---------- */
// Small English words that ISL leaves out.
const DROP = new Set('a,an,the,is,am,are,was,were,be,been,being,to,of,at,in,on,for,do,does,did,will,would,shall'.split(','));
// Words with the same meaning as a sign we have.
const SAME = Object.fromEntries(Object.entries({
  Hello: 'hi hey', 'Thank you': 'thanks', Mother: 'mom mum mummy mama', Father: 'dad daddy papa', House: 'home', Large: 'big huge', Small: 'tiny',
  I: 'me', We: 'us', He: 'him', They: 'them', It: 'this that its', No: "not don't doesn't didn't isn't aren't wasn't won't", Woman: 'lady women', Man: 'men', Child: 'children',
  'Cell phone': 'phone mobile cellphone smartphone', Photograph: 'photo', Television: 'tv', Aeroplane: 'plane airplane flight', Cycle: 'bicycle', Movie: 'film',
  Doctor: 'dr', Beautiful: 'pretty', Quiet: 'silent', Fast: 'quick quickly', Slow: 'slowly', Shop: 'store', Road: 'street', Colour: 'color', Favourite: 'favorite',
  Grey: 'gray', Neighbor: 'neighbour', Jewellery: 'jewelry', Kid: 'kids', Grandfather: 'grandpa', Grandmother: 'grandma', Autumn: '', Sweater: 'jumper', Sports: 'sport', Things: 'thing', Animals: 'animal',
}).flatMap(([sign, words]) => words.split(' ').filter(Boolean).map((w) => [w, sign])));
const PAST = Object.fromEntries(Object.entries(VERB).map(([now, past]) => [past, now]));
// Look like another word with an ending, but are not.
const WHOLE = new Set(['news', 'goods', 'means', 'meaning', 'being']);

/** Plain forms a word may come from: eating -> eat, stories -> story, stopped -> stop. */
function stems(w) {
  const out = [];
  if (PAST[w]) out.push(PAST[w]);
  if (w === 'has') out.push('have');
  if (WHOLE.has(w)) return out;
  const add = (s) => { if (s.length > 1) out.push(s, `${s}e`); if (s.length > 3 && s.at(-1) === s.at(-2)) out.push(s.slice(0, -1)); };
  if (/ies$/.test(w)) out.push(`${w.slice(0, -3)}y`);
  if (/ied$/.test(w)) out.push(`${w.slice(0, -3)}y`);
  if (/[^s]s$/.test(w) && w.length > 3) out.push(w.slice(0, -1));
  if (/es$/.test(w) && w.length > 4) out.push(w.slice(0, -2));
  if (/ing$/.test(w) && w.length > 4) add(w.slice(0, -3));
  if (/ed$/.test(w) && w.length > 4) add(w.slice(0, -2));
  return out;
}

/**
 * Typed text -> what to show, in the order it was typed:
 *   {type: 'sign', said, signs: [{sign, kind: 'words'}]}        a word with its own sign
 *   {type: 'spell', said, signs: [{sign, kind: 'letters' | 'numbers'}, ...]}   spelled letter by letter
 *   {type: 'drop', said, signs: []}                              not signed in ISL, or cannot be shown
 * words: the signs the site knows, from model/meta.json.
 */
export function plan(text, words) {
  const key = (s) => s.toLowerCase().replace(/-/g, ' ');
  const known = new Map(words.filter((w) => w !== 'none').map((w) => [key(w), w]));
  const said = text.normalize('NFKD').replace(/[\u0300-\u036f]/g, '').replace(/[’‘]/g, "'").split(/[\s\-_/]+/).map((w) => w.replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{N}]+$/gu, '')).filter(Boolean);
  const spell = (w) => {
    const signs = [...w.toUpperCase()].filter((c) => /[A-Z0-9]/.test(c)).map((c) => ({ sign: c, kind: /\d/.test(c) ? 'numbers' : 'letters' }));
    return { type: signs.length ? 'spell' : 'drop', said: w, signs };
  };
  if (said.length === 1 && said[0].length === 1) return [spell(said[0])];          // one letter or number on its own
  const find = (w) => [w, SAME[w], ...stems(w)].filter(Boolean).map((s) => known.get(key(s))).find(Boolean);
  const out = [];
  for (let i = 0; i < said.length;) {
    let n = 3, sign;                                                               // the longest sign first: "good morning" before "good"
    for (; n > 1; n--) { sign = i + n <= said.length && known.get(said.slice(i, i + n).join(' ').toLowerCase()); if (sign) break; }
    const w = said[i].toLowerCase();
    if (!sign) { n = 1; sign = find(w); }
    const words_ = said.slice(i, i + n).join(' ');
    if (sign) out.push({ type: 'sign', said: words_, signs: [{ sign, kind: 'words' }] });
    else if (DROP.has(w)) out.push({ type: 'drop', said: words_, signs: [] });
    else out.push(spell(said[i]));
    i += n;
  }
  return out.some((p) => p.signs.length) ? out : said.map(spell);                  // only small words typed: spell them
}
