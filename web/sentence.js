// Puts recognised signs into a simple English sentence. ISL order is time, subject, object, verb, question word;
// English needs a different order plus "is", "the", "to" and verb endings. Fixed rules, no AI service, works offline.
const set = (s) => new Set(s.split(',').map((w) => w.trim()));
const GREET = set('Hello,Good morning,Good afternoon,Good evening,Good night,Thank you,Please,Yes');
const TIME = set('Yesterday,Today,Tomorrow,Tonight,Monday,Tuesday,Wednesday,Thursday,Saturday,Sunday,Morning,Evening,Night,Noon,Soon,Weekly,Once');
const ASK = set('What,Where,Which,Why');
const PRONOUN = { I: ['I', 'me', 'am'], Myself: ['I', 'me', 'am'], You: ['you', 'you', 'are'], 'You all': ['you all', 'you all', 'are'], Yourself: ['you', 'you', 'are'], He: ['he', 'him', 'is'], She: ['she', 'her', 'is'], It: ['it', 'it', 'is'], We: ['we', 'us', 'are'], They: ['they', 'them', 'are'] };
const OWN = { Your: 'your', His: 'his', Her: 'her', Our: 'our' };
const PEOPLE = set('Actor,Adult,Artist,Aunt,Author,Baby,Boy,Brother,Child,Daughter,Doctor,Editor,Father,Friend,Girl,God,Grandfather,Grandmother,Husband,Judge,Kid,King,Lawyer,Man,Manager,Mother,Neighbor,Newsreader,Official,Plumber,Police,President,Priest,Queen,Secretary,Sister,Son,Student,Teacher,Thief,Uncle,Waiter,Wife,Woman,Younger sister,Family,Team');
const PLACE = set('Airport,Bank,Bathroom,Beach,Campus,Capital,City,Court,Factory,Farm,Garden,House,India,Jail,Kitchen,Library,Market,Office,Restaurant,School,Shop,Temple,Town,University,Zoo,Location,Hill,Sea,Cave');
const ADJ = set('Absent,Alive,Bad,Bald,Beautiful,Better,Black,Blue,Bright,Brown,Careful,Cheap,Cold,Cool,Cute,Dark,Deaf,Dry,Easy,Expensive,Famous,Fast,Fat,Favourite,Fine,Funny,Good,Green,Grey,Happy,Hard,Heavy,Hot,Jealous,Large,Little,Long,Loud,Low,Mean,Narrow,New,Nice,Old,Pink,Poor,Quiet,Ready,Red,Rich,Sad,Same,Short,Shy,Slow,Small,Square,Tall,Thin,Thirsty,Tight,Ugly,Upset,Warm,Weak,Wet,White,Wide,Young,Younger');
const COLOUR = set('Black,Blue,Brown,Green,Grey,Pink,Red,White');
const MASS = set('Water,Tea,Food,Bread,Oil,Salt,Soup,Syrup,Soap,Toothpaste,Medicine,Music,Lunch,Rain,Snow,Fire,Education,Energy,Health,Paint,Work,Baseball,Basketball,Football,Golf,Swim,Pain,Help,Technology,Transport,Waste,Jewellery,Candy,Pizza,Cloth,Anxiety,Fear,Noise,Google,India,Police,Sports,Scissors,Things,Animals,Handcuffs,Gloves,Earrings');
export const VERB = Object.fromEntries('accept:accepted,adopt:adopted,approve:approved,beat:beat,become:became,bite:bit,blow:blew,call:called,catch:caught,change:changed,clarify:clarified,clean:cleaned,close:closed,cook:cooked,cry:cried,dance:danced,drink:drank,eat:ate,enter:entered,feel:felt,find:found,finish:finished,get:got,give:gave,go:went,hang:hung,have:had,help:helped,hit:hit,join:joined,justify:justified,kidnap:kidnapped,knock:knocked,marry:married,open:opened,peel:peeled,plan:planned,regret:regretted,rush:rushed,shoot:shot,sit:sat,stay:stayed,support:supported,swim:swam,touch:touched,travel:travelled,wait:waited,walk:walked,work:worked'.split(',').map((p) => p.split(':')));
const NO_THING = new Set(['cry', 'dance', 'go', 'rush', 'sit', 'stay', 'swim', 'travel', 'wait', 'walk', 'work']);

const low = (w) => (/^(I|India|Google|God|Monday|Tuesday|Wednesday|Thursday|Saturday|Sunday)$/.test(w) ? w : w.toLowerCase());
const third = (v) => (v === 'have' ? 'has' : v === 'go' ? 'goes' : /(s|sh|ch|x|z)$/.test(v) ? `${v}es` : /[^aeiou]y$/.test(v) ? `${v.slice(0, -1)}ies` : `${v}s`);
const a = (w) => (/^(hour)/i.test(w) || (/^[aeiou]/i.test(w) && !/^(uni|one)/i.test(w)) ? 'an' : 'a');
const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);

/** tokens: [{w: 'Mother'}] or [{w: 'RAVI', spelled: true}] or [{w: '5', spelled: true}] -> one or more sentences */
export function sentence(tokens) {
  const out = [], rest = [];
  for (const t of tokens) if (!t.spelled && GREET.has(t.w)) out.push(t.w); else rest.push(t);
  const greet = out.filter((w) => w !== 'Please' && w !== 'Yes'), please = out.includes('Please'), yes = out.includes('Yes');
  const say = [...greet.map((w) => `${w}${w === 'Thank you' ? '.' : '!'}`)];
  if (rest.length) {
    const s = clause(rest);
    say.push(yes ? `Yes, ${/^I\b/.test(s) || s.split(' ')[0] !== cap(s.split(' ')[0].toLowerCase()) ? s : s.charAt(0).toLowerCase() + s.slice(1)}` : s);
    if (please) say[say.length - 1] = say[say.length - 1].replace(/[.?]$/, (m) => `, please${m}`);
  } else { if (yes) say.push('Yes.'); if (please) say.push('Please.'); }
  return say.join(' ');
}

function clause(tokens) {
  const has = (t, s) => !t.spelled && s.has(t.w), isVerb = (t) => !t.spelled && t.w.toLowerCase() in VERB;
  const times = tokens.filter((t) => has(t, TIME)).map((t) => t.w), ask = tokens.find((t) => has(t, ASK))?.w;
  const no = tokens.some((t) => !t.spelled && t.w === 'No');
  let words = tokens.filter((t) => !has(t, TIME) && !has(t, ASK) && !(!t.spelled && t.w === 'No'));
  const past = times.includes('Yesterday'), future = times.some((w) => ['Tomorrow', 'Tonight', 'Soon'].includes(w));
  const when = times.map((w) => (/day$/.test(w) && !/^(Yester|To)/.test(w) ? `on ${w}` : ['Morning', 'Evening'].includes(w) ? `in the ${low(w)}` : ['Night', 'Noon'].includes(w) ? `at ${low(w)}` : low(w))).join(' ').replace(/(yesterday|tomorrow) in the /, '$1 ').replace(/tomorrow at night/, 'tomorrow night').replace(/yesterday at night/, 'last night');

  // the action is the last verb; a second verb before it becomes "to ..."
  const vi = words.findLastIndex(isVerb), verb = vi >= 0 ? words[vi].w.toLowerCase() : null;
  if (vi >= 0) words = words.filter((_, i) => i !== vi);
  // group words into things: [owner] [adjectives, numbers] noun; an adjective may follow its noun
  const things = []; let lead = [], own = null;
  for (const t of words) {
    if (!t.spelled && OWN[t.w]) { own = OWN[t.w]; continue; }
    if (has(t, ADJ) || (t.spelled && /^\d+$/.test(t.w))) { lead.push(t); continue; }
    things.push({ t, own, lead, verb: isVerb(t) }); lead = []; own = null;
  }
  const person = (x) => !x.t.spelled && (x.t.w in PRONOUN || PEOPLE.has(x.t.w)), name = (x) => x.t.spelled;
  const name_ = (w) => w.toLowerCase().split(' ').map(cap).join(' ');
  const text = (x, role) => {
    if (!x.t.spelled && x.t.w in PRONOUN) return PRONOUN[x.t.w][role === 'subject' ? 0 : 1];
    if (name(x)) return name_(x.t.w);
    const n = x.lead.find((l) => l.spelled)?.w, adj = x.lead.filter((l) => !l.spelled).sort((p, q) => COLOUR.has(p.w) - COLOUR.has(q.w)).map((l) => low(l.w)).join(' ');
    const w = low(x.t.w), bare = [adj, w].filter(Boolean).join(' ');
    if (n) return `${x.own ? `${x.own} ` : ''}${n} ${bare}${+n > 1 && !/s$/.test(w) && !MASS.has(x.t.w) ? (w === 'child' ? 'ren' : 's') : ''}`.replace(/(wo)?mans$/, '$1men');
    if (x.own) return `${x.own} ${bare}`;
    if (MASS.has(x.t.w) || (role === 'place' && bare === 'school')) return bare;
    return role === 'subject' || role === 'place' ? `the ${bare}` : `${a(bare)} ${bare}`;
  };
  let si = things.findIndex((x) => person(x) || name(x));
  if (si < 0 && (things.length > 1 || !verb) && things.length) si = 0;
  const subject = si >= 0 ? things.splice(si, 1)[0] : null, S = subject ? text(subject, 'subject') : null;
  const be = subject && !subject.t.spelled && PRONOUN[subject.t.w] ? PRONOUN[subject.t.w][2] : /^\d/.test(S ?? '') && !/^1 /.test(S) ? 'are' : 'is';
  const many = be !== 'is', isNow = past ? (be === 'are' ? 'were' : 'was') : future ? 'will be' : be;
  const not = no ? ' not' : '', tail = when ? ` ${when}` : '';
  const objects = things.map((x) => {
    if (x.verb && verb) return null;
    if (!x.t.spelled && PLACE.has(x.t.w)) return { place: true, s: x.t.w === 'House' && !x.own && !x.lead.length ? 'home' : text(x, 'place') };
    return { place: false, s: text(x, 'object') };
  }).filter(Boolean);
  const feel = lead.map((l) => low(l.w)).join(' and '), end = (s, m = '.') => `${cap(s.replace(/\s+/g, ' ').trim())}${m}`;

  if (verb) {
    const to = (o) => (!o.place ? o.s : verb === 'enter' ? o.s : ['go', 'travel', 'walk', 'rush'].includes(verb) ? (o.s === 'home' ? 'home' : `to ${o.s}`) : o.s === 'home' ? 'at home' : /^(india|the (city|town))/i.test(o.s) ? `in ${o.s}` : `at ${o.s}`);
    const things_ = objects.filter((o) => !o.place).map((o) => (NO_THING.has(verb) ? `with ${o.s}` : o.s)), places = objects.filter((o) => o.place).map(to);
    const obj = [things_.join(' and '), places.join(' '), feel].filter(Boolean).join(' ');
    const helper = past ? 'did' : future ? 'will' : many || !S ? 'do' : 'does';
    if (ask) return end(`${ask} ${helper} ${S ?? 'you'}${not} ${verb} ${obj}${tail}`, '?');
    if (!S) return end(`${no ? 'do not ' : ''}${verb} ${obj}${tail}`);
    if (no) return end(`${S} ${helper} not ${verb} ${obj}${tail}`);
    return end(`${S} ${past ? VERB[verb] : future ? `will ${verb}` : many ? verb : third(verb)} ${obj}${tail}`);
  }
  if (ask) return S ? end(`${ask} ${isNow} ${S}${not} ${[...objects.map((o) => (o.place ? `at ${o.s}` : o.s)), feel].filter(Boolean).join(' ')}${tail}`, '?') : end(`${ask} ${feel}${tail}`, '?');
  const about = [...objects.map((o) => (o.place ? (o.s === 'home' ? 'at home' : `at ${o.s}`) : o.s)), feel].filter(Boolean).join(' and ');
  if (S && about) return end(`${S} ${isNow}${not} ${about}${tail}`);
  if (S) {                                   // a single thing, or "happy mother": no claim beyond the signs themselves
    const l = subject.lead.filter((x) => !x.spelled).map((x) => low(x.w));
    if (l.length && subject.t.w in PRONOUN) return end(`${S} ${isNow}${not} ${l.join(' and ')}${tail}`);
    return end(`${no ? 'no ' : ''}${no ? low(subject.t.w) : S.replace(/^the /, '')}${tail}`);
  }
  return feel || tail ? end(`${no ? 'not ' : ''}${feel}${tail}`) : 'No.';
}
