// Learning content for the academy. Everything here is grouping and guidance written for this site:
// the sign lists come from model/meta.json, so only signs the model can read are ever shown.
// There are no sign photos or handshape descriptions yet; each sign links to reference videos instead.

const list = (s) => s.split(',').map((w) => w.trim()).filter(Boolean);

/** Lessons in the order a beginner meets them. kind is the recogniser mode that reads the sign. */
export const LESSONS = [
  { id: 'alphabet', name: 'Alphabet', kind: 'letters', level: 1, blurb: 'Fingerspell A to Z, the way names and new words are signed.', signs: list('A,B,C,D,E,F,G,H,I,J,K,L,M,N,O,P,Q,R,S,T,U,V,W,X,Y,Z') },
  { id: 'numbers', name: 'Numbers', kind: 'numbers', level: 1, blurb: 'Zero to nine, for ages, prices, times and phone numbers.', signs: list('0,1,2,3,4,5,6,7,8,9') },
  { id: 'greetings', name: 'Greetings and courtesy', kind: 'words', level: 1, blurb: 'Hello, thank you, please, and the words that open every conversation.', signs: list('Hello,Good morning,Good afternoon,Good evening,Good night,Thank you,Please,Yes,No,Fine,Nice,Help,Wait') },
  { id: 'first', name: 'First 24 words', kind: 'words', level: 1, track: true, blurb: 'The words you will use most in your first conversations.', signs: list('I,You,Yes,No,Please,Thank you,Help,Water,Food,Eat,Drink,Go,House,Mother,Father,Friend,Good,Bad,Happy,Sad,Today,Tomorrow,Where,What') },
  { id: 'questions', name: 'Asking questions', kind: 'words', level: 2, blurb: 'What, where, which and why. In ISL the question word comes at the end.', signs: list('What,Where,Which,Why') },
  { id: 'pronouns', name: 'Me, you and us', kind: 'words', level: 2, blurb: 'Pointing words for people, and the words for whose something is.', signs: list('I,Myself,You,You all,Yourself,He,She,It,We,They,Your,His,Her,Our') },
  { id: 'feelings', name: 'Feelings', kind: 'words', level: 2, blurb: 'Say how you are and ask how someone else feels.', signs: list('Happy,Sad,Upset,Jealous,Shy,Anxiety,Fear,Panic,Pain,Thirsty,Feel,Regret,Funny,Cute,Daydream,Dream') },
  { id: 'people', name: 'People and family', kind: 'words', level: 2, blurb: 'Family members, friends, and the people you meet at work and in town.', signs: list('Mother,Father,Brother,Sister,Younger sister,Son,Daughter,Husband,Wife,Grandfather,Grandmother,Aunt,Uncle,Family,Friend,Baby,Child,Kid,Boy,Girl,Man,Woman,Adult,Neighbor,Teacher,Student,Doctor,Police,Lawyer,Judge,Manager,Secretary,Waiter,Plumber,Actor,Artist,Author,Editor,Newsreader,Official,President,Priest,King,Queen,Thief,God,Team') },
  { id: 'time', name: 'Time and days', kind: 'words', level: 2, blurb: 'Days, seasons and time words. In ISL the time comes first in a sentence.', signs: list('Yesterday,Today,Tomorrow,Tonight,Morning,Noon,Evening,Night,Monday,Tuesday,Wednesday,Thursday,Saturday,Sunday,Day,Hour,Time,Month,Year,Century,Date,Deadline,Before,Next,Soon,Once,Weekly,Season,Spring,Summer,Monsoon,Autumn,Winter,Holiday,Birthday') },
  { id: 'food', name: 'Food and drink', kind: 'words', level: 2, blurb: 'Meals, fruit, vegetables and what is on the table.', signs: list('Water,Tea,Food,Bread,Soup,Lunch,Salt,Oil,Syrup,Biscuit,Candy,Pizza,Samosa,Sandwich,Mango,Papaya,Pineapple,Watermelon,Onion,Potato,Pumpkin,Tomato,Beetroot') },
  { id: 'colours', name: 'Colours', kind: 'words', level: 2, blurb: 'Colour words, which come after the thing they describe.', signs: list('Colour,Black,White,Red,Blue,Green,Brown,Grey,Pink,Rainbow') },
  { id: 'actions', name: 'Actions', kind: 'words', level: 3, blurb: 'Verbs. In ISL the verb usually comes at the end of the sentence.', signs: list('Go,Eat,Drink,Cook,Walk,Sit,Stay,Work,Travel,Swim,Dance,Cry,Call,Open,Close,Clean,Give,Get,Have,Find,Finish,Join,Change,Catch,Touch,Knock,Hit,Beat,Bite,Blow,Hang,Peel,Plan,Rush,Shoot,Enter,Accept,Adopt,Approve,Become,Clarify,Justify,Support,Marry,Kidnap,Breathe,Exercise,Wash face,Wash hands,Cure,Offer') },
  { id: 'places', name: 'Places', kind: 'words', level: 3, blurb: 'Home, school, work and the places around town.', signs: list('House,Kitchen,Bathroom,Garden,School,University,Campus,Library,Office,Factory,Shop,Market,Bank,Restaurant,Temple,Court,Jail,Airport,City,Town,Capital,India,Farm,Zoo,Beach,Sea,Hill,Cave,Location') },
  { id: 'animals', name: 'Animals', kind: 'words', level: 3, blurb: 'Pets, farm animals and the animals of the forest.', signs: list('Animals,Dog,Cat,Cow,Calf,Horse,Donkey,Sheep,Duck,Bird,Owl,Eagle,Fish,Snake,Ant,Spider,Mouse,Squirrel,Monkey,Deer,Fox,Wolf,Bear,Lion,Elephant,Giraffe,Zebra,Tortoise') },
  { id: 'describing', name: 'Describing things', kind: 'words', level: 3, blurb: 'Size, speed, temperature and the words that describe people and things.', signs: list('Big,Large,Small,Little,Tall,Short,Long,Wide,Narrow,Fat,Thin,Heavy,Light,Fast,Slow,Hot,Cold,Warm,Cool,Wet,Dry,Hard,Easy,New,Old,Young,Younger,Good,Bad,Better,Beautiful,Ugly,Rich,Poor,Cheap,Expensive,Loud,Quiet,Bright,Dark,Clean,Careful,Famous,Favourite,Same,Ready,Alive,Absent,Bald,Mean,Deaf,Hearing,Weak,Tight,Low,Square,Few,All,Any,Half,Under,Up,Back,Behind') },
];

export const LEVELS = { 1: 'Starter', 2: 'Core', 3: 'Next step' };

const HELP = {
  letters: 'A fingerspelled letter. Hold the handshape still until it is typed, then lower your hands to end the word.',
  numbers: 'A number handshape. Hold it still in front of you until it is typed.',
  words: 'A word sign. Keep your head, both shoulders and both hands in view, make the sign once, then lower your hands.',
};
export const howTo = (kind) => HELP[kind];

/** Reference videos from ISLRTC and others, found by search: the same link the old practice panel used. */
export function referenceLink(sign, kind) {
  const what = kind === 'words' ? '' : `${kind.slice(0, -1)} `;
  return `https://www.youtube.com/results?search_query=${encodeURIComponent(`Indian Sign Language ISLRTC ${what}${sign}`)}`;
}

/**
 * Builds the lessons from what the model knows. Signs a lesson names that the model cannot read are dropped,
 * and every word not in a lesson goes into "Everyday things".
 */
export function buildLessons(meta) {
  const known = { words: new Set(meta.words.names), letters: new Set(meta.letters.names), numbers: new Set(meta.numbers.names) };
  const taken = new Set();
  const out = LESSONS.map((l) => {
    const signs = [...new Set(l.signs)].filter((s) => known[l.kind].has(s) && s !== 'none' && (l.track || l.kind !== 'words' || !taken.has(s)));
    if (!l.track && l.kind === 'words') signs.forEach((s) => taken.add(s));
    return { ...l, signs };
  });
  const rest = meta.words.names.filter((w) => w !== 'none' && !taken.has(w));
  out.push({ id: 'things', name: 'Everyday things', kind: 'words', level: 3, blurb: 'Objects, clothes, transport, technology and more.', signs: rest });
  return out.filter((l) => l.signs.length);
}

/** The lesson a sign is taught in (tracks such as "First 24 words" are skipped). */
export function lessonOf(lessons, sign, kind) {
  return lessons.find((l) => !l.track && l.kind === kind && l.signs.includes(sign)) ?? null;
}

/** The same five words for everyone on the same day, drawn from the starter and core lessons. */
export function dailySigns(lessons, day = new Date()) {
  const pool = [...new Set(lessons.filter((l) => l.kind === 'words' && l.level <= 2).flatMap((l) => l.signs))].sort();
  let seed = day.getFullYear() * 1000 + Math.floor((day - new Date(day.getFullYear(), 0, 0)) / 864e5);
  const rand = () => { seed = (seed * 1103515245 + 12345) % 2147483648; return seed / 2147483648; };
  const pick = [];
  while (pick.length < 5 && pick.length < pool.length) { const w = pool[Math.floor(rand() * pool.length)]; if (!pick.includes(w)) pick.push(w); }
  return pick;
}

/**
 * ISL sentences in signing order. The English for each is worked out by sentence.js, the same rules the studio uses,
 * so the quiz always agrees with what the studio would write.
 */
export const GLOSSES = [
  'I|School|Go', 'Yesterday|I|Market|Go', 'Mother|Food|Cook', 'I|Tomorrow|Water|Drink', 'You|Deaf', 'He|Doctor',
  'You|Go|Where', 'Bathroom|Where', 'You|Sad|Why', 'I|No|Tea|Drink', 'I|Red|Car|Have', 'Your|Mother|Teacher',
  'Yesterday|I|Upset', 'Yes|I|Happy', 'Today|We|Restaurant|Go', 'She|Student', 'They|Football|Have', 'Tomorrow|Father|Office|Go',
].map((g) => g.split('|'));

/** Achievements earned from the learner's own practice. `test` receives the summary from store.summary(). */
export const ACHIEVEMENTS = [
  { id: 'first', name: 'First sign', about: 'Get your first sign read correctly.', test: (s) => s.right >= 1 },
  { id: 'ten', name: 'Ten right', about: 'Get 10 signs read correctly.', test: (s) => s.right >= 10 },
  { id: 'master5', name: 'Five mastered', about: 'Master 5 signs (3 correct readings each).', test: (s) => s.mastered >= 5 },
  { id: 'streak3', name: 'Three-day streak', about: 'Practise on 3 days in a row.', test: (s) => s.bestStreak >= 3 },
  { id: 'streak7', name: 'Week of practice', about: 'Practise on 7 days in a row.', test: (s) => s.bestStreak >= 7 },
  { id: 'speller', name: 'Speller', about: 'Get 10 different letters read correctly.', test: (s) => s.lettersRight >= 10 },
  { id: 'daily', name: 'Daily done', about: 'Finish a daily challenge.', test: (s) => s.dailyDone >= 1 },
  { id: 'quiz', name: 'Word order', about: 'Answer every question in a sentence quiz correctly.', test: (s) => s.perfectQuiz >= 1 },
  { id: 'master25', name: 'Twenty-five mastered', about: 'Master 25 signs.', test: (s) => s.mastered >= 25 },
];
