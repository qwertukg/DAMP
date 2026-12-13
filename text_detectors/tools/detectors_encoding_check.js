// Сверка страниц detectors-encoding-N.html (кодирование текста детекторами) — её зовёт tests/test_detectors_encoding.py.
// Правила страницы узнаются по её коду: разделитель — граница окна (с версии 21), уровень над словами (22), состав узла (23,
// от базы 20 — без разделителей), узел — кусок текста (24, от базы 20), объединение похожих кусков (25), две памяти (26).
// Эталоны (страница 20, прямой код кусков 25) — в папке reference рядом со страницей (или в папке страницы).
//
//   node tools/detectors_encoding_check.js <страница.html> [книга.txt] [--full]
//
// Что сверяется (каждая проверка — строка отчёта {name, ok, ...}; итог — JSON в stdout):
//   1. Фоновый поток против прямого расчёта «в лоб» (эталон ниже: окна перебором, наборы — строками, без хешей, таблиц и
//      мостов) на малых текстах при k = 1…4: узлы в порядке появления, сколько позиций зажгли каждый, самый узкий слой,
//      стороны; переходы между оставшимися; размер самого крупного нижнего; входы цепочек.
//   2. Быстрый путь против прямого внутри потока: один проход + мост через забытые узлы (k ≤ 2) против двух проходов по
//      тексту — на кусках книги; --full — ещё на всей книге (около минуты).
//   3. Поиск без таблицы: у каждого окна, чей набор остался в памяти, найден точно тот же набор.
//   4. Функции главного потока: набор букв окна, «ближайшее вхождение», граница по месту в строке, бит символа при
//      алфавите больше числа бит, разбор ширин слоёв.
//   5. Слова: у разделителя детекторов нет, окна не заходят за разделитель; верхний узел цепочки C — всё слово, L — его
//      начало до позиции, R — конец от позиции.
//   6. Уровень 2 (над словами): эталон, смена k, поиск.
//   7. Состав узла: части каждого узла — те же, что у разбора «в лоб» (окна по правому краю, части — окна L более узкого
//      слоя); числа состава после чистки; один проход = два прохода.
//   8. Узел — кусок текста (версия 24; разделы 1–3 к ней не относятся): узлы — те же, что у подсчёта кусков «в лоб» (куски
//      длины окон, встреченные не реже k раз), их частоты, части сходятся с куском; поиск находит точно каждое окно, чей
//      кусок в памяти, и не находит точно остальные. У страниц с объединением похожих (25, 26) — без объединения (порог
//      похожести выше 1).
//   9. Объединение похожих (25, 26): поиск повторяет обучение — класс каждого окна L при поиске тот же, что при обучении.
//  10. Две памяти (26): память наборов — та же, что у версии 20 на тех же широких слоях (узлы, переходы, нижний, входы), и
//      ответ наборов при поиске — тот же.
//  11. Куски = прямой код (26): быстрая и компактная память кусков страницы против прямого кода версии 25
//      (reference/chunks-direct.js) при тех же TAU и NEAR — массивы памяти, числа по слоям и отчёта, классы окон обучения,
//      ответы (узлы, близость, число проверок) — побитно; «Авто» и ручные ширины.
// Разделитель — пробельный знак (пробел, перевод строки, табуляция, …); «Авто» — до ширины 2·(самое длинное слово) − 1;
// без разделителей — до длины текста.
'use strict';
const fs = require('fs');

const [pagePath, bookPath] = process.argv.slice(2).filter(a => !a.startsWith('--'));
const FULL = process.argv.includes('--full');
const page = fs.readFileSync(pagePath, 'utf8');
const WORDS = page.includes('sepSym');        // разделитель — граница окна
const LEVEL2 = page.includes('WORD_WIDTHS');  // уровень над словами
const COMP = page.includes('compA');          // состав узла
const PAIRS = page.includes('firstAdj');      // узел — кусок текста
const QUANT = page.includes('function nearest(t,');    // объединение похожих кусков (ближайший узел слоя в потоке)
const COMBO = page.includes('function setsMemory(');   // две памяти: куски и наборы широких окон
const report = [];
// Эталон: reference/<имя> рядом со страницей, иначе в папке страницы.
function referenceFile(name) {
  const path = require('path'), dir = path.dirname(pagePath), inRef = path.join(dir, 'reference', name);
  return fs.existsSync(inRef) ? inRef : path.join(dir, name);
}
const check = (name, ok, extra = {}) => { report.push({ name, ok: !!ok, ...extra }); };

// ---------------------------------------------------------------- код страницы
function functionSource(name) {
  const a = page.indexOf('function ' + name + '(){');
  if (a < 0) throw new Error('нет функции ' + name);
  let d = 0, i = a;
  for (; i < page.length; i++) { if (page[i] === '{') d++; else if (page[i] === '}') { d--; if (d === 0) break; } }
  return page.slice(a, i + 1);
}
// Фоновый поток: свой экземпляр на каждый вызов; send — сообщение и ответы (без progress).
function worker() {
  const box = [], scope = { onmessage: null };
  new Function('postMessage', 'self', 'return (' + functionSource('workerMain').replace(/\bonmessage=/, 'self.onmessage=') + ')')(m => box.push(m), scope)();
  return { send: data => { box.length = 0; scope.onmessage({ data }); return box.filter(m => m.type !== 'progress'); } };
}
// Расчётная часть главного потока: между разделами «хеш и символы» и «фоновый поток» — без страницы.
function mainCore() {
  const a = page.indexOf('// ===================================================================== хеш и символы');
  const b = page.indexOf('// ===================================================================== фоновый поток');
  if (a < 0 || b < 0) throw new Error('не найдены разделы главного потока');
  const glyph = c => ({ ' ': '␣', '\n': '↵', '\r': '␍', '\t': '⇥' })[c] ?? c;
  return new Function('glyph', page.slice(a, b) + `
    return {hash32, symbolBit, symbolOf, symbols, symbolBits, bitSymbols, BITS, setText, countIn, hasIn, boundaryAt,
      parseWidths, automaticWidths, configure, letterSet, windowsAt, nearest,
      wordAt: typeof wordAt === 'undefined' ? null : wordAt, isSep: typeof isSep === 'undefined' ? null : isSep,
      get text() { return text; }, get n() { return n; }, get offsets() { return offsets; }, get ranges() { return ranges; },
      get widths() { return widths; }, get maxWord() { return typeof maxWord === 'undefined' ? 0 : maxWord; }};`)(glyph);
}

// ---------------------------------------------------------------- тексты
const normalise = v => String(v).toLowerCase().replace(/\s+/g, ' ');
const PANGRAMS = page.match(/aria-label="Текст">([^<]*)<\/textarea>/)[1];
const texts = [
  ['панграммы', PANGRAMS],
  ['повторы', 'абабаб ааа бб а аб ба абаб баба ' + 'ааааа ' + 'абвгд'.repeat(7) + ' дгвба аб'],
  ['короткий', 'кот'],
  ['одна буква', 'ааааааааа'],
  ['разделители', 'кот  и\tток\nдом\n\nмама мыла раму '],
];
let book = null;
if (bookPath && fs.existsSync(bookPath)) book = normalise(fs.readFileSync(bookPath, 'utf8'));
if (book) texts.push(['книга, 1500 символов', book.slice(200000, 201500)]);

// Символы и слои — как на странице (номер символа — по первому появлению; «Авто»: 1, 3, 5, 9, …, пока центральное окно
// с любой буквы не накроет самое длинное слово — до ширины 2·длина − 1).
const SEP = /^\s$/u;
function encode(value) {
  const chars = Array.from(value), symbols = [], index = new Map();
  const text = Int32Array.from(chars, c => { if (!index.has(c)) { index.set(c, symbols.length); symbols.push(c); } return index.get(c); });
  const sep = symbols.map(c => WORDS && SEP.test(c));
  let maxWord = 0;
  for (let i = 0, run = 0; i < text.length; i++) { run = sep[text[i]] ? 0 : run + 1; maxWord = Math.max(maxWord, run); }
  const widths = [1], limit = WORDS ? 2 * maxWord - 1 : text.length;  // C с любой буквы накрывает слово (текст)
  for (let s = 2; widths.at(-1) < limit; s *= 2) widths.push(s + 1);
  const ranges = [];
  for (const side of ['L', 'C', 'R']) for (const w of widths) ranges.push(side === 'L' ? [-w, 0] : side === 'R' ? [0, w] : [-(w - 1) / 2, (w - 1) / 2]);
  return { text, symbols, ranges, L: widths.length, sep };
}

// ---------------------------------------------------------------- эталон «в лоб»
// Окна каждой позиции по сторонам, слои снизу вверх; окно не заходит за разделитель (у разделителя окон нет) и край
// текста; окно, совпавшее с нижним, — не детектор. Узел — набор букв (строка номеров), номера узлов — по первому появлению
// в том же порядке обхода, что у потока.
function reference({ text, ranges, L, sep }, k) {
  const n = text.length, ids = new Map(), keys = [], used = [], level = [], sides = [], size = [];
  const chains = [];  // [сторона, [узлы]] на каждую позицию и сторону
  const words = [];   // уровень 2: узел-слово (верх цепочки C) на первой букве каждого слова
  for (let i = 0; i < n; i++) {
    if (sep[text[i]]) continue;
    let ws = i, we = i + 1;
    if (WORDS) { while (ws > 0 && !sep[text[ws - 1]]) ws--; while (we < n && !sep[text[we]]) we++; } else { ws = 0; we = n; }
    const seen = new Set();
    for (let side = 0; side < 3; side++) {
      const chain = [];
      let ps = -1, pe = -1;
      for (let lv = 0; lv < L; lv++) {
        const [l, r] = ranges[side * L + lv], s = Math.max(ws, i + l), e = Math.min(we, i + r + 1);
        if (s === ps && e === pe) continue;
        ps = s; pe = e;
        const set = [...new Set(text.slice(s, e))].sort((a, b) => a - b), key = set.join(',');
        let id = ids.get(key);
        if (id === undefined) { id = keys.length; ids.set(key, id); keys.push(key); used.push(0); level.push(lv); sides.push(0); size.push(set.length); }
        if (lv < level[id]) level[id] = lv;
        sides[id] |= 1 << side;
        if (!seen.has(id)) { seen.add(id); used[id]++; }
        chain.push(id);
      }
      chains.push(chain);
      if (side === 1 && i === ws) words.push(chain.at(-1));
    }
  }
  const kept = id => used[id] >= k, transitions = new Set(), lowerSize = new Map(), entries = new Set();
  for (const chain of chains) {
    let last = -1;
    for (const id of chain) {
      if (!kept(id) || id === last) continue;
      if (last >= 0) { transitions.add(id + ',' + last); lowerSize.set(id, Math.max(lowerSize.get(id) ?? -1, size[last])); }
      else entries.add(id);
      last = id;
    }
  }
  return { keys, used, level, sides, size, transitions, lowerSize, entries, kept, words };
}

// Уровень 2 «в лоб»: символы — узлы-слова по порядку текста, окна L / C / R шириной 1, 3, 5, 9 слов (только края текста);
// узел — набор узлов-слов; нижний — самый крупный, при равном размере — первый встреченный.
const WORD_WIDTHS = [1, 3, 5, 9];
const wordRange = (side, w) => side === 0 ? [-w, 0] : side === 2 ? [0, w] : [-(w - 1) / 2, (w - 1) / 2];
function windowSets2(seq, j) {
  const out = [];
  for (let side = 0; side < 3; side++) {
    const chain = [];
    let ps = -1, pe = -1;
    WORD_WIDTHS.forEach((w, lv) => {
      const [l, r] = wordRange(side, w), s = Math.max(0, j + l), e = Math.min(seq.length, j + r + 1);
      if (s === ps && e === pe) return;
      ps = s; pe = e;
      chain.push({ lv, s, e, key: [...new Set(seq.slice(s, e))].sort((a, b) => a - b).join(',') });
    });
    out.push(chain);
  }
  return out;
}
function reference2(words, k) {
  const ids = new Map(), keys = [], used = [], level = [], size = [], chains = [];
  for (let j = 0; j < words.length; j++) {
    const seen = new Set();
    for (const chain of windowSets2(words, j)) {
      const list = [];
      for (const { lv, key } of chain) {
        let id = ids.get(key);
        if (id === undefined) { id = keys.length; ids.set(key, id); keys.push(key); used.push(0); level.push(lv); size.push(key.split(',').length); }
        if (lv < level[id]) level[id] = lv;
        if (!seen.has(id)) { seen.add(id); used[id]++; }
        list.push(id);
      }
      chains.push(list);
    }
  }
  const kept = id => used[id] >= k, transitions = new Set(), lower = new Map(), entries = new Set();
  for (const chain of chains) {
    let last = -1;
    for (const id of chain) {
      if (!kept(id) || id === last) continue;
      if (last >= 0) { transitions.add(id + ',' + last); if (!lower.has(id) || size[last] > size[lower.get(id)]) lower.set(id, last); }
      else entries.add(id);
      last = id;
    }
  }
  return { keys, ids, used, level, transitions, lower, entries, kept };
}
function memory2(dump) {
  const transitions = new Set();
  for (let e = 0; e < dump.kept2.length; e += 2) transitions.add(dump.kept2[e] + ',' + dump.kept2[e + 1]);
  const lower = new Map();
  for (let x = 0; x < dump.N2; x++) if (dump.used2[x] >= dump.k && dump.lower2[x] >= 0) lower.set(x, dump.lower2[x]);
  return { keys: dump.sets2.map(a => a.join(',')), transitions, lower, entries: new Set(dump.entries2) };
}
function problems2(dump, ref) {
  const mem = memory2(dump), problems = [];
  if (!sameArray(mem.keys, ref.keys)) problems.push('уровень 2: узлы');
  if (!sameArray(Array.from(dump.used2), ref.used)) problems.push('уровень 2: позиции узлов');
  if (!sameArray(Array.from(dump.level2), ref.level)) problems.push('уровень 2: слои узлов');
  if (!sameSet(mem.transitions, ref.transitions)) problems.push('уровень 2: переходы');
  if (!sameMap(mem.lower, ref.lower)) problems.push('уровень 2: нижний');
  if (!sameSet(mem.entries, ref.entries)) problems.push('уровень 2: входы');
  return problems;
}

// Состав «в лоб» (версия 23): окна по правому краю j — L всех слоёв, затем C (центр j − h), в конце — хвосты [s, n)
// (окна у конца текста) с самого короткого; у первого окна узла (набор из 2+ букв) — части: окна L самого широкого слоя
// короче окна (начинающееся в s и кончающееся в e − 1, между ними — через длину слоя), окно короче любого L — буквы.
function compOf({ text, ranges, L }, ref) {
  const n = text.length, idOf = new Map(ref.keys.map((key, id) => [key, id]));
  const setKey = (s, e) => [...new Set(text.slice(s, e))].sort((a, b) => a - b).join(',');
  const sizeL = Array.from({ length: L }, (_, u) => ranges[u][1] - ranges[u][0] + 1), comp = new Map();
  function settle(s, e) {
    const X = idOf.get(setKey(s, e));
    if (X === undefined || ref.size[X] < 2 || comp.has(X)) return;
    let u = -1;
    for (let x = 0; x < L && sizeL[x] < e - s; x++) u = x;
    const parts = [], put = id => { if (!parts.includes(id)) parts.push(id); };
    if (u < 0) for (let p = s; p < e; p++) put(idOf.get(String(text[p])));
    else for (let p = s + sizeL[u] - 1; ; p = Math.min(p + sizeL[u], e - 1)) { put(idOf.get(setKey(p - sizeL[u] + 1, p + 1))); if (p >= e - 1) break; }
    comp.set(X, parts);
  }
  for (let j = 0; j < n; j++) {
    for (let lv = 0; lv < L; lv++) settle(Math.max(0, j + ranges[lv][0]), j + 1);
    for (let lv = 0; lv < L; lv++) { const h = ranges[L + lv][1], c = j - h; if (h > 0 && c >= 0) settle(Math.max(0, c - h), j + 1); }
  }
  let last = '';
  for (let s = n - 1; s >= Math.max(0, n - 1 - ranges[3 * L - 1][1]); s--) { const key = setKey(s, n); if (key !== last) { last = key; settle(s, n); } }
  return comp;
}
// Числа состава после чистки «в лоб»: забытая часть раскрывается своим составом до оставшихся узлов или букв.
function compStats(comp, ref, k) {
  const kept = id => ref.used[id] >= k, letters = id => ref.keys[id].split(',').map(Number);
  const out = { partNodes: 0, partLetters: 0, partsDirect: 0, partsDeeper: 0, partsMissing: 0 };
  ref.keys.forEach((_, x) => {
    if (!kept(x)) return;
    if (ref.size[x] === 1) { out.partLetters++; return; }
    if (!comp.has(x)) { out.partsMissing++; out.partLetters += ref.size[x]; return; }
    const nodes = new Set(), chars = new Set();
    let deeper = false;
    const open = y => {
      if (kept(y)) { nodes.add(y); return; }
      deeper = true;
      if (ref.size[y] === 1 || !comp.has(y)) { for (const c of letters(y)) chars.add(c); return; }
      comp.get(y).forEach(open);
    };
    comp.get(x).forEach(open);
    out.partNodes += nodes.size; out.partLetters += chars.size;
    if (deeper) out.partsDeeper++; else out.partsDirect++;
  });
  return out;
}
function sameComp(dump, comp) {
  const rest = new Map(dump.compRest);
  for (let x = 0; x < dump.N; x++) {
    const mine = dump.compA[x] < 0 ? null : [dump.compA[x], dump.compB[x], ...(rest.get(x) || [])], theirs = comp.get(x) || null;
    if (JSON.stringify(mine) !== JSON.stringify(theirs)) return false;
  }
  return true;
}

// ---------------------------------------------------------------- память потока в том же виде
function memoryOf(dump) {
  const keys = [];
  for (let id = 0; id < dump.N; id++) {
    const letters = [];
    for (let w = 0; w < dump.W; w++) { let m = dump.masks[id * dump.W + w]; while (m) { const t = m & -m; m ^= t; letters.push(w * 32 + 31 - Math.clz32(t)); } }
    keys.push(letters.join(','));
  }
  const transitions = new Set();
  for (let e = 0; e < dump.kept.length; e += 2) transitions.add(dump.kept[e] + ',' + dump.kept[e + 1]);
  const lowerSize = new Map();
  for (let id = 0; id < dump.N; id++) if (dump.used[id] >= dump.k && dump.lowerOf[id] >= 0) lowerSize.set(id, dump.size[dump.lowerOf[id]]);
  const entries = new Set(dump.entries.flat());
  return { keys, transitions, lowerSize, entries };
}
const sameArray = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);
const sameSet = (a, b) => a.size === b.size && [...a].every(x => b.has(x));
const sameMap = (a, b) => a.size === b.size && [...a].every(([key, v]) => b.get(key) === v);

function build(enc, k, twoPasses = false) {
  const w = worker();
  const built = w.send({ type: 'build', version: 1, k, text: enc.text.slice(), symbols: enc.symbols, ranges: enc.ranges, twoPasses })[0];
  const dump = w.send({ type: 'dump' })[0];
  return { w, built, dump };
}

// ---------------------------------------------------------------- 1. поток против эталона
for (const [name, value] of PAIRS ? [] : texts) {
  const enc = encode(value);
  for (const k of [1, 2, 3, 4]) {
    const ref = reference(enc, k);
    for (const twoPasses of k <= 2 ? [false, true] : [true]) {
      const { built, dump } = build(enc, k, twoPasses), mem = memoryOf(dump);
      const refLower = new Map([...ref.lowerSize]), refEntries = ref.entries;
      const problems = [];
      if (!sameArray(mem.keys, ref.keys)) problems.push('узлы');
      if (!sameArray(Array.from(dump.used), ref.used)) problems.push('позиции узлов');
      if (!sameArray(Array.from(dump.level), ref.level)) problems.push('слои узлов');
      if (!sameArray(Array.from(dump.sides), ref.sides)) problems.push('стороны узлов');
      if (!sameSet(mem.transitions, ref.transitions)) problems.push('переходы');
      if (!sameMap(mem.lowerSize, refLower)) problems.push('крупнейший нижний');
      if (!sameSet(mem.entries, refEntries)) problems.push('входы');
      const nodes = ref.keys.filter((_, id) => ref.kept(id)).length;
      if (built.nodes !== nodes || built.transitions !== ref.transitions.size) problems.push('числа отчёта');
      const extra = {};
      if (LEVEL2) {
        if (!sameArray(dump.words, ref.words)) problems.push('последовательность слов');
        const ref2 = reference2(ref.words, k);
        problems.push(...problems2(dump, ref2));
        const nodes2 = ref2.keys.filter((_, id) => ref2.kept(id)).length;
        if (built.words.count !== ref.words.length || built.words.nodes !== nodes2 || built.words.transitions !== ref2.transitions.size) problems.push('уровень 2: числа отчёта');
        Object.assign(extra, { words: ref.words.length, nodes2, transitions2: ref2.transitions.size });
      }
      if (COMP) {
        const comp = compOf(enc, ref), stats = compStats(comp, ref, k);
        if (!sameComp(dump, comp)) problems.push('состав узлов');
        if (built.anomalies !== 0) problems.push('состав не записан у ' + built.anomalies + ' окон');
        for (const f of ['partNodes', 'partLetters', 'partsDirect', 'partsDeeper', 'partsMissing']) if (built[f] !== stats[f]) problems.push('состав: ' + f);
        Object.assign(extra, stats);
      }
      check(`эталон: ${name}, k=${k}, ${twoPasses ? 'два прохода' : 'один проход + мост'}`, !problems.length,
        { problems, nodes, transitions: ref.transitions.size, ...extra });
    }
  }
}

// ---------------------------------------------------------------- 2. один проход + мост против двух проходов
const pieces = [];
if (book) { pieces.push(['книга, 20 000 символов', book.slice(300000, 320000)], ['книга, 200 000 символов', book.slice(500000, 700000)]); if (FULL) pieces.push(['вся книга', book]); }
else pieces.push(['панграммы ×30', (PANGRAMS + ' ').repeat(30)]);
for (const [name, value] of PAIRS ? [] : pieces) {
  const enc = encode(value);
  for (const k of [1, 2]) {
    const one = build(enc, k, false), two = build(enc, k, true);
    const a = memoryOf(one.dump), b = memoryOf(two.dump), problems = [];
    if (!sameArray(a.keys, b.keys)) problems.push('узлы');
    if (!sameArray(Array.from(one.dump.used), Array.from(two.dump.used))) problems.push('позиции узлов');
    if (!sameSet(a.transitions, b.transitions)) problems.push('переходы');
    if (!sameMap(a.lowerSize, b.lowerSize)) problems.push('крупнейший нижний');
    if (!sameSet(a.entries, b.entries)) problems.push('входы');
    for (const f of ['nodes', 'letters', 'links', 'transitions', 'entries']) if (one.built[f] !== two.built[f]) problems.push('отчёт: ' + f);
    if (LEVEL2) {
      if (!sameArray(one.dump.words, two.dump.words)) problems.push('последовательность слов');
      if (JSON.stringify(one.built.words) !== JSON.stringify(two.built.words)) problems.push('уровень 2: отчёт');
      const a2 = memory2(one.dump), b2 = memory2(two.dump);
      if (!sameArray(a2.keys, b2.keys) || !sameSet(a2.transitions, b2.transitions) || !sameMap(a2.lower, b2.lower) || !sameSet(a2.entries, b2.entries)) problems.push('уровень 2: память');
    }
    if (COMP) {
      if (!sameArray(Array.from(one.dump.compA), Array.from(two.dump.compA)) || !sameArray(Array.from(one.dump.compB), Array.from(two.dump.compB))
        || JSON.stringify(one.dump.compRest) !== JSON.stringify(two.dump.compRest)) problems.push('состав');
      for (const f of ['partNodes', 'partLetters', 'partsDirect', 'partsDeeper', 'anomalies']) if (one.built[f] !== two.built[f]) problems.push('состав: ' + f);
    }
    check(`один проход + мост = два прохода: ${name}, k=${k}`, !problems.length, { problems, nodes: one.built.nodes, transitions: one.built.transitions,
      ...(LEVEL2 ? { nodes2: one.built.words.nodes } : {}), ...(COMP ? { partNodes: one.built.partNodes, anomalies: one.built.anomalies } : {}) });
  }
  // Смена порога без обучения (чистка k = 2 → 1) = обучение сразу с k = 1 — на обоих уровнях.
  const fresh = build(enc, 1, false), moved = build(enc, 2, false);
  const re = moved.w.send({ type: 'prune', version: 2, k: 1 })[0], again = moved.w.send({ type: 'dump' })[0];
  const p = [];
  for (const f of ['nodes', 'letters', 'links', 'transitions', 'entries']) if (re[f] !== fresh.built[f]) p.push('отчёт: ' + f);
  if (LEVEL2) {
    if (JSON.stringify(re.words) !== JSON.stringify(fresh.built.words)) p.push('уровень 2: отчёт');
    const f2 = memory2(fresh.dump), m2 = memory2(again);
    if (!sameSet(f2.transitions, m2.transitions) || !sameMap(f2.lower, m2.lower) || !sameSet(f2.entries, m2.entries)) p.push('уровень 2: память');
  }
  if (COMP) for (const f of ['partNodes', 'partLetters', 'partsDirect', 'partsDeeper']) if (re[f] !== fresh.built[f]) p.push('состав: ' + f);
  check(`смена порога k = 2 → 1 = обучение с k = 1: ${name}`, !p.length, { problems: p });
}

// ---------------------------------------------------------------- 3. поиск без таблицы
// У каждой проверки — свой экземпляр расчётной части главного потока: её алфавит растёт от текста к тексту.
function searchCheck(name, value, k, places) {
  const core = mainCore(), enc = encode(value), { w, dump } = build(enc, k);
  core.setText(value);
  core.configure(core.automaticWidths(WORDS ? 2 * core.maxWord - 1 : core.n));
  // Номера символов главного потока и потока должны совпасть: оба — по первому появлению в этом же тексте.
  const symbolsMatch = core.symbols.slice(0, enc.symbols.length).every((c, i) => c === enc.symbols[i]);
  const mem = memoryOf(dump), byKey = new Map(mem.keys.map((key, id) => [key, id]));
  let windows = 0, inMemory = 0, exact = 0, wrong = 0;
  for (const i of places(core.n)) {
    const all = core.windowsAt(i);
    const sides = [0, 1, 2].map(side => all.filter(x => x.live && x.side === side).map(x => x.letters));
    const answer = w.send({ type: 'query', version: 1, req: 1, c0: enc.text[i], sides })[0];
    sides.forEach((list, side) => list.forEach((letters, j) => {
      windows++;
      const id = byKey.get(letters.join(',')), kept = id !== undefined && dump.used[id] >= k, r = answer.results[side][j];
      if (kept) { inMemory++; if (r.exact && r.id === id) exact++; else wrong++; }
      else if (r.exact) wrong++;  // забытого или неизвестного набора нет в памяти — точным он быть не может
    }));
  }
  check(`поиск без таблицы: ${name}, k=${k}`, symbolsMatch && wrong === 0 && exact === inMemory, { windows, inMemory, exact, wrong, symbolsMatch });
}
const every = n => Array.from({ length: n }, (_, i) => i);
let seed = 7;
const rand = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) / 4294967296);
const sample = count => n => Array.from({ length: Math.min(count, n) }, () => Math.floor(rand() * n));
if (!PAIRS) {
  for (const k of [1, 2, 3]) searchCheck('панграммы', PANGRAMS, k, every);
  searchCheck('повторы', texts[1][1], 2, every);
  if (book) for (const k of [1, 2]) searchCheck('книга, 20 000 символов', book.slice(300000, 320000), k, sample(300));
}

// ---------------------------------------------------------------- 4. главный поток
{
  const core = mainCore(), value = book ? book.slice(100000, 120000) : (PANGRAMS + ' ').repeat(40);
  core.setText(value);
  const text = core.text, n = core.n;
  let bad = 0;
  for (let t = 0; t < 400; t++) {
    const s = Math.floor(rand() * n), e = Math.min(n, s + 1 + Math.floor(rand() * (t % 2 ? 3000 : 600)));
    const expected = [...new Set(text.slice(s, e))].sort((a, b) => a - b).join(',');
    if (core.letterSet(s, e).letters.join(',') !== expected) bad++;
  }
  check('набор букв окна (перебор и списки мест) = набор «в лоб»', bad === 0, { bad });
  bad = 0;
  for (let t = 0; t < 400; t++) {
    const p = Math.floor(rand() * n), s = Math.max(0, p - Math.floor(rand() * 40)), e = Math.min(n, p + 1 + Math.floor(rand() * 40));
    for (let x = s; x < e; x++) {
      // Показывается вхождение буквы, ближайшее к позиции; при равном расстоянии — левое.
      let best = -1;
      for (let y = s; y < e; y++) if (text[y] === text[x] && (best < 0 || Math.abs(y - p) < Math.abs(best - p) || (Math.abs(y - p) === Math.abs(best - p) && y < best))) best = y;
      if (core.nearest(text[x], x, p, s, e) !== (best === x)) bad++;
    }
  }
  check('ближайшее вхождение буквы в окне = перебор', bad === 0, { bad });
}
{
  let core = mainCore();
  core.setText('a😀b');
  check('граница по месту в строке учитывает пары суррогатов', core.n === 3 && core.boundaryAt(0) === 0 && core.boundaryAt(1) === 1 && core.boundaryAt(3) === 2 && core.boundaryAt(4) === 3);
  const many = Array.from({ length: 300 }, (_, i) => String.fromCodePoint(0x4E00 + i)).join('');
  core = mainCore();
  core.setText(many);
  const bits = core.symbols.map(c => core.symbolBit(c));
  check('больше символов, чем бит: бит делится, без зависания', core.bitSymbols.size === core.BITS && new Set(bits.slice(0, core.BITS)).size === core.BITS && bits.every(b => b >= 0 && b < core.BITS));
  check('ширины слоёв: разбор и «Авто»', JSON.stringify(core.parseWidths('9 1,3;5')) === '[1,3,5,9]' && core.parseWidths('2') === null && core.parseWidths('') === null
    && JSON.stringify(core.automaticWidths(198)) === '[1,3,5,9,17,33,65,129,257]' && JSON.stringify(core.automaticWidths(1)) === '[1]');
}

// ---------------------------------------------------------------- 5. слова
function wordsCheck(name, value, places) {
  const core = mainCore();
  core.setText(value);
  core.configure(core.automaticWidths(2 * core.maxWord - 1));
  const text = core.text, setOf = (s, e) => [...new Set(text.slice(s, e))].sort((a, b) => a - b).join(',');
  let positions = 0, bad = 0, separators = 0;
  for (const i of places(core.n)) {
    const all = core.windowsAt(i);
    if (core.isSep[text[i]]) { separators++; if (all.some(x => x.live)) bad++; continue; }
    positions++;
    const [ws, we] = core.wordAt(i);
    if (all.some(x => x.live && (x.start < ws || x.end > we))) { bad++; continue; }
    const top = side => all.filter(x => x.live && x.side === side).at(-1);
    if (top(1).letters.join(',') !== setOf(ws, we) || top(0).letters.join(',') !== setOf(ws, i + 1) || top(2).letters.join(',') !== setOf(i, we)) bad++;
  }
  check(`слова: ${name} — окна внутри слова, верх C — слово, L — начало, R — конец`, bad === 0 && positions > 0, { positions, separators, bad });
}
if (WORDS) {
  wordsCheck('панграммы', PANGRAMS, every);
  wordsCheck('разделители', texts.find(t => t[0] === 'разделители')[1], every);
  if (book) wordsCheck('книга, 20 000 символов', book.slice(300000, 320000), sample(2000));
}

// ---------------------------------------------------------------- 6. уровень 2: поиск над словами
// Слова вокруг позиции — как на странице (до 9 слева и справа, окна цепочки C на первой букве слова). На самом тексте
// обучения: каждое оставшееся слово узнаётся точно своим узлом; окно над словами точно, если его набор остался в памяти.
function wordsSearchCheck(name, value, k, places) {
  const core = mainCore(), enc = encode(value), { w, dump } = build(enc, k);
  core.setText(value);
  core.configure(core.automaticWidths(2 * core.maxWord - 1));
  const text = core.text, n = core.n, ref = reference(enc, k), ref2 = reference2(ref.words, k);
  const starts = [];
  for (let i = 0; i < n; i++) if (!core.isSep[text[i]] && (i === 0 || core.isSep[text[i - 1]])) starts.push(i);
  let positions = 0, wordsBad = 0, windows = 0, inMemory = 0, exact = 0, wrong = 0;
  for (const i of places(n)) {
    if (core.isSep[text[i]]) continue;
    positions++;
    let j = starts.length - 1;
    while (starts[j] > i) j--;
    const lo = Math.max(0, j - 9), hi = Math.min(starts.length, j + 10), cursor = j - lo;
    const context = { cursor, words: starts.slice(lo, hi).map(s => ({ c0: text[s], windows: core.windowsAt(s).filter(x => x.live && x.side === 1).map(x => x.letters) })) };
    const answer = w.send({ type: 'query', version: 1, req: 1, c0: text[i], sides: [[], [], []], context })[0].words;
    const truth = ref.words.slice(lo, hi);
    answer.resolved.forEach((r, t) => {
      const known = dump.used[truth[t]] >= k;
      if (known ? !(r.exact && answer.symbols[t] === truth[t]) : r.exact) wordsBad++;
    });
    const symbols = truth.map((x, t) => dump.used[x] >= k ? x : -(t + 1));
    windowSets2(symbols, cursor).forEach((chain, side) => chain.forEach((win, lv) => {
      windows++;
      const id = ref2.ids.get(win.key), kept = id !== undefined && ref2.kept(id), r = answer.results[side][lv];
      const span = answer.spans[side][lv];
      if (!span || span[0] !== win.s || span[1] !== win.e) { wrong++; return; }
      if (kept) { inMemory++; if (r.exact && r.id === id) exact++; else wrong++; }
      else if (r.exact) wrong++;
    }));
  }
  check(`уровень 2, поиск без таблицы: ${name}, k=${k}`, positions > 0 && wordsBad === 0 && wrong === 0 && exact === inMemory,
    { positions, wordsBad, windows, inMemory, exact, wrong });
}
if (LEVEL2) {
  for (const k of [1, 2]) wordsSearchCheck('панграммы', PANGRAMS, k, every);
  wordsSearchCheck('разделители', texts.find(t => t[0] === 'разделители')[1], 2, every);
  if (book) for (const k of [1, 2]) wordsSearchCheck('книга, 20 000 символов', book.slice(300000, 320000), k, sample(300));
}

// ---------------------------------------------------------------- 8. узел — кусок текста (версия 24)
// Эталон «в лоб»: куски длины окон (L и R — ширина + 1, C — ширина от 3), целиком внутри текста, встреченные не реже k раз;
// частота — сколько раз встречен. Узел потока разворачивается в кусок по частям (часть j начинается в min(j · длина части,
// длина − длина части)); части обязаны сходиться на перекрытиях.
function piecesReference(enc, k) {
  const t = Array.from(enc.text), n = t.length, count = new Map(), widths = enc.ranges.slice(0, enc.L).map(r => -r[0]);
  const add = (s, e) => { const key = t.slice(s, e).join(','); count.set(key, (count.get(key) || 0) + 1); };
  for (const w of widths) { for (let p = w; p < n; p++) add(p - w, p + 1); if (w >= 2) { const h = (w - 1) / 2; for (let c = h; c + h < n; c++) add(c - h, c + h + 1); } }
  return new Map([...count].filter(([, v]) => v >= k));
}
function chunksOf(dump, enc) {
  const sizeL = enc.ranges.slice(0, enc.L).map(r => -r[0] + 1), memo = new Map();
  const expand = x => {
    if (x < dump.A) return [x];
    if (memo.has(x)) return memo.get(x);
    const sz = dump.tier[x] === 0 ? 1 : sizeL[dump.tier[x] - 1], out = new Array(dump.len[x]);
    for (let j = 0; j < dump.pCnt[x]; j++) {
      const start = Math.min(j * sz, dump.len[x] - sz), part = expand(dump.pool[dump.pOff[x] + j]);
      for (let q = 0; q < part.length; q++) { if (out[start + q] !== undefined && out[start + q] !== part[q]) throw new Error('части узла ' + x + ' не сходятся'); out[start + q] = part[q]; }
    }
    memo.set(x, out);
    return out;
  };
  return expand;
}
function piecesCheck(name, value, k, places) {
  const enc = encode(value), w = worker();
  const built = w.send({ type: 'build', version: 1, k, text: enc.text.slice(), symbols: enc.symbols, ranges: enc.ranges, tau: QUANT ? 2 : undefined })[0];
  const dump = w.send({ type: 'dump' })[0], ref = piecesReference(enc, k), expand = chunksOf(dump, enc);
  const mine = new Map(), problems = [];
  try { for (let x = dump.A; x < dump.N; x++) { const key = expand(x).join(','); if (mine.has(key)) problems.push('кусок дважды'); mine.set(key, dump.used[x]); } }
  catch (error) { problems.push(error.message); }
  let missing = 0, extra = 0, counts = 0;
  for (const [key, v] of ref) { if (!mine.has(key)) missing++; else if (mine.get(key) !== v) counts++; }
  for (const key of mine.keys()) if (!ref.has(key)) extra++;
  if (missing || extra || counts) problems.push(`узлы: нет ${missing}, лишних ${extra}, частота не та ${counts}`);
  if (built.nodes !== ref.size) problems.push('числа отчёта');
  check(`куски: ${name}, k=${k}`, !problems.length, { problems, nodes: built.nodes, reach: built.reach });
  if (!places) return;
  // Поиск: окна позиции — как на странице (главный поток), кусок текста вокруг — на длину самого длинного куска.
  const core = mainCore();
  core.setText(value);
  core.configure(core.automaticWidths(core.n));
  const text = Array.from(core.text);
  let windows = 0, inMemory = 0, exact = 0, wrong = 0;
  for (const i of places(core.n)) {
    const all = core.windowsAt(i), sides = [0, 1, 2].map(side => all.filter(x => x.live && x.side === side).map(x => [x.start, x.end]));
    const lo = Math.max(0, i - built.reach - 1), hi = Math.min(core.n, i + built.reach + 2);
    const answer = w.send({ type: 'query', version: 1, req: 1, ctx: core.text.slice(lo, hi), offset: lo, sides })[0];
    sides.forEach((list, side) => list.forEach(([s, e], j) => {
      windows++;
      const key = text.slice(s, e).join(','), r = answer.results[side][j];
      const known = e - s === 1 ? dump.used[text[s]] >= k : ref.has(key);
      if (known) { inMemory++; if (r.exact && (e - s === 1 ? r.id === text[s] : expand(r.id).join(',') === key)) exact++; else wrong++; }
      else if (r.exact) wrong++;
    }));
  }
  check(`куски, поиск без таблицы: ${name}, k=${k}`, wrong === 0 && exact === inMemory, { windows, inMemory, exact, wrong });
}
if (PAIRS) {
  for (const [name, value] of texts) for (const k of [1, 2, 3, 4]) piecesCheck(name, value, k, k > 2 ? null : value.length > 1000 ? sample(300) : every);
  if (book) for (const k of [2, 3]) piecesCheck('книга, 20 000 символов', book.slice(300000, 320000), k, sample(300));
}

// ---------------------------------------------------------------- 9. объединение похожих: поиск повторяет обучение
// Обучение с объединением (порог по умолчанию) запоминает классы окон L (keepClasses); у позиций окна L страницы — запрос:
// узел каждого окна L (точно или по близости) — тот же класс, что у обучения.
function classesCheck(name, value, k, places) {
  const enc = encode(value), w = worker();
  const built = w.send({ type: 'build', version: 1, k, text: enc.text.slice(), symbols: enc.symbols, ranges: enc.ranges, keepClasses: true })[0];
  const dump = w.send({ type: 'dump' })[0], rows = dump.classes;
  const core = mainCore();
  core.setText(value);
  core.configure(core.automaticWidths(core.n));
  const sizeL = enc.ranges.slice(0, enc.L).map(r => -r[0] + 1);
  let windows = 0, merged = 0, bad = 0;
  for (const i of places(core.n)) {
    const all = core.windowsAt(i), sides = [0, 1, 2].map(side => all.filter(x => x.live && x.side === side).map(x => [x.start, x.end]));
    const lo = Math.max(0, i - built.reach - 1), hi = Math.min(core.n, i + built.reach + 2);
    const answer = w.send({ type: 'query', version: 1, req: 1, ctx: core.text.slice(lo, hi), offset: lo, sides })[0];
    sides[0].forEach(([s, e], j) => {
      const t = sizeL.indexOf(e - s);
      if (t < 0 || t + 1 >= rows.length || e - 1 !== i) return;  // обрезанное краем или выше последнего слоя с классами
      windows++;
      const expected = rows[t + 1][e - 1], r = answer.results[0][j];
      if (expected >= 0 && !r.exact) merged++;
      if ((expected >= 0 ? r.id : -1) !== expected) bad++;
    });
  }
  check(`объединение похожих, поиск повторяет обучение: ${name}, k=${k}`, bad === 0 && windows > 0, { windows, merged, bad });
}
if (QUANT && book && page.includes('keepClasses')) for (const k of [2, 3]) classesCheck('книга, 20 000 символов', book.slice(300000, 320000), k, sample(300));

// ---------------------------------------------------------------- 10. две памяти: наборы = версия 20 на широких слоях
if (COMBO) {
  const path = require('path'), base = referenceFile('detectors-encoding-20.html');
  if (!fs.existsSync(base)) check('две памяти: нет страницы версии 20 для сверки', false, { base });
  else {
    const page20 = fs.readFileSync(base, 'utf8'), a = page20.indexOf('function workerMain(){');
    let d = 0, z = a;
    for (; z < page20.length; z++) { if (page20[z] === '{') d++; else if (page20[z] === '}') { d--; if (d === 0) break; } }
    const worker20 = () => { const box = [], scope = { onmessage: null }; new Function('postMessage', 'self', 'return (' + page20.slice(a, z + 1).replace(/\bonmessage=/, 'self.onmessage=') + ')')(m => box.push(m), scope)(); return { send: data => { box.length = 0; scope.onmessage({ data }); return box.filter(m => m.type !== 'progress'); } }; };
    const pieces2 = [['панграммы ×40', (PANGRAMS + ' ').repeat(40)]];
    if (book) pieces2.push(['книга, 200 000 символов', book.slice(500000, 700000)]);
    for (const [name, value] of pieces2) for (const k of [2, 3]) {
      const enc = encode(value), w = worker();
      const built = w.send({ type: 'build', version: 1, k, text: enc.text.slice(), symbols: enc.symbols, ranges: enc.ranges })[0];
      const from = built.setsFrom, keep = enc.ranges.slice(0, enc.L).map(r => -r[0] >= from), wide = [];
      for (let side = 0; side < 3; side++) for (let lv = 0; lv < enc.L; lv++) if (keep[lv]) wide.push(enc.ranges[side * enc.L + lv]);
      if (!wide.length) { check(`две памяти: ${name}, k=${k} — широких слоёв нет`, built.sets === null); continue; }
      const v20 = worker20(), b20 = v20.send({ type: 'build', version: 1, k, text: enc.text.slice(), symbols: enc.symbols, ranges: wide })[0];
      const mine = w.send({ type: 'dump' })[0].sets, theirs = v20.send({ type: 'dump' })[0], problems = [];
      const A = memoryOf(mine), B = memoryOf(theirs);
      if (!sameArray(A.keys, B.keys)) problems.push('узлы');
      if (!sameArray(Array.from(mine.used), Array.from(theirs.used))) problems.push('позиции узлов');
      if (!sameSet(A.transitions, B.transitions)) problems.push('переходы');
      if (!sameMap(A.lowerSize, B.lowerSize)) problems.push('нижний');
      if (!sameSet(A.entries, B.entries)) problems.push('входы');
      for (const f of ['nodes', 'transitions', 'entries']) if (built.sets[f] !== b20[f]) problems.push('отчёт: ' + f);
      // Ответ наборов при поиске: наборы букв широких окон позиции — как на странице.
      const core = mainCore();
      core.setText(value);
      core.configure(core.automaticWidths(core.n));
      let answers = 0, diff = 0;
      for (const i of sample(100)(core.n)) {
        const all = core.windowsAt(i), widths = core.widths;
        const setSides = [0, 1, 2].map(side => all.filter(x => x.live && x.side === side && widths[x.level] >= from).map(x => x.letters));
        const lo = Math.max(0, i - built.reach - 1), hi = Math.min(core.n, i + built.reach + 2);
        const ours = w.send({ type: 'query', version: 1, req: 1, ctx: core.text.slice(lo, hi), offset: lo, sides: [[], [], []], c0: core.text[i], setSides })[0].sets;
        const ref = v20.send({ type: 'query', version: 1, req: 1, c0: core.text[i], sides: setSides })[0];
        answers++;
        if (JSON.stringify(ours.results) !== JSON.stringify(ref.results)) diff++;
      }
      if (diff) problems.push('ответы наборов: ' + diff + ' из ' + answers);
      check(`две памяти, наборы = версия 20 на слоях от ${from}: ${name}, k=${k}`, !problems.length, { problems, nodes: b20.nodes, answers });
    }
  }
}

// ---------------------------------------------------------------- 11. куски = прямой код версии 25
if (COMBO && page.includes('keepClasses')) {
  const direct = referenceFile('chunks-direct.js');
  if (!fs.existsSync(direct)) check('куски = прямой код: нет reference/chunks-direct.js', false, { direct });
  else {
    const src = fs.readFileSync(direct, 'utf8');
    const directWorker = () => { const box = [], scope = { onmessage: null }; new Function('postMessage', 'self', 'return (' + src.replace(/\bonmessage=/, 'self.onmessage=') + ')')(m => box.push(m), scope)(); return { send: data => { box.length = 0; scope.onmessage({ data }); return box.filter(m => m.type !== 'progress'); } }; };
    const same = (x, y) => x.length === y.length && Array.prototype.every.call(x, (v, i) => v === y[i]);
    const ladder = (enc, widths) => { const ranges = []; for (const side of ['L', 'C', 'R']) for (const w of widths) ranges.push(side === 'L' ? [-w, 0] : side === 'R' ? [0, w] : [-(w - 1) / 2, (w - 1) / 2]); return { ...enc, ranges, L: widths.length }; };
    const cases = [];
    const pieces = [['панграммы', PANGRAMS]];
    if (book) pieces.push(['книга, 30 000 символов', book.slice(400000, 430000)]);
    for (const [name, value] of pieces) {
      const enc = encode(value);
      cases.push([name + ', «Авто»', enc, [[0.75, 32], [0.8, 64]]]);
      for (const w of [[1, 5, 17], [3, 9], [1, 3, 65], [1, 9, 11], [5]]) cases.push([name + ', ширины ' + w.join(' '), ladder(enc, w), [[0.75, 32]]]);
    }
    for (const [name, enc, params] of cases) for (const [tau, near] of params) {
      const a = worker(), b = directWorker(), problems = [];
      const msg = { type: 'build', version: 1, k: 2, text: enc.text.slice(), symbols: enc.symbols, ranges: enc.ranges, tau, near, keepClasses: true };
      const ba = a.send(msg)[0], bb = b.send({ ...msg, text: enc.text.slice() })[0];
      for (const f of ['nodes', 'letterNodes', 'candidates', 'forgotten', 'links', 'partLetters', 'reach', 'maxTier']) if (ba[f] !== bb[f]) problems.push('отчёт: ' + f);
      if (JSON.stringify(ba.perTier) !== JSON.stringify(bb.perTier)) problems.push('по слоям');
      const da = a.send({ type: 'dump' })[0], db = b.send({ type: 'dump' })[0];
      for (const f of ['len', 'used', 'tier', 'pOff', 'pCnt', 'pool']) if (!same(da[f], db[f])) problems.push('память: ' + f);
      if (!da.classes || !db.classes || da.classes.length !== db.classes.length || da.classes.some((r, t) => !same(r, db.classes[t]))) problems.push('классы окон обучения');
      const n = enc.text.length, widths = enc.ranges.slice(0, enc.L).map(r => -r[0]);
      let answers = 0, diff = 0;
      for (const i of sample(60)(n)) {
        const sides = [[], [], []];
        for (let side = 0; side < 3; side++) for (const w of widths) {
          const [l, r] = side === 0 ? [-w, 0] : side === 2 ? [0, w] : [-(w - 1) / 2, (w - 1) / 2];
          sides[side].push([Math.max(0, i + l), Math.min(n, i + r + 1)]);
          if (w > 2) sides[side].push([Math.max(0, i + l - 1), Math.min(n, i + r + 2)]);  // окно не L и не C — запасной путь
        }
        const lo = Math.max(0, i - ba.reach - 1), hi = Math.min(n, i + ba.reach + 2), q = { type: 'query', version: 1, req: 1, ctx: enc.text.slice(lo, hi), offset: lo, sides };
        const ra = a.send(q)[0], rb = b.send(q)[0];
        answers++;
        if (JSON.stringify([ra.results, ra.nodes, ra.checks]) !== JSON.stringify([rb.results, rb.nodes, rb.checks])) diff++;
      }
      if (diff) problems.push('ответы: ' + diff + ' из ' + answers);
      check(`куски = прямой код версии 25: ${name}, TAU ${tau}, NEAR ${near}`, !problems.length, { problems, nodes: ba.nodes, answers });
    }
  }
}

const failed = report.filter(r => !r.ok);
console.log(JSON.stringify({ ok: failed.length === 0, checks: report }, null, 1));
process.exitCode = failed.length ? 1 : 0;
