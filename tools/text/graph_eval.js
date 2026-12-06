// Граф откликов (.dgraph) на постоянном проверочном наборе (data/text/graph/testset.json, tools/text/graph_testset.py):
// всего и по каждому датасету — верный следующий символ, 4 подряд, молчит; разбор по слоям (знает — у узла слоя есть
// связь не реже 2 раз; прав лучший; верный среди 3 лучших; отвечает; прав, когда отвечает), «верен хоть один слой»,
// споры двух самых широких знающих слоёв, начало и середина слова; «память документа» — повтор конца набранного (1000
// символов) раньше в нём же. Запросы выбирает та же функция ядра, что и страница
// (E.fixedProbes), — цифры совпадают с плиткой «качество» на странице для того же графа. Вторая строка — с памятью текста
// (E.recall: повтор и кэш слов набранного поверх выбора графа).
//
//   node tools/text/graph_eval.js граф.dgraph [--per 300] [--typed 3000] [--min 2] [--json итог.json]
//   --min N — слой отвечает, только если связь встречена не реже N раз (иначе — слой поуже)
//   --strict W — слои шире W отвечают, только если продолжение однозначно (один кандидат, не реже 3 раз)
//   --dump файл — верен ли каждый запрос (0/1) — для попарного сравнения вариантов на тех же запросах
'use strict';
const path = require('path');
const fs = require('fs');
const ROOT = path.resolve(__dirname, '..', '..');
const {graphEngine} = require(path.join(ROOT, 'client', 'browser-graph', 'graph_core.js'));
const engine = require(path.join(ROOT, 'client', 'browser', 'engine.js'));
const E = graphEngine();

const args = process.argv.slice(2);
const file = args[0];
const option = (name, fallback) => (args.includes(name) ? args[args.indexOf(name) + 1] : fallback);
const per = Number(option('--per', 300)), typedLength = Number(option('--typed', 3000)), minCount = Number(option('--min', 2)), strict = Number(option('--strict', 0)), dumpOut = option('--dump', null), dumpRecall = option('--dump-recall', null), recallAlways = option('--recall-always', null), jsonOut = option('--json', null), NEXT = 4;
if (!file) { console.error('нужно: граф.dgraph'); process.exit(2); }

const started = Date.now();
const graph = require(path.join(__dirname, 'graph_file.js')).openGraph(file);  // частями: файл может быть больше 4 ГБ
// --fit: таблицы по содержимому (заполнены до 80 %), а не по размеру при обучении, и без сита (оно нужно только
// обучению) — граф со сверхбольшими таблицами (7 ГБ) меряется в 2–3 ГБ; запись сверяется по полному отпечатку, ответы те же.
const fit = args.includes('--fit');
if (fit) graph.header.options = Object.assign({}, graph.header.options, {sieve: 0});
const g = E.loadParts(graph.header, (j, kind) => {
  const part = graph.part(j, kind);
  if (fit && part.keys.length) part.info = Object.assign({}, part.info, {bits: Math.min(part.info.bits, Math.max(10, Math.ceil(Math.log2(part.keys.length / 0.8 + 1))))});
  return part;
});
graph.close();
console.log(`граф ${path.basename(file)}: ${(g.symbols / 1e6).toFixed(0)} млн символов, слои ${g.radii.map((r) => 2 * r + 1).join('·')}, загружен за ${((Date.now() - started) / 1000).toFixed(1)} с`);
// Проверочный набор графа (у графа кода — свой, options.testset) и его нормализация (код — без нормализации текста).
const {texts} = JSON.parse(fs.readFileSync(path.join(ROOT, 'data', 'text', 'graph', option('--testset', g.options.testset || 'testset.json')), 'utf8'));
const sets = E.fixedProbes(texts, g.options.text === 'code' ? E.codeClean : engine.clean, engine.split, per, typedLength);

const L = g.radii.length, space = g.number.get(' '), row = new Uint32Array(256);
// --strict W: слой шире W отвечает, только если продолжение однозначно — у узла один символ со счётом не реже 2 и он
// встречен не реже 3 раз (как PPM*: самый длинный контекст — только однозначный); иначе — слой поуже. Шаги — как E.see.
function seeStrict(typed, length) {
  const t = Array.from(typed), line = [];
  let known = 0, layer = -1;
  for (let step = 0; step < length; step++) {
    const nodes = E.nodesAt(g, t);
    let chosen = -1, depth = -1;
    for (let j = nodes.length - 1; j >= 0 && chosen < 0; j--) {
      E.edgeCounts(g.edges[j], j, nodes[j][0], nodes[j][1], row);
      let best = 0, top = -1, rivals = 0;
      for (let s = 0; s < 256; s++) if (row[s] >= minCount) { rivals++; if (row[s] > best) { best = row[s]; top = s; } }
      if (top < 0) continue;
      if (2 * g.radii[j] + 1 > strict && (rivals > 1 || best < 3)) continue;
      chosen = top; depth = j;
    }
    if (chosen < 0 || (step > 0 && g.radii[depth] < 1)) break;
    if (step === 0) { known = 2 * g.radii[depth] + 1; layer = depth; }
    line.push(chosen); t.push(chosen);
  }
  const silent = !line.length || known < E.needKnown(g, typed.length);
  return {line: silent ? [] : line, known, layer: silent ? -1 : layer};
}
const layers = g.radii.map((r) => ({width: 2 * r + 1, known: 0, top1: 0, top3: 0, answered: 0, answeredRight: 0}));
const total = {n: 0, right: 0, four: 0, silent: 0}, bySet = {}, withRecall = {n: 0, right: 0, four: 0, silent: 0}, recallBySet = {};
let oracle = 0, splitN = 0, splitWide = 0, splitNarrow = 0;
const place = {wordStart: {n: 0, right: 0}, inWord: {n: 0, right: 0}};
const allProbes = [], allAnswers = [];  // для «памяти документа»
const rightEach = [], recallEach = [];  // --dump / --dump-recall: верен ли каждый запрос — граф / с памятью текста (попарное сравнение)
if (recallAlways !== null) g.options.recallAlways = Number(recallAlways);  // повтор не короче стольких символов главнее графа (0 — правило выключено; у кода по умолчанию 4)
for (const set of sets) {
  const part = bySet[set.name] = {n: 0, right: 0, four: 0, silent: 0};
  for (const probe of set.probes) {
    const typed = Array.from(E.encode(g, probe.typed, false)), next = Array.from(E.encode(g, probe.next, false));
    const answer = strict ? seeStrict(typed, NEXT) : E.see(g, typed, minCount, NEXT), right = answer.line.length > 0 && answer.line[0] === next[0];
    allProbes.push({typed, next}); allAnswers.push(answer);
    // с памятью текста (E.recall): то же, но поверх выбора графа — повтор и кэш слов набранного
    const own = E.see(g, typed, minCount, NEXT, true), ownPart = recallBySet[set.name] || (recallBySet[set.name] = {n: 0, right: 0, four: 0, silent: 0});
    for (const target of [withRecall, ownPart]) {
      target.n++;
      if (!own.line.length) { target.silent++; continue; }
      if (own.line[0] === next[0]) target.right++;
      if (own.line.length === NEXT && own.line.every((s, n) => s === next[n])) target.four++;
    }
    rightEach.push(right ? 1 : 0);
    recallEach.push(own.line.length && own.line[0] === next[0] ? 1 : 0);
    for (const target of [total, part]) {
      target.n++;
      if (!answer.line.length) { target.silent++; continue; }
      if (right) target.right++;
      if (answer.line.length === NEXT && answer.line.every((s, n) => s === next[n])) target.four++;
    }
    // По слоям: лучший символ, место верного среди счётов.
    const nodes = E.nodesAt(g, typed), tops = [];
    let any = false;
    for (let j = 0; j < nodes.length; j++) {
      E.edgeCounts(g.edges[j], j, nodes[j][0], nodes[j][1], row);
      let top = -1, topCount = 0;
      for (let s = 0; s < 256; s++) if (row[s] >= 2 && row[s] > topCount) { topCount = row[s]; top = s; }
      if (top < 0) continue;
      tops.push([j, top]);
      layers[j].known++;
      if (top === next[0]) { layers[j].top1++; any = true; }
      if (row[next[0]] >= 2) { let higher = 0; for (let s = 0; s < 256; s++) if (row[s] > row[next[0]]) higher++; if (higher < 3) layers[j].top3++; }
    }
    if (any) oracle++;
    if (answer.layer >= 0) { layers[answer.layer].answered++; if (right) layers[answer.layer].answeredRight++; }
    if (tops.length >= 2) {
      const wide = tops[tops.length - 1][1], narrow = tops[tops.length - 2][1];
      if (wide !== narrow) { splitN++; if (wide === next[0]) splitWide++; if (narrow === next[0]) splitNarrow++; }
    }
    const where = typed[typed.length - 1] === space ? place.wordStart : place.inWord;
    where.n++; if (right) where.right++;
  }
}
const share = (part) => ({n: part.n, right: 100 * part.right / part.n, four: 100 * part.four / part.n, silent: 100 * part.silent / part.n});
const pct = (a, b) => (b ? (100 * a / b).toFixed(1) : '—');
const report = {graph: path.basename(file), symbols: g.symbols, widths: g.radii.map((r) => 2 * r + 1), total: share(total),
  sets: Object.fromEntries(Object.entries(bySet).map(([name, part]) => [name, share(part)])), layers,
  oracle: 100 * oracle / total.n, split: {share: 100 * splitN / total.n, wide: 100 * splitWide / (splitN || 1), narrow: 100 * splitNarrow / (splitN || 1)},
  place: {wordStart: 100 * place.wordStart.right / (place.wordStart.n || 1), inWord: 100 * place.inWord.right / (place.inWord.n || 1)}};
console.log(`всего (${total.n} запросов): верный ${report.total.right.toFixed(1)} %, 4 подряд ${report.total.four.toFixed(1)} %, молчит ${report.total.silent.toFixed(1)} %`);
report.recall = share(withRecall);
report.recallSets = Object.fromEntries(Object.entries(recallBySet).map(([name, part]) => [name, share(part)]));
console.log(`с памятью текста: верный ${report.recall.right.toFixed(1)} %, 4 подряд ${report.recall.four.toFixed(1)} %, молчит ${report.recall.silent.toFixed(1)} %`);
for (const [name, part] of Object.entries(report.sets)) console.log(`  ${name.padEnd(24)} ${part.right.toFixed(1).padStart(5)} %   4 подряд ${part.four.toFixed(1).padStart(5)}   молчит ${part.silent.toFixed(1).padStart(4)}   с памятью текста ${report.recallSets[name].right.toFixed(1).padStart(5)} %`);
console.log(`слои: знает ${layers.map((x) => pct(x.known, total.n)).join('/')} | прав лучший ${layers.map((x) => pct(x.top1, x.known)).join('/')} | в 3 лучших ${layers.map((x) => pct(x.top3, x.known)).join('/')}`);
console.log(`      отвечает ${layers.map((x) => pct(x.answered, total.n)).join('/')} | прав когда отвечает ${layers.map((x) => pct(x.answeredRight, x.answered)).join('/')}`);
console.log(`верен хоть один слой ${report.oracle.toFixed(1)} % | спорят ${report.split.share.toFixed(1)} %: прав широкий ${report.split.wide.toFixed(1)} / узкий ${report.split.narrow.toFixed(1)} | начало слова ${report.place.wordStart.toFixed(1)} %, внутри ${report.place.inWord.toFixed(1)} %`);
const match = report.match = E.matchStats(allProbes, allAnswers);
console.log(`память документа (набрано в среднем ${match.typed} символов): ${match.buckets.map((b) => `повтор ${b.from}${b.to === Infinity ? '+' : `–${b.to - 1}`}: ${pct(b.n, match.n)} % запросов, прав ${pct(b.right, b.n)} %, спасает ${pct(b.rescue, match.n)} / портит ${pct(b.harm, match.n)} %`).join('; ')}`);
console.log(`  правило «повтор не короче L — отвечает он»: граф ${match.graph.toFixed(1)} % → ${match.rules.map((r) => `L ${r.length}: ${r.right.toFixed(1)} %`).join(', ')}; «длиннее ответившего слоя (от 6)»: ${match.longer.toFixed(1)} %`);
console.log(`за ${((Date.now() - started) / 1000).toFixed(0)} с`);
if (jsonOut) fs.writeFileSync(jsonOut, JSON.stringify(report, null, 1));
if (dumpOut) fs.writeFileSync(dumpOut, JSON.stringify(rightEach));
if (dumpRecall) fs.writeFileSync(dumpRecall, JSON.stringify(recallEach));
