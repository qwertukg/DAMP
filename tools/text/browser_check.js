// Сверка движка страницы «нечёткий поиск в браузере» (client/browser/engine.js) с системой на Python.
//
//   node tools/text/browser_check.js эталон.json
//
// Эталон пишет tests/test_text_browser.py: сырой текст книги, настройки, а от Python — символы после нормализации,
// алфавит, число разных кодов по уровням, коды позиций, отклики на набранные тексты и близость пар текстов. Здесь то же считает
// движок браузера; в ответ — JSON со списком расхождений (пустой — совпало всё) и настройками движка по умолчанию.
'use strict';
const fs = require('fs');
const path = require('path');
const engine = require(path.join(__dirname, '..', '..', 'client', 'browser', 'engine.js'));

const reference = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const failures = [];
const close = (a, b, slack) => Math.abs(a - b) <= slack;

for (const sample of reference.normalise) {
  const symbols = engine.split(engine.clean(sample.raw, reference.options.lowercase));
  if (JSON.stringify(symbols) !== JSON.stringify(sample.symbols)) failures.push({what: 'нормализация', raw: sample.raw, mine: symbols.join(''), theirs: sample.symbols.join('')});
}

const memory = new engine.Memory(reference.options).build(reference.raw);
if (JSON.stringify(Array.from(memory.index, (number) => memory.alphabet[number])) !== JSON.stringify(reference.symbols)) failures.push({what: 'символы книги'});
if (JSON.stringify(memory.alphabet) !== JSON.stringify(reference.alphabet)) failures.push({what: 'алфавит'});
for (const level of memory.summary().levels) {
  if (reference.distinct && level.distinct !== reference.distinct[level.width]) failures.push({what: 'разных кодов', width: level.width, mine: level.distinct, theirs: reference.distinct[level.width]});
}

// Коды позиций книги бит в бит (окна на весь текст и окна по центру позиции).
for (const item of reference.codes || []) {
  const level = memory.levels.find((found) => found.width === item.width);
  const ones = memory.spanBits(level, memory.index, memory.size, level.book, item.place, item.place % level.grid.period);
  const mine = Array.from(memory.out.subarray(0, ones)).sort((a, b) => a - b);
  if (JSON.stringify(mine) !== JSON.stringify(item.bits)) failures.push({what: 'код позиции', width: item.width, place: item.place, mine, theirs: item.bits});
}

for (const item of reference.see) {
  const sight = memory.see(item.text);
  // Правило «узнанный отрезок»: сколько символов узнано и молчит ли память (у окон у курсора правила нет).
  if (item.known !== undefined) {
    const known = sight.known ? sight.known.after : 0, silent = Boolean(sight.known && sight.known.need && sight.known.after < sight.known.need && memory.options.gate > 0);
    if (known !== item.known || silent !== item.silent) failures.push({what: 'узнано', text: item.text, mine: {known, silent}, theirs: {known: item.known, silent: item.silent}});
  }
  sight.levels.forEach((level, n) => {
    const theirs = item.levels[n];
    const same = level.width === theirs.width && close(level.best, theirs.best, 1e-12) && level.full === theirs.full && level.voters === theirs.voters
      && (theirs.span === undefined || level.span === theirs.span)
      && level.continuations.length === theirs.continuations.length
      && level.continuations.every((branch, k) => branch.symbols.join('') === theirs.continuations[k].symbols.join('')
        && branch.strength.length === theirs.continuations[k].strength.length
        && branch.strength.every((value, step) => close(value, theirs.continuations[k].strength[step], 1e-9)));
    if (!same) failures.push({what: 'отклик', text: item.text, width: level.width,
      mine: {best: level.best, voters: level.voters, span: level.span, continuations: level.continuations.map((branch) => branch.symbols.join(''))},
      theirs: {best: theirs.best, voters: theirs.voters, span: theirs.span, continuations: theirs.continuations.map((branch) => branch.symbols.join(''))}});
  });
}

for (const pair of reference.pairs) {
  memory.closeness(pair.first, pair.second).forEach((level, n) => {
    const theirs = pair.levels[n];
    if (level.width !== theirs.width || level.first !== theirs.first || level.second !== theirs.second || level.shared !== theirs.shared
      || !close(level.similarity, theirs.similarity, 1e-12)) failures.push({what: 'близость', first: pair.first, second: pair.second, width: level.width});
  });
}

process.stdout.write(JSON.stringify({failures, defaults: engine.DEFAULTS, checked: {see: reference.see.length, pairs: reference.pairs.length,
  normalise: reference.normalise.length, levels: memory.levels.length, codes: (reference.codes || []).length}}));
