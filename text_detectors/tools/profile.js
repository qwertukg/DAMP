// Профиль потока страницы: время этапов (по сообщениям progress), память после построения (массивы и куча после сборки
// мусора) и пик процесса.
//   node --expose-gc --max-old-space-size=8000 tools/profile.js <страница.html> <книга.txt> [k, 2]
'use strict';
(async () => {
const fs = require('fs');
const file = process.argv[2], k = Number(process.argv[4] || 2);
const page = fs.readFileSync(file, 'utf8'), a = page.indexOf('function workerMain(){');
let d = 0, i = a;
for (; i < page.length; i++) { if (page[i] === '{') d++; else if (page[i] === '}') { d--; if (d === 0) break; } }
const t0 = Date.now(), stages = new Map();
let peak = 0;
const scope = { onmessage: null };
const post = m => {
  if (m.type === 'progress') { if (!stages.has(m.stage)) stages.set(m.stage, Date.now()); peak = Math.max(peak, process.memoryUsage().rss); }
  if (m.type === 'built') scope.built = m;
};
new Function('postMessage', 'self', 'return (' + page.slice(a, i + 1).replace(/\bonmessage=/, 'self.onmessage=') + ')')(post, scope)();
const book = fs.readFileSync(process.argv[3], 'utf8').toLowerCase().replace(/\s+/g, ' ');
const chars = Array.from(book), symbols = [], index = new Map();
const text = Int32Array.from(chars, c => { if (!index.has(c)) { index.set(c, symbols.length); symbols.push(c); } return index.get(c); });
const SEPRULE = process.argv[5] === 'words', isSep = symbols.map(c => /^\s$/u.test(c));
let maxWord = 0; for (let i = 0, run = 0; i < text.length; i++) { run = isSep[text[i]] ? 0 : run + 1; if (run > maxWord) maxWord = run; }
const limit = SEPRULE ? 2 * maxWord - 1 : chars.length;
const widths = [1];
for (let s = 2; widths.at(-1) < limit; s *= 2) widths.push(s + 1);
const ranges = [];
for (const side of ['L', 'C', 'R']) for (const w of widths) ranges.push(side === 'L' ? [-w, 0] : side === 'R' ? [0, w] : [-(w - 1) / 2, (w - 1) / 2]);
global.gc && global.gc();
const before = process.memoryUsage();
const t1 = Date.now();
scope.onmessage({ data: { type: 'build', version: 1, k, text: process.env.PREFIX ? text.slice(0, Number(process.env.PREFIX)) : text, symbols, ranges, halvesStat: process.env.HALVES === '1' } });
const t2 = Date.now();
for (let r = 0; r < 3; r++) { global.gc(); await new Promise(res => setTimeout(res, 200)); }
const after = process.memoryUsage();
const MB = x => Math.round(x / 1048576);
const marks = [...stages.entries()].map(([s, t]) => [s, t]);
marks.push(['конец', t2]);
console.log('построение', ((t2 - t1) / 1000).toFixed(1), 'с:', marks.slice(0, -1).map(([s, t], k2) => s + ' ' + ((marks[k2 + 1][1] - t) / 1000).toFixed(1) + ' с').join(', '));
console.log('память после построения: куча', MB(after.heapUsed - before.heapUsed), 'МБ, массивы', MB(after.arrayBuffers - before.arrayBuffers), 'МБ; пик процесса', MB(peak), 'МБ');
const { type, version, ...rest } = scope.built; console.log('слоёв', widths.length, 'итог', JSON.stringify(rest));

})();