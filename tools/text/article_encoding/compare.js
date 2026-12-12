// Замер: наш способ против кодирования по статье на «Войне и мире».
//   node tools/text/article_encoding/compare.js data/text/browser/warandpeace.txt 3000 > data/text/article_encoding/compare-N.json
// Числа 2026-12-12 (3000 позиций): data/text/article_encoding/compare-1.json; страница с полосами — detectors-encoding-10.html.
'use strict';
const fs = require('fs');
const E = require('./encoders.js');

const raw = fs.readFileSync(process.argv[2], 'utf8').toLowerCase().replace(/\s+/g, ' ');
const text = Array.from(raw.slice(100000, 400000));
const N = Number(process.argv[3] || 3000);
const LAYERS = [1, 3, 5, 9, 17, 33];
const ours = E.makeOurs(LAYERS);
for (const c of text) ours.symbolBit(c);  // биты символов — в порядке появления, как на странице

let seed = 12345;
const rand = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) / 4294967296);
const ALPHABET = Array.from('абвгдеёжзийклмнопрстуфхцчшщъыьэюя');
const otherLetter = c => { let x; do x = ALPHABET[Math.floor(rand() * ALPHABET.length)]; while (x === c); return x; };
const isLetter = c => /\p{L}/u.test(c);

const encodings = [
  ['наш, биты', (t, i) => ours.binary(t, i)],
  ['наш, с высотами', (t, i) => ours.weighted(t, i)],
  ['статья: окно', (t, i) => E.articleWindow(t, i)],
  ['статья: слово, начало', (t, i) => E.articleWord(t, i, 'head')],
  ['статья: слово, конец', (t, i) => E.articleWord(t, i, 'tail')],
];
// Изменения текста у позиции i: новый текст и где теперь позиция.
const changes = [
  ['замена буквы на позиции', (t, i) => { const u = t.slice(); u[i] = otherLetter(t[i]); return [u, i]; }],
  ['замена буквы через 3', (t, i) => { const u = t.slice(); u[i + 3] = otherLetter(t[i + 3]); return [u, i]; }],
  ['перестановка двух соседних справа', (t, i) => { const u = t.slice(); [u[i + 1], u[i + 2]] = [u[i + 2], u[i + 1]]; return [u, i]; }],
  ['вставка буквы справа', (t, i) => { const u = t.slice(); u.splice(i + 1, 0, otherLetter('')); return [u, i]; }],
  ['пропуск буквы справа', (t, i) => { const u = t.slice(); u.splice(i + 1, 1); return [u, i]; }],
];

const places = [];
while (places.length < N) {
  const i = 1000 + Math.floor(rand() * (text.length - 2000));
  if (isLetter(text[i])) places.push(i);
}
// Окно текста вокруг позиции: быстрее, чем копировать всю книгу на каждое изменение.
const CUT = 200;
const result = encodings.map(([name]) => ({ name, ones: 0, codes: new Set(), sims: {} }));
for (const i of places) {
  const t = text.slice(i - CUT, i + CUT), at = CUT;
  const other = places[Math.floor(rand() * places.length)];
  const far = Math.abs(other - i) > 100 ? other : (other + 5000) % text.length;
  const tf = text.slice(far - CUT, far + CUT);
  const variants = changes.map(([name, f]) => [name, ...f(t, at)]);
  encodings.forEach(([, code], e) => {
    const r = result[e], base = code(t, at);
    r.ones += base.size;
    r.codes.add([...base.keys()].sort((a, b) => a - b).join(','));
    const add = (name, value) => { r.sims[name] = (r.sims[name] || 0) + value; };
    for (const [name, u, j] of variants) add(name, E.cosine(base, code(u, j)));
    add('соседняя позиция', E.cosine(base, code(t, at + 1)));
    add('случайное место', E.cosine(base, code(tf, CUT)));
  });
}
const columns = [...changes.map(c => c[0]), 'соседняя позиция', 'случайное место'];
console.log(JSON.stringify({
  positions: N, layers: LAYERS, window: E.WINDOW, bits: E.BITS,
  rows: result.map(r => ({
    name: r.name, density: r.ones / N / E.BITS, onesMean: r.ones / N, unique: r.codes.size / N,
    sims: Object.fromEntries(columns.map(c => [c, r.sims[c] / N])),
  })),
}, null, 1));
