// Отчёт страницы 26 (JavaScript) — тот же, что даёт команда report переноса на Kotlin: символы, текст, обучение, массивы
// памяти и ответы на позиции. Код берётся прямо из страницы: фоновый поток (workerMain) и расчётная часть главного
// потока (setText, configure, windowsAt — как в requestGraph).
//
//   node --max-old-space-size=8000 js_report.js <страница.html> --file <текст> [--normalise] [--from a --to b]
//        [--widths auto|"1 5 17"] [--k 2] [--tau x] [--near n] [--positions 40] [--keep-classes] [--dump] --out <отчёт.json>
'use strict';
const fs = require('fs');

const [pagePath, ...rest] = process.argv.slice(2);
const values = {}, flags = new Set();
for (let i = 0; i < rest.length;) {
  const a = rest[i];
  if (i + 1 < rest.length && !rest[i + 1].startsWith('--')) { values[a.slice(2)] = rest[i + 1]; i += 2; } else { flags.add(a.slice(2)); i++; }
}
const page = fs.readFileSync(pagePath, 'utf8');
function functionSource(name) {
  const a = page.indexOf('function ' + name + '(){');
  let d = 0, i = a;
  for (; i < page.length; i++) { if (page[i] === '{') d++; else if (page[i] === '}') { d--; if (d === 0) break; } }
  return page.slice(a, i + 1);
}
const box = [], scope = { onmessage: null };
new Function('postMessage', 'self', 'return (' + functionSource('workerMain').replace(/\bonmessage=/, 'self.onmessage=') + ')')(m => box.push(m), scope)();
const send = data => { box.length = 0; scope.onmessage({ data }); return box.filter(m => m.type !== 'progress'); };
const a = page.indexOf('// ===================================================================== хеш и символы');
const b = page.indexOf('// ===================================================================== фоновый поток');
const glyph = c => c;
const core = new Function('glyph', page.slice(a, b) + `
  return {symbols, setText, parseWidths, automaticWidths, configure, windowsAt,
    get text() { return text; }, get n() { return n; }, get ranges() { return ranges; }, get widths() { return widths; }};`)(glyph);

let value = fs.readFileSync(values.file, 'utf8');
if (flags.has('normalise')) value = String(value).toLowerCase().replace(/\s+/g, ' ');
let chars = Array.from(value);
const from = Math.min(Math.max(0, Number(values.from ?? 0)), chars.length), to = Math.min(Math.max(from, Number(values.to ?? chars.length)), chars.length);
chars = chars.slice(from, to);
core.setText(chars.join(''));
const n = core.n, text = core.text;
const spec = values.widths ?? 'auto';
core.configure(spec === 'auto' ? core.automaticWidths(n) : core.parseWidths(spec));
const widths = core.widths, ranges = core.ranges;
const msg = { type: 'build', version: 1, k: Number(values.k ?? 2), text: text.slice(), symbols: core.symbols.slice(), ranges, keepClasses: flags.has('keep-classes') };
if (values.tau !== undefined) msg.tau = Number(values.tau);
if (values.near !== undefined) msg.near = Number(values.near);
const built = send(msg)[0];
delete built.type; delete built.version;
const count = Number(values.positions ?? 40), positions = [];
if (n > 0) for (let r = 0; r < count; r++) {
  const i = Math.floor((r + 0.5) * n / count);
  const windows = core.windowsAt(i);
  // Как requestGraph страницы.
  const sides = [0, 1, 2].map(side => windows.filter(w => w.live && w.side === side).map(w => [w.start, w.end]));
  const lo = Math.max(0, i - built.reach - 1), hi = Math.min(n, i + built.reach + 2);
  const setSides = [0, 1, 2].map(side => windows.filter(w => w.live && w.side === side && widths[w.level] >= built.setsFrom).map(w => w.letters));
  const answer = send({ type: 'query', version: 1, req: 1, ctx: text.slice(lo, hi), offset: lo, sides, c0: text[i], setSides })[0];
  delete answer.type; delete answer.version; delete answer.req;
  positions.push({ i, windows: windows.map(w => [w.side, w.level, w.start, w.end, w.live, w.live ? w.letters : null]), answer });
}
let h = 2166136261;
for (const x of text) h = Math.imul(h ^ x, 16777619) >>> 0;
let dump = null;
if (flags.has('dump')) {
  dump = send({ type: 'dump' })[0];
  delete dump.type;
  const plain = x => ArrayBuffer.isView(x) ? Array.from(x) : Array.isArray(x) ? x.map(plain) : x && typeof x === 'object' ? Object.fromEntries(Object.entries(x).map(([k, v]) => [k, plain(v)])) : x;
  dump = plain(dump);
  if (!flags.has('keep-classes')) dump.classes = null;
}
const out = { symbols: core.symbols.slice(), n, textDigest: h, widths, built, dump, positions };
fs.writeFileSync(values.out, JSON.stringify(out, (k, v) => ArrayBuffer.isView(v) ? Array.from(v) : v));
