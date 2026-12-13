// Сервер страницы 27 (Kotlin) против страницы 26 (JavaScript): то, что страница 26 считала сама, а страница 27 берёт с
// сервера, — побитно то же. Сервер — с merge=0 (без ссылок на близкие, как версия 26).
//   node server_check.js <reference/detectors-encoding-26.html> <адрес сервера> <текст.txt> [--normalise] [--from a --to b]
//        [--widths "1 5 17"] [--k 2] [--positions 40] [--half 12]
// Сверяется у каждой позиции: окна (сторона, слой, имя, место, ширина, живое ли, повтор какого окна), набор букв окна и
// сколько раз каждая буква в окне, какие буквы окна не показываются (повторы), сколько окон зажгли каждый символ, бит
// каждого символа, ответ памяти (куски и наборы в одном виде, как mergeAnswer страницы 26). Итог — JSON в stdout.
'use strict';
const fs = require('fs');
const [pagePath, base, textPath, ...rest] = process.argv.slice(2);
const values = {}, flags = new Set();
for (let i = 0; i < rest.length;) { const a = rest[i]; if (i + 1 < rest.length && !rest[i + 1].startsWith('--')) { values[a.slice(2)] = rest[i + 1]; i += 2; } else { flags.add(a.slice(2)); i++; } }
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
const core = new Function('glyph', page.slice(a, b) + `
  return {symbols, symbolBit, setText, parseWidths, automaticWidths, configure, windowsAt, nearest, countIn, litCounts,
    get text() { return text; }, get n() { return n; }, get ranges() { return ranges; }, get widths() { return widths; }, get groups() { return groups; }};`)(c => c);

let value = fs.readFileSync(textPath, 'utf8');
if (flags.has('normalise')) value = String(value).toLowerCase().replace(/\s+/g, ' ');
let chars = Array.from(value);
const from = Number(values.from ?? 0), to = Math.min(chars.length, Number(values.to ?? chars.length));
value = chars.slice(from, to).join('');
core.setText(value);
const n = core.n, text = core.text, spec = values.widths ?? 'auto', k = Number(values.k ?? 2), half = Number(values.half ?? 12);
core.configure(spec === 'auto' ? core.automaticWidths(n) : core.parseWidths(spec));
const widths = core.widths, ranges = core.ranges, groups = core.groups;
const built = send({ type: 'build', version: 1, k, text: text.slice(), symbols: core.symbols.slice(), ranges })[0];
// Бит символа — как у страницы (символы — по первому появлению в этом тексте).
const bits = core.symbols.map(c => core.symbolBit(c));
// Ответ двух памятей в один — как mergeAnswer страницы 26.
const SET_ID = 1 << 29;
function mergeAnswer(msg, windows) {
  if (!msg.sets) return { results: msg.results, nodes: msg.nodes, checks: msg.checks };
  const results = [0, 1, 2].map(side => {
    let j = 0;
    return windows.filter(w => w.live && w.side === side).map((w, idx) => {
      if (widths[w.level] < built.setsFrom) return msg.results[side][idx];
      const r = msg.sets.results[side][j++];
      return r && r.id >= 0 ? { ...r, id: SET_ID + r.id } : r;
    });
  });
  const setNodes = msg.sets.nodes.map(x => ({ ...x, id: SET_ID + x.id, parts: x.lower >= 0 ? [SET_ID + x.lower] : [], chunk: null, length: x.letters.length, set: true }));
  const byId = new Map(setNodes.map(x => [x.id, x]));
  for (const x of setNodes) { const d = x.parts.length ? byId.get(x.parts[0]) : null, baseSet = new Set(d ? d.letters : []); x.own = x.letters.filter(c => !baseSet.has(c)); }
  return { results, nodes: [...msg.nodes, ...setNodes], checks: msg.checks };
}
function expected(i) {
  const windows = core.windowsAt(i), lo = i - half, hi = i + half + 1, out = [];
  for (const w of windows) {
    const j = w.j, item = { side: w.side, level: w.level, name: groups[j], start: w.start, end: w.end, width: ranges[j][1] - ranges[j][0] + 1, live: w.live };
    if (!w.live) item.duplicateOf = w.duplicateOf;
    else {
      item.letters = w.letters;
      item.counts = w.letters.map(c => core.countIn(c, w.start, w.end));
      const hidden = [];
      for (let q = Math.max(w.start, lo); q < Math.min(w.end, hi); q++) if (q !== i && !core.nearest(text[q], q, i, w.start, w.end)) hidden.push(q);
      item.hidden = hidden;
    }
    out.push(item);
  }
  const lit = [...core.litCounts(windows)].map(([c, m]) => [c, m]);
  const sides = [0, 1, 2].map(side => windows.filter(w => w.live && w.side === side).map(w => [w.start, w.end]));
  const lo2 = Math.max(0, i - built.reach - 1), hi2 = Math.min(n, i + built.reach + 2);
  const setSides = [0, 1, 2].map(side => windows.filter(w => w.live && w.side === side && widths[w.level] >= built.setsFrom).map(w => w.letters));
  const msg = send({ type: 'query', version: 1, req: 1, ctx: text.slice(lo2, hi2), offset: lo2, sides, c0: text[i], setSides })[0];
  return { windows: out, lit, answer: mergeAnswer(msg, windows) };
}
function same(x, y, path, out) {
  if (out.length >= 10) return;
  if (typeof x === 'number' && typeof y === 'number') { if (x !== y) out.push(path + ': ' + x + ' ≠ ' + y); return; }
  if (Array.isArray(x) || ArrayBuffer.isView(x)) {
    const X = Array.from(x), Y = Array.isArray(y) ? y : null;
    if (!Y || X.length !== Y.length) { out.push(path + ': длина ' + X.length + ' ≠ ' + (Y ? Y.length : typeof y)); return; }
    X.forEach((v, i) => same(v, Y[i], path + '[' + i + ']', out)); return;
  }
  if (x && typeof x === 'object') {
    if (!y || typeof y !== 'object') { out.push(path + ': объект ≠ ' + JSON.stringify(y)); return; }
    const kx = Object.keys(x).filter(k => x[k] !== undefined).sort(), ky = Object.keys(y).sort();
    if (kx.join() !== ky.join()) { out.push(path + ': ключи ' + kx + ' ≠ ' + ky); return; }
    for (const key of kx) same(x[key], y[key], path + '.' + key, out); return;
  }
  if (x !== y) out.push(path + ': ' + JSON.stringify(x) + ' ≠ ' + JSON.stringify(y));
}
(async () => {
  const post = await (await fetch(base + '/api/text?k=' + k + '&merge=0&widths=' + encodeURIComponent(spec), { method: 'POST', body: value })).json();
  const problems = [];
  same(core.symbols, post.symbols, 'символы', problems);
  same(bits, post.bits, 'биты', problems);
  same(widths, post.widths, 'ширины', problems);
  same(groups, post.groups, 'имена слоёв', problems);
  for (;;) { const st = await (await fetch(base + '/api/status?version=' + post.version)).json(); if (st.state !== 'building') { if (st.state !== 'ready') problems.push('сервер: ' + st.state + ' ' + st.stage); break; } await new Promise(r => setTimeout(r, 200)); }
  const count = Number(values.positions ?? 40);
  let checked = 0;
  for (let r = 0; r < count && n > 0; r++) {
    const i = Math.floor((r + 0.5) * n / count);
    const got = await (await fetch(base + '/api/view?version=' + post.version + '&pos=' + i + '&half=' + half)).json();
    const want = expected(i), here = [];
    same(want.windows, got.windows, 'позиция ' + i + ' окна', here);
    same(want.lit, got.lit, 'позиция ' + i + ' символы окон', here);
    same(JSON.parse(JSON.stringify(want.answer)), got.answer, 'позиция ' + i + ' ответ', here);
    checked++;
    problems.push(...here);
    if (problems.length >= 10) break;
  }
  console.log(JSON.stringify({ ok: problems.length === 0, positions: checked, n, problems }));
})();
