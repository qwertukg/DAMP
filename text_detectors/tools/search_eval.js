// Нечёткий поиск места (мера docs/DETECTORS_ENCODING.md, «Замеры»): код места с опечаткой сравнивается (косинус) с кодом
// того же места книги, 2·D соседних мест (±D) и R случайных (один набор на все запросы; места ближе D к верному не берутся).
//   node --expose-gc --max-old-space-size=8000 tools/search_eval.js <config.json> <книга.txt> [мест, 300]   (D=32, R=5000 —
//   переменными окружения)
// config: {"name": "...", "parts": [{"file": "<страница или поток>", "kind": "combo"|"sets"|"pairs", "k": 2, "minW": 1,
//   "maxW": 1e9, "weight": 1, "tau": …, "near": …}]}. combo — страница 26 (куски + наборы, вес наборов — из страницы),
//   sets — память наборов (страница 20), pairs — куски (24, 25). Код места — объединение найденных узлов всех частей (точно
//   или по близости не ниже 0.8; вес — сколько окон нашли узел × weight). Например, для базы:
//   {"name": "v26", "parts": [{"file": "text_detectors/detectors-encoding-26.html", "kind": "combo"}]}
// Опечатки — 5 видов (замена в позиции, замена через 3, перестановка двух соседних справа, вставка и пропуск справа).
// top1 — у верного места сходство больше, чем у всех кандидатов (при равенстве — доля); near2 — самое похожее место не
// дальше 2 от верного; ещё — среднее сходство с верным, с самым похожим соседом, с самым похожим случайным; время ответа.
'use strict';
const fs = require('fs');
const [configPath, bookPath, placesArg] = process.argv.slice(2);
const config = JSON.parse(fs.readFileSync(configPath, 'utf8'));
const PLACES = Number(placesArg || 300), D = Number(process.env.D || 32), R = Number(process.env.R || 5000), TAU = 0.8;

const raw = fs.readFileSync(bookPath, 'utf8').toLowerCase().replace(/\s+/g, ' ');
const chars = Array.from(raw), symbols = [], index = new Map();
const text = Int32Array.from(chars, c => { if (!index.has(c)) { index.set(c, symbols.length); symbols.push(c); } return index.get(c); });
const n = text.length, A = symbols.length;
const allWidths = [1];
for (let s = 2; allWidths.at(-1) < n; s *= 2) allWidths.push(s + 1);

function load(file) {
  const page = fs.readFileSync(file, 'utf8'), a0 = page.indexOf('function workerMain(){');
  let depth = 0, end0 = a0;
  for (; end0 < page.length; end0++) { if (page[end0] === '{') depth++; else if (page[end0] === '}') { depth--; if (depth === 0) break; } }
  const box = [], scope = { onmessage: null };
  new Function('postMessage', 'self', 'return (' + page.slice(a0, end0 + 1).replace(/\bonmessage=/, 'self.onmessage=') + ')')(m => box.push(m), scope)();
  return data => { box.length = 0; scope.onmessage({ data }); return box.filter(m => m.type !== 'progress'); };
}
// Места символов: есть ли символ в куске (для наборов длинных окон).
const occStart = new Int32Array(A + 1), occ = new Int32Array(n);
for (let i = 0; i < n; i++) occStart[text[i] + 1]++;
for (let c = 0; c < A; c++) occStart[c + 1] += occStart[c];
{ const fill = occStart.slice(0, A); for (let i = 0; i < n; i++) occ[fill[text[i]]++] = i; }
const hasIn = (c, s, e) => { if (s >= e) return false; let lo = occStart[c], hi = occStart[c + 1]; while (lo < hi) { const m = (lo + hi) >> 1; if (occ[m] < s) lo = m + 1; else hi = m; } return lo < occStart[c + 1] && occ[lo] < e; };
function patched(v) {
  const len = v.patch.length, shift = v.q - v.p - len, size = n - (v.q - v.p) + len;
  const at = k => k < v.p ? text[k] : k < v.p + len ? v.patch[k - v.p] : text[k + shift];
  const letters = (s, e) => {
    const out = new Set();
    if (e - s <= 600) { for (let k = s; k < e; k++) out.add(at(k)); return [...out].sort((x, y) => x - y); }
    for (let k = Math.max(s, v.p); k < Math.min(e, v.p + len); k++) out.add(at(k));
    const parts = [];
    if (s < Math.min(e, v.p)) parts.push([s, Math.min(e, v.p)]);
    if (Math.max(s, v.p + len) < e) parts.push([Math.max(s, v.p + len) + shift, e + shift]);
    for (const [x, y] of parts) for (let c = 0; c < A; c++) if (!out.has(c) && hasIn(c, x, y)) out.add(c);
    return [...out].sort((x, y) => x - y);
  };
  return { size, at, letters };
}
// Части: свой поток, свои слои.
const parts = config.parts.map(part => {
  const widths = allWidths.filter(w => w >= (part.minW || 1) && w <= (part.maxW || Infinity));
  const ranges = [];
  for (const side of ['L', 'C', 'R']) for (const w of widths) ranges.push(side === 'L' ? [-w, 0] : side === 'R' ? [0, w] : [-(w - 1) / 2, (w - 1) / 2]);
  const send = load(part.file), t0 = Date.now();
  global.gc && global.gc();
  const before = process.memoryUsage();
  const built = send({ type: 'build', version: 1, k: part.k || 2, text: text.slice(), symbols, ranges, tau: part.tau, near: part.near, qmax: part.qmax })[0];
  const seconds = (Date.now() - t0) / 1000;
  global.gc && global.gc();
  const after = process.memoryUsage();
  const mb = Math.round((after.arrayBuffers - before.arrayBuffers + after.heapUsed - before.heapUsed) / 1048576);
  return { ...part, widths, ranges, send, built, seconds, mb, nodes: built.nodes + (built.sets ? built.sets.nodes : 0) };
});
const BOOK = { p: 0, q: 0, patch: [] };
function sidesAt(part, v, i, spans) {
  const t = patched(v), out = [[], [], []], L = part.widths.length;
  for (let side = 0; side < 3; side++) {
    let ps = -1, pe = -1;
    for (let lv = 0; lv < L; lv++) {
      const [l, r] = part.ranges[side * L + lv], s = Math.max(0, i + l), e = Math.min(t.size, i + r + 1);
      if (s === ps && e === pe) continue;
      ps = s; pe = e;
      out[side].push(spans ? [s, e] : t.letters(s, e));
    }
  }
  return out;
}
let queries = 0, queryMs = 0;
function code(v, i) {
  const m = new Map();
  for (const [pi, part] of parts.entries()) {
    const t = patched(v), q0 = Date.now();
    let answer;
    if (part.kind === 'combo') {
      // одна страница, две памяти: куски — все окна, наборы — окна шире порога наборов (setsFrom из built)
      const lo = Math.max(0, i - part.built.reach - 1), hi = Math.min(t.size, i + part.built.reach + 2), ctx = new Int32Array(hi - lo);
      for (let q = lo; q < hi; q++) ctx[q - lo] = t.at(q);
      const wideIdx = part.widths.map(w => w >= part.built.setsFrom);
      const spans = sidesAt(part, v, i, true), sets = sidesAt(part, v, i, false);
      // окна, совпавшие с нижним, выкинуты в sidesAt одинаково; широкие — по ширине их слоя
      const setSides = [0, 1, 2].map(side => { const L = part.widths.length, keep = []; let ps = -1, pe = -1, k = 0;
        for (let lv = 0; lv < L; lv++) { const [l, r] = part.ranges[side * L + lv], s = Math.max(0, i + l), e = Math.min(t.size, i + r + 1); if (s === ps && e === pe) continue; ps = s; pe = e; if (wideIdx[lv]) keep.push(sets[side][k]); k++; }
        return keep; });
      answer = part.send({ type: 'query', version: 1, req: 1, ctx, offset: lo, sides: spans, c0: t.at(i), setSides })[0];
      queryMs += Date.now() - q0; queries++;
      for (const list of answer.results) for (const r of list) if (r && r.id >= 0 && (r.exact || r.cos >= TAU)) { const key = pi + ':' + r.id; m.set(key, (m.get(key) || 0) + (part.weight || 1)); }
      if (answer.sets) for (const list of answer.sets.results) for (const r of list) if (r && r.id >= 0 && (r.exact || r.cos >= TAU)) { const key = pi + 's:' + r.id; m.set(key, (m.get(key) || 0) + part.built.setsWeight); }
      continue;
    }
    if (part.kind === 'sets') answer = part.send({ type: 'query', version: 1, req: 1, c0: t.at(i), sides: sidesAt(part, v, i, false) })[0];
    else {
      const lo = Math.max(0, i - part.built.reach - 1), hi = Math.min(t.size, i + part.built.reach + 2), ctx = new Int32Array(hi - lo);
      for (let q = lo; q < hi; q++) ctx[q - lo] = t.at(q);
      answer = part.send({ type: 'query', version: 1, req: 1, ctx, offset: lo, sides: sidesAt(part, v, i, true) })[0];
    }
    queryMs += Date.now() - q0; queries++;
    for (const list of answer.results) for (const r of list) if (r && r.id >= 0 && (r.exact || r.cos >= TAU)) {
      const key = pi + ':' + r.id;
      m.set(key, (m.get(key) || 0) + (part.weight || 1));
    }
  }
  return m;
}
const cosine = (x, y) => { let d = 0, a = 0, b = 0; for (const [k, v] of x) { a += v * v; const u = y.get(k); if (u) d += v * u; } for (const v of y.values()) b += v * v; return a && b ? d / Math.sqrt(a * b) : 0; };

let seed = 2026;
const rand = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) / 4294967296);
const letterIds = symbols.map((c, k) => /\p{L}/u.test(c) ? k : -1).filter(k => k >= 0);
const other = c => { let x; do x = letterIds[Math.floor(rand() * letterIds.length)]; while (x === c); return x; };
const changes = [
  ['замена буквы на позиции', i => ({ p: i, q: i + 1, patch: [other(text[i])] })],
  ['замена буквы через 3', i => ({ p: i + 3, q: i + 4, patch: [other(text[i + 3])] })],
  ['перестановка двух соседних справа', i => ({ p: i + 1, q: i + 3, patch: [text[i + 2], text[i + 1]] })],
  ['вставка буквы справа', i => ({ p: i + 1, q: i + 1, patch: [other(-1)] })],
  ['пропуск буквы справа', i => ({ p: i + 1, q: i + 2, patch: [] })],
];
const places = [];
while (places.length < PLACES) { const i = 1000 + Math.floor(rand() * (n - 2000)); if (letterIds.includes(text[i])) places.push(i); }
const stats = Object.fromEntries(changes.map(([name]) => [name, { top1: 0, near2: 0, simTrue: 0, simNeighbour: 0, simRandom: 0 }]));
const t0 = Date.now();
// Случайные места — общие для всех запросов (R штук).
const pool = [];
for (let r = 0; r < R; r++) { const at = 1000 + Math.floor(rand() * (n - 2000)); pool.push({ d: Infinity, at, c: code(BOOK, at) }); }
for (const i of places) {
  const truth = code(BOOK, i), cand = [...pool];
  for (let d = -D; d <= D; d++) if (d) cand.push({ d, c: code(BOOK, i + d) });
  for (const [name, f] of changes) {
    const q = code(f(i), i), sTrue = cosine(q, truth), st = stats[name];
    let best = -1, bestD = 0, ties = 0, bestNeighbour = 0, bestRandom = 0;
    for (const x of cand) {
      if (x.d === Infinity && Math.abs(x.at - i) <= D) continue;
      const s = cosine(q, x.c);
      if (x.d === Infinity) bestRandom = Math.max(bestRandom, s); else bestNeighbour = Math.max(bestNeighbour, s);
      if (s > best + 1e-12) { best = s; bestD = x.d; ties = 0; } else if (Math.abs(s - best) <= 1e-12) ties++;
    }
    if (sTrue > best + 1e-12) st.top1++;
    else if (Math.abs(sTrue - best) <= 1e-12) st.top1 += 1 / (ties + 2);
    if (sTrue >= best - 1e-12 || Math.abs(bestD) <= 2) st.near2++;
    st.simTrue += sTrue; st.simNeighbour += bestNeighbour; st.simRandom += bestRandom;
  }
}
const per = Object.fromEntries(Object.entries(stats).map(([k, v]) => [k, Object.fromEntries(Object.entries(v).map(([a, b]) => [a, b / PLACES]))]));
const mean = f => Object.values(per).reduce((a, v) => a + v[f], 0) / changes.length;
console.log(JSON.stringify({ name: config.name, places: PLACES, D, R, top1: mean('top1'), near2: mean('near2'), simTrue: mean('simTrue'), simNeighbour: mean('simNeighbour'), simRandom: mean('simRandom'),
  per, parts: parts.map(p => ({ file: p.file.split(/[\\/]/).pop(), kind: p.kind, k: p.k || 2, minW: p.minW || 1, maxW: p.maxW || null, weight: p.weight || 1, layers: p.widths.length, nodes: p.nodes, mb: p.mb, seconds: p.seconds })),
  msPerQuery: queryMs / queries, seconds: (Date.now() - t0) / 1000 }));
