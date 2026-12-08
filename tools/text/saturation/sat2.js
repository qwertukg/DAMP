'use strict';
// Второй уровень графа: символы — узлы первого уровня.
//
// Первый уровень — тот же граф, что в sat.js: путь плиток от буквы наружу (levels плиток), узлы с затуханием,
// новый узел только под принятым родителем. Он строится по всей памяти и замораживается.
// Каждая буква предъявляет свой символ: самый подробный принятый узел первого уровня, до которого спустилось её место.
// Второй уровень — тот же путь плиток, но плитки состоят из символов, взятых через stride букв:
// сама буква, затем по очереди вправо и влево 1, 1, 2 и 4 символа (при stride=4 охват ±32 буквы).
// Узел второго уровня = (родитель, набор символов плитки); правила хранения те же.
// Покрытие — доля бит отпечатка места, объяснённая всеми узлами, до которых место спустилось на обоих уровнях.
//
//   node tools/text/saturation/sat2.js <текст> ключ=значение ...
//     mem fresh from sample tau smin drop rate  — как в sat.js
//     levels=6       уровней первого графа
//     stride=4       шаг между символами второго уровня, в буквах
//     symdepth=99    символ — узел первого уровня не глубже этой глубины (меньше — грубее символы)
//     online=0       1 — второй уровень с настоящим забыванием и ростом по одному узлу
//     halves=0       1 — два графа второго уровня на половинах памяти (первый уровень общий)
//     out=файл.json
const fs = require('fs');
const args = Object.fromEntries(process.argv.slice(3).map(a => { const i = a.indexOf('='); return [a.slice(0, i), a.slice(i + 1)]; }));
const num = (k, d) => args[k] === undefined ? d : Number(args[k]);
const MEM = num('mem', 1600000), FRESH = num('fresh', 300000), FROM = num('from', 0), SAMPLE = num('sample', 2000);
const LEVELS = num('levels', 6), STRIDE = num('stride', 4), ONLINE = num('online', 0) === 1, HALVES = num('halves', 0) === 1;
const SYMDEPTH = num('symdepth', 99);
const TAU = num('tau', 250000), SMIN = num('smin', 1.5), DROP = num('drop', 0.5), RATE = num('rate', 16), RECENT = 50000;
const clock = () => Number(process.hrtime.bigint() / 1000000n); let t0 = clock();
const lap = label => { const t = clock(); console.error('  [' + label + ': ' + ((t - t0) / 1000).toFixed(1) + ' с]'); t0 = t; };

// ---------- текст
const NEED = FROM + MEM + FRESH + 200;
function readText(file, count) {
  const fd = fs.openSync(file, 'r'), size = fs.fstatSync(fd).size, want = Math.min(size, count * 4 + 16), buf = Buffer.allocUnsafe(want);
  fs.readSync(fd, buf, 0, want, 0); fs.closeSync(fd);
  return new TextDecoder('utf-8').decode(buf);
}
const text = readText(process.argv[2], NEED);
const code = new Int32Array(NEED); let n = 0;
for (const ch of text) { if (n >= NEED) break; code[n++] = ch.codePointAt(0); }
const freq = new Map(); for (let i = 0; i < n; i++) freq.set(code[i], (freq.get(code[i]) || 0) + 1);
const ranked = [...freq].sort((a, b) => b[1] - a[1]), alphabet = new Map(ranked.slice(0, 255).map(([c], i) => [c, i]));
const A = Math.min(ranked.length, 256), W = Math.ceil(A / 32), sym = new Int32Array(n);
for (let i = 0; i < n; i++) { const id = alphabet.get(code[i]); sym[i] = id === undefined ? 255 : id; }
const END = FROM + MEM, NEWEND = Math.min(n, END + FRESH);
let seed = 12345; const rnd32 = () => { seed ^= seed << 13; seed ^= seed >>> 17; seed ^= seed << 5; return seed >>> 0; };
const h1 = new Uint32Array(A), h2 = new Uint32Array(A); for (let a = 0; a < A; a++) { h1[a] = rnd32(); h2[a] = rnd32(); }
let s2 = 777; const rnd = () => { s2 = (Math.imul(s2, 1103515245) + 12345) >>> 0; return s2 / 4294967296; };
const pop = x => { x -= (x >>> 1) & 0x55555555; x = (x & 0x33333333) + ((x >>> 2) & 0x33333333); return (((x + (x >>> 4)) & 0x0F0F0F0F) * 0x01010101) >>> 24; };
const mean = a => a.length ? a.reduce((s, v) => s + v, 0) / a.length : 0;

// ---------- первый уровень: граф плиток букв с затуханием, растёт по одному узлу под принятым родителем
const ALL = [[2, 0], [2, -1], [2, 1], [2, -2], [3, 2], [3, -4], [5, 4], [5, -8]];
const TILES = ALL.slice(0, LEVELS), L1 = TILES.length, MULT = 4194304;
const RIGHT = [0, 1, 2, 4, 8], LEFT = [0, 1, 2, 4, 8];   // охват в буквах после стольких плиток вправо и влево
const keyStamp = new Int32Array(A); let stampNo = 0;
const bagKey = (letterAt, p, off, width) => { let a = 0, b = 0; stampNo++; for (let i = 0; i < width; i++) { const c = letterAt(p, off + i); if (keyStamp[c] !== stampNo) { keyStamp[c] = stampNo; a ^= h1[c]; b ^= h2[c]; } } return (a >>> 0) * 2097152 + ((b >>> 0) & 2097151); };
const clean = (p, o) => sym[p + o];
const first = (() => {
  const maps = TILES.map(() => new Map()); let cap = 1 << 20, nodes = 0;
  let cnt = new Int32Array(cap), str = new Float32Array(cap), last = new Int32Array(cap), parent = new Int32Array(cap), level = new Uint8Array(cap), key = new Float64Array(cap);
  const sweepEvery = Math.max(20000, Math.floor(TAU / 5));
  function grow() { cap *= 2; const g = a => { const b = new a.constructor(cap); b.set(a); return b; }; cnt = g(cnt); str = g(str); last = g(last); parent = g(parent); level = g(level); key = g(key); }
  function insert(q) {
    if (nodes + L1 + 2 > cap) grow();
    let node = 0;
    for (let j = 0; j < L1; j++) {
      const k = bagKey(clean, q, TILES[j][1], TILES[j][0]), mk = node + ':' + k; let child = maps[j].get(mk), created = false;
      if (child === undefined) {
        if (node !== 0 && str[node] < SMIN) break;
        child = ++nodes; maps[j].set(mk, child); cnt[child] = 0; str[child] = 0; last[child] = q; parent[child] = node; level[child] = j; key[child] = k; created = true;
      }
      node = child; cnt[node]++; str[node] = str[node] * Math.exp(-(q - last[node]) / TAU) + 1; last[node] = q;
      if (created) break;
    }
  }
  function sweep(now) {
    const fresh = new Int32Array(nodes + 1); let k = 0;
    for (let node = 1; node <= nodes; node++) { const p = parent[node]; fresh[node] = (p === 0 || fresh[p] > 0) && str[node] * Math.exp(-(now - last[node]) / TAU) >= DROP ? ++k : -1; }
    for (const m of maps) m.clear();
    for (let node = 1; node <= nodes; node++) {
      const id = fresh[node]; if (id < 0) continue; const p = parent[node] === 0 ? 0 : fresh[parent[node]], j = level[node];
      cnt[id] = cnt[node]; str[id] = str[node]; last[id] = last[node]; parent[id] = p; level[id] = j; key[id] = key[node]; maps[j].set(p + ':' + key[id], id);
    }
    nodes = k;
  }
  let next = FROM + 32 + sweepEvery;
  for (let q = FROM + 32; q < END - 32; q++) { insert(q); if (q >= next) { sweep(q); next = q + sweepEvery; } }
  sweep(END);
  let accepted = 0; for (let node = 1; node <= nodes; node++) if (str[node] * Math.exp(-(END - last[node]) / TAU) >= SMIN) accepted++;
  // символ места: самый подробный принятый узел, до которого оно спустилось (0 — ни одного), и его глубина
  const out = { id: 0, depth: 0 };
  function label(p, letterAt = clean) {
    let node = 0, depth = 0;
    for (; depth < L1 && depth < SYMDEPTH; depth++) {
      const child = maps[depth].get(node + ':' + bagKey(letterAt, p, TILES[depth][1], TILES[depth][0]));
      if (child === undefined || str[child] * Math.exp(-(END - last[child]) / TAU) < SMIN) break;
      node = child;
    }
    out.id = node; out.depth = depth; return out;
  }
  return { label, nodes: () => nodes, accepted };
})();
lap('первый уровень: узлов ' + first.nodes() + ', принятых ' + first.accepted);

// символы всех мест (память и новый текст) по замороженному первому уровню
const S = new Int32Array(n), D = new Uint8Array(n);
for (let p = FROM + 40; p < NEWEND - 40; p++) { const l = first.label(p); S[p] = l.id; D[p] = l.depth; }
lap('символы');

// ---------- второй уровень: плитки из символов через STRIDE букв
const T2 = [[0], [1], [-1], [2], [-2], [3, 4], [-3, -4], [5, 6, 7, 8], [-5, -6, -7, -8]].map(t => t.map(k => k * STRIDE));
const L2 = T2.length, REACH2 = 8 * STRIDE + 8;
const BAND = j => j < 1 ? 0 : j < 5 ? 1 : 2;            // зоны: сама буква (±2), до ±2 символов (±8 букв при шаге 4), дальше
const mix = (x, c) => { x = Math.imul(x ^ (x >>> 16), c); x ^= x >>> 13; x = Math.imul(x, 0x5BD1E995); return (x ^ (x >>> 15)) >>> 0; };
// набор символов плитки → пара чисел (порядок и повторы не важны)
function tileHash(symAt, p, offs, out) { let a = 0, b = 0; for (let i = 0; i < offs.length; i++) { const s = symAt(p, offs[i]); let dup = false; for (let k = 0; k < i; k++) if (symAt(p, offs[k]) === s) dup = true; if (!dup) { a = (a + mix(s + 1, 0x85EBCA6B)) >>> 0; b = (b + mix(s + 1, 0xC2B2AE35)) >>> 0; } } out[0] = a; out[1] = b; }
const symClean = (p, o) => S[p + o];
function makeGraph2(online) {
  let cap = 1 << 20, nodes = 0, origin = -1, peak = 0, sweeps = 0;
  const G = { cnt: new Int32Array(cap), str: new Float32Array(cap), last: new Int32Array(cap), parent: new Int32Array(cap), level: new Uint8Array(cap), ha: new Uint32Array(cap), hb: new Uint32Array(cap) };
  const map = new Map(), h = new Uint32Array(2);
  const keyOf = (node, a, b) => (mix(node ^ a, 0x9E3779B1) >>> 0) * 2097152 + (mix((node * 31 + b) >>> 0, 0x7F4A7C15) & 2097151);
  function grow() { cap *= 2; for (const k of Object.keys(G)) { const b = new G[k].constructor(cap); b.set(G[k]); G[k] = b; } }
  function insert(p, t) {
    if (nodes + L2 + 2 > cap) grow();
    if (origin < 0) origin = t;
    let node = 0;
    for (let j = 0; j < L2; j++) {
      tileHash(symClean, p, T2[j], h); const k = keyOf(node, h[0], h[1]); let child = map.get(k), created = false;
      if (child === undefined) {
        if (online && node !== 0 && G.str[node] < SMIN) break;
        child = ++nodes; map.set(k, child); G.cnt[child] = 0; G.str[child] = 0; G.last[child] = t; G.parent[child] = node; G.level[child] = j; G.ha[child] = h[0]; G.hb[child] = h[1]; created = true;
      }
      node = child; G.cnt[node]++; G.str[node] = G.str[node] * Math.exp(-(t - G.last[node]) / TAU) + 1; G.last[node] = t;
      if (online && created) break;
    }
    if (nodes > peak) peak = nodes;
  }
  function sweep(now) {
    const fresh = new Int32Array(nodes + 1); let k = 0;
    for (let node = 1; node <= nodes; node++) { const p = G.parent[node]; fresh[node] = (p === 0 || fresh[p] > 0) && G.str[node] * Math.exp(-(now - G.last[node]) / TAU) >= DROP ? ++k : -1; }
    map.clear();
    for (let node = 1; node <= nodes; node++) {
      const id = fresh[node]; if (id < 0) continue; const p = G.parent[node] === 0 ? 0 : fresh[G.parent[node]];
      G.cnt[id] = G.cnt[node]; G.str[id] = G.str[node]; G.last[id] = G.last[node]; G.parent[id] = p; G.level[id] = G.level[node]; G.ha[id] = G.ha[node]; G.hb[id] = G.hb[node];
      map.set(keyOf(p, G.ha[id], G.hb[id]), id);
    }
    nodes = k; sweeps++;
  }
  const rules = now => ({
    'Всё': node => G.cnt[node] >= 1,
    'Повторилось': node => G.cnt[node] >= 2,
    'Частое': node => G.cnt[node] >= Math.max(2, RATE * (now - origin) / 1e6),
    'Затухание': node => G.str[node] * Math.exp(-(now - G.last[node]) / TAU) >= SMIN,
  });
  function descend(symAt, p, stored, out) {
    let node = 0, depth = 0;
    for (; depth < L2; depth++) { tileHash(symAt, p, T2[depth], h); const child = map.get(keyOf(node, h[0], h[1])); if (child === undefined || !stored(child)) break; node = child; if (out) out[depth] = node; }
    return depth;
  }
  return { G, insert, sweep, rules, descend, keyOf, map, nodes: () => nodes, peak: () => peak, sweeps: () => sweeps };
}

// ---------- покрытие: какие буквы вокруг места объяснены узлами обоих уровней, и какая это доля бит отпечатка
const REACHES = [1, 2, 4, 8, 16, 32];
function bitsOf(p, known) {                              // known[o + 32] = 1, если буква на смещении o объяснена
  let bits = known[32] ? 1 : 0; const R = new Uint32Array(W), Lm = new Uint32Array(W), prevR = new Uint32Array(W), prevL = new Uint32Array(W); let d = 0;
  for (let j = 0; j < 6; j++) {
    if (j > 0) for (let k = 0; k < W; k++) bits += pop(prevR[k] | prevL[k]);          // C[j] = L[j-1] ∪ R[j-1]
    for (; d <= REACHES[j]; d++) { if (known[32 + d]) { const c = sym[p + d]; R[c >>> 5] |= 1 << (c & 31); } if (known[32 - d]) { const c = sym[p - d]; Lm[c >>> 5] |= 1 << (c & 31); } }
    for (let k = 0; k < W; k++) { bits += pop(R[k]) + pop(Lm[k]); prevR[k] = R[k]; prevL[k] = Lm[k]; }
  }
  return bits;
}
const ALLKNOWN = new Uint8Array(65).fill(1);
// место спускается на глубину depth2 во втором уровне; depths1(o) — глубина символа на смещении o
function coverOf(p, depth2, depthAt) {
  const known = new Uint8Array(65);
  for (let j = 0; j < depth2; j++) for (const off of T2[j]) {
    const d1 = depthAt(p, off), r = RIGHT[Math.ceil(d1 / 2)], l = LEFT[Math.floor(d1 / 2)];
    if (!d1) continue;
    for (let o = off - l; o <= off + r; o++) if (o >= -32 && o <= 32) known[o + 32] = 1;
  }
  return bitsOf(p, known) / bitsOf(p, ALLKNOWN);
}
const depthClean = (p, o) => D[p + o];
// помехи: буква за 3 слева (или соседняя) заменена либо выпала; символы вокруг места пересчитываются по испорченному тексту
let noiseLetter = 0;
const NOISE = {
  far: [(p, o) => o === -3 ? noiseLetter : sym[p + o], (p, o) => o <= -3 ? sym[p + o - 1] : sym[p + o]],
  near: [(p, o) => o === -1 ? noiseLetter : sym[p + o], (p, o) => o <= -1 ? sym[p + o - 1] : sym[p + o]],
};
function noisySymbols(p, letterAt) {                     // символы на всех нужных смещениях от места p при испорченном тексте
  const m = new Map();
  for (const tile of T2) for (const off of tile) m.set(off, first.label(p, (q, o) => letterAt(p, off + o)).id);
  return (q, o) => m.get(o);
}

const result = { text: process.argv[2], from: FROM, mem: MEM, fresh: NEWEND - END, sample: SAMPLE, levels: L2, levels1: L1, stride: STRIDE, symdepth: SYMDEPTH, mode: 'level2', buffer: 0, online: ONLINE, tau: TAU, smin: SMIN, drop: DROP, rate: RATE,
  first: { nodes: first.nodes(), accepted: first.accepted }, zones: [[0, 0], [1, 4], [5, 8]] };
const sweepEvery = Math.max(20000, Math.floor(TAU / 5));
if (!HALVES) {
  const g = makeGraph2(ONLINE), checkpoints = [];
  for (let c = MEM; c >= 100000; c = Math.floor(c / 2)) checkpoints.unshift(c);
  s2 = 4243; const newPlaces = []; for (let i = 0; i < SAMPLE; i++) newPlaces.push(END + REACH2 + 40 + Math.floor(rnd() * (NEWEND - END - 2 * REACH2 - 80)));
  let done = FROM + REACH2 + 40, nextSweep = done + sweepEvery; const report = [];
  for (const mark of checkpoints) {
    const now = FROM + mark;
    for (let q = done; q < now - REACH2 - 40; q++) { g.insert(q, q); if (ONLINE && q >= nextSweep) { g.sweep(q); nextSweep = q + sweepEvery; } }
    done = now - REACH2 - 40;
    const rules = g.rules(now), nodes = g.nodes(), G = g.G;
    s2 = 4242 + mark; const own = [], recent = [];
    for (let i = 0; i < SAMPLE; i++) own.push(FROM + REACH2 + 64 + Math.floor(rnd() * (mark - 2 * REACH2 - 128)));
    for (let i = 0; i < SAMPLE; i++) recent.push(now - REACH2 - 64 - Math.floor(rnd() * Math.min(RECENT, mark - 2 * REACH2 - 128)));
    const noisy = kind => NOISE[kind].map((fn, v) => own.map(p => { if (v === 0) { const o = sym[Math.floor(rnd() * n)], at = kind === 'far' ? -3 : -1; noiseLetter = o !== sym[p + at] ? o : (o + 1) % A; } return noisySymbols(p, fn); }));
    const noiseFar = noisy('far'), noiseNear = noisy('near');
    const row = { mark, nodes, peak: g.peak(), sweeps: g.sweeps(), merged: 0, buffer: 0, rules: {} };
    for (const [name, stored] of Object.entries(rules)) {
      const perLevel = new Int32Array(L2); let total = 0;
      for (let node = 1; node <= nodes; node++) if (stored(node)) { perLevel[G.level[node]]++; total++; }
      const bands = [0, 0, 0]; perLevel.forEach((v, j) => bands[BAND(j)] += v);
      const dNew = newPlaces.map(p => g.descend(symClean, p, stored)), dOwn = own.map(p => g.descend(symClean, p, stored)), dRecent = recent.map(p => g.descend(symClean, p, stored));
      const known = new Float64Array(L2); dNew.forEach(d => { for (let j = 0; j < d; j++) known[j]++; });
      const same = sets => mean(sets.map(set => mean(own.map((p, i) => {
        const a = new Int32Array(L2), b = new Int32Array(L2), da = g.descend(symClean, p, stored, a), db = g.descend(set[i], p, stored, b);
        if (!da) return 1; let k = 0; while (k < da && k < db && a[k] === b[k]) k++; return k / da; }))));
      row.rules[name] = { total, perLevel: [...perLevel], bands, depthNew: mean(dNew), depthOwn: mean(dOwn),
        // свой символ места (узел первого уровня) известен всегда, поэтому в покрытие идёт глубина не меньше 1
        covNew: mean(dNew.map((d, i) => coverOf(newPlaces[i], Math.max(1, d), depthClean))), covOwn: mean(dOwn.map((d, i) => coverOf(own[i], Math.max(1, d), depthClean))), covRecent: mean(dRecent.map((d, i) => coverOf(recent[i], Math.max(1, d), depthClean))),
        knownNew: [...known].map(v => v / SAMPLE), sameFar: same(noiseFar), sameNear: same(noiseNear) };
    }
    // для сравнения: покрытие одним первым уровнем (место спустилось только до своего символа)
    row.firstOnly = { covNew: mean(newPlaces.map(p => coverOf(p, 1, depthClean))), covOwn: mean(own.map(p => coverOf(p, 1, depthClean))) };
    report.push(row); lap('отметка ' + mark + ', узлов ' + nodes);
  }
  result.report = report;
} else {
  const half = Math.floor(MEM / 2);
  const build = (start, end) => { const g = makeGraph2(ONLINE); let next = start + sweepEvery; for (let q = start + REACH2 + 40; q < end - REACH2 - 40; q++) { g.insert(q, q); if (ONLINE && q >= next) { g.sweep(q); next = q + sweepEvery; } } return g; };
  const a = build(FROM, FROM + half), b = build(FROM + half, END);
  lap('два графа');
  const ra = a.rules(FROM + half), rb = b.rules(END), out = {};
  // у каждого узла первого графа ищем тот же путь во втором: идём от корня по уровням
  for (const name of Object.keys(ra)) {
    const sa = ra[name], sb = rb[name], total = [0, 0, 0], shared = [0, 0, 0], twin = new Int32Array(a.nodes() + 1).fill(-1); twin[0] = 0;
    for (let node = 1; node <= a.nodes(); node++) {
      const pa = a.G.parent[node]; if (pa !== 0 && twin[pa] === -2) { twin[node] = -2; continue; }   // родитель не хранится — не считаем
      if (!sa(node)) { twin[node] = -2; continue; }
      const j = a.G.level[node]; total[BAND(j)]++;
      const pb = twin[pa], other = pb >= 0 ? b.map.get(b.keyOf(pb, a.G.ha[node], a.G.hb[node])) : undefined;
      if (other !== undefined && sb(other)) { shared[BAND(j)]++; twin[node] = other; } else twin[node] = -1;
    }
    out[name] = { total, shared };
  }
  result.halves = out;
}
const json = JSON.stringify(result);
if (args.out) { fs.mkdirSync(require('path').dirname(args.out), { recursive: true }); fs.writeFileSync(args.out, json); } else console.log(json);
