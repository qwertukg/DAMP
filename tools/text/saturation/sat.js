'use strict';
// Тест текстового графа без предсказания: насыщение, иерархия абстракций, память.
//
// Граф — вложенные общие части двусторонних отпечатков. Отпечаток места — путь плиток от буквы наружу,
// по очереди вправо и влево (2, 2, 3, 5, 9, 17 букв в каждую сторону, охват ±32). Узел = (родитель, плитка):
// общая часть всех мест, у которых первые k плиток одинаковы. Место не хранится — оно спускается по узлам.
//
//   node tools/text/saturation/sat.js <текст> ключ=значение ...
//     mem=1600000    сколько символов кладётся в память (отметки — mem, mem/2, … до 100 тыс.)
//     fresh=300000   сколько символов после памяти считается новым текстом
//     from=0         с какого символа файла начинать
//     sample=2000    сколько мест в каждой выборке
//     levels=12      сколько плиток пути идёт в граф (12 — весь охват, 8 — до ±8 букв)
//     mode=exact|and and — широкая плитка может отличаться на несколько букв, узел оставляет общую часть (побитовое И)
//     slack=5:1,9:1,17:2   для mode=and: сколько букв плитки данной ширины может не совпасть
//     sides=0        1 — вместо одного общего пути две иерархии: путь вправо и путь влево, место — их пара
//     buffer=0       буфер эпизодов: столько последних мест хранится целиком отдельно от графа
//     online=0       1 — слабые узлы удаляются по ходу чтения (сила ниже drop)
//     grow=0         1 — новый узел заводится только под принятым родителем (сила ≥ smin) и не больше одного на место
//     tau=250000 smin=1.5 drop=0.5   затухание: сила узла гаснет в e раз за tau символов; узел считается хранимым при силе ≥ smin
//     rate=16        правило «частое»: не реже rate раз на миллион символов
//     halves=0       1 — вместо отметок строятся два графа на половинах памяти и сравниваются хранимые узлы
//     out=файл.json  куда писать результат (иначе в stdout)
const fs = require('fs');
const args = Object.fromEntries(process.argv.slice(3).map(a => { const i = a.indexOf('='); return [a.slice(0, i), a.slice(i + 1)]; }));
const num = (k, d) => args[k] === undefined ? d : Number(args[k]);
const MEM = num('mem', 1600000), FRESH = num('fresh', 300000), FROM = num('from', 0), SAMPLE = num('sample', 2000);
const LEVELS = num('levels', 12), MODE = args.mode || 'exact', BUFFER = num('buffer', 0), ONLINE = num('online', 0) === 1, HALVES = num('halves', 0) === 1;
const GROW = num('grow', 0) === 1, SIDES = num('sides', 0) === 1;
const TAU = num('tau', 250000), SMIN = num('smin', 1.5), DROP = num('drop', 0.5), RATE = num('rate', 16);
const SLACK = Object.assign({ 2: 0, 3: 0, 5: 1, 9: 1, 17: 2 }, Object.fromEntries((args.slack || '').split(',').filter(Boolean).map(s => s.split(':').map(Number))));
const RECENT = 50000;                                  // «свежее своё» — места из последних RECENT символов памяти
const clock = () => Number(process.hrtime.bigint() / 1000000n); let t0 = clock();
const lap = label => { const t = clock(); console.error('  [' + label + ': ' + ((t - t0) / 1000).toFixed(1) + ' с]'); t0 = t; };

// ---------- текст: берём нужный кусок файла, символы нумеруются по частоте (255 частых, остальные — один номер)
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
if (n < FROM + MEM + 2000) throw new Error('текста мало: ' + n + ' символов');
const END = FROM + MEM, NEWEND = Math.min(n, END + FRESH);
let seed = 12345; const rnd32 = () => { seed ^= seed << 13; seed ^= seed >>> 17; seed ^= seed << 5; return seed >>> 0; };
const h1 = new Uint32Array(A), h2 = new Uint32Array(A); for (let a = 0; a < A; a++) { h1[a] = rnd32(); h2[a] = rnd32(); }
let s2 = 777; const rnd = () => { s2 = (Math.imul(s2, 1103515245) + 12345) >>> 0; return s2 / 4294967296; };
const pop = x => { x -= (x >>> 1) & 0x55555555; x = (x & 0x33333333) + ((x >>> 2) & 0x33333333); return (((x + (x >>> 4)) & 0x0F0F0F0F) * 0x01010101) >>> 24; };

// ---------- плитки и словарь окон (имя набора букв для каждой ширины; это кодировка, не память)
const ALL = [[2, 0], [2, -1], [2, 1], [2, -2], [3, 2], [3, -4], [5, 4], [5, -8], [9, 8], [9, -16], [17, 16], [17, -32]];   // [ширина, начало от буквы]
const TILES = ALL.slice(0, LEVELS), L = TILES.length, MULT = 4194304;
const BAND = j => j < 4 ? 0 : j < 8 ? 1 : 2;
const win = {};
for (const width of [...new Set(TILES.map(t => t[0]))]) {
  const starts = n - width + 1, ids = new Int32Array(starts), dict = new Map(), counts = new Int32Array(A), maskList = [], sizeList = [];
  let a = 0, b = 0, size = 0, left = FROM, right = FROM;
  for (let s = FROM; s < starts; s++) {
    while (right < s + width) { const c = sym[right++]; if (counts[c]++ === 0) { a ^= h1[c]; b ^= h2[c]; size++; } }
    while (left < s) { const c = sym[left++]; if (--counts[c] === 0) { a ^= h1[c]; b ^= h2[c]; size--; } }
    const key = (a >>> 0) * 2097152 + ((b >>> 0) & 2097151);
    let id = dict.get(key);
    if (id === undefined) { id = dict.size; dict.set(key, id); const m = new Uint32Array(W); for (let i = s; i < s + width; i++) { const c = sym[i]; m[c >>> 5] |= 1 << (c & 31); } maskList.push(m); sizeList.push(size); }
    ids[s] = id;
  }
  if (dict.size >= MULT) throw new Error('словарь окон шириной ' + width + ' слишком велик');
  const masks = new Uint32Array(dict.size * W); maskList.forEach((m, i) => masks.set(m, i * W));
  win[width] = { ids, dict, masks, sizes: Uint8Array.from(sizeList) };
}
lap('словарь окон');

// ---------- граф
function makeGraph(mode, online, TL) {
  const LL = TL.length;
  let cap = 1 << 20;
  const G = { tile: new Int32Array(cap), cnt: new Int32Array(cap), parent: new Int32Array(cap), sib: new Int32Array(cap), kid: new Int32Array(cap),
    level: new Uint8Array(cap), str: new Float32Array(cap), last: new Int32Array(cap), pat: mode === 'and' ? new Uint32Array(cap * W) : null, psize: mode === 'and' ? new Uint8Array(cap) : null };
  const maps = TL.map(() => new Map()); let nodes = 0, merged = 0, peak = 0, sweeps = 0, origin = -1;   // origin — с какого символа граф начал читать
  function grow() {
    cap *= 2;
    for (const k of Object.keys(G)) if (G[k]) { const b = new G[k].constructor(k === 'pat' ? cap * W : cap); b.set(G[k]); G[k] = b; }
  }
  function near(node, j, mask, msize, stored) {         // ребёнок, чья плитка почти та же: общих букв ≥ max(размеров) − допуск
    const slack = SLACK[TL[j][0]] || 0; let best = 0, bestShared = -1;
    for (let child = G.kid[node]; child; child = G.sib[child]) {
      if (stored && !stored(child)) continue;
      let shared = 0; const base = child * W;
      for (let k = 0; k < W; k++) shared += pop(mask[k] & G.pat[base + k]);
      if (shared >= 1 && shared >= Math.max(msize, G.psize[child]) - slack && shared > bestShared) { bestShared = shared; best = child; }
    }
    return best;
  }
  function insert(q, t) {
    if (nodes + LL + 2 > cap) grow();
    if (origin < 0) origin = t;
    let node = 0;
    for (let j = 0; j < LL; j++) {
      const width = TL[j][0], w = win[width], id = w.ids[q + TL[j][1]], key = node * MULT + id;
      let child = maps[j].get(key);
      if (child === undefined && mode === 'and' && SLACK[width] > 0) {
        const mask = w.masks.subarray(id * W, id * W + W), found = near(node, j, mask, w.sizes[id], null);
        if (found) { child = found; maps[j].set(key, child); merged++; let z = 0; for (let k = 0; k < W; k++) { G.pat[child * W + k] &= mask[k]; z += pop(G.pat[child * W + k]); } G.psize[child] = z; }
      }
      let created = false;
      if (child === undefined) {
        if (GROW && node !== 0 && G.str[node] < SMIN) break;      // родитель ещё не принят — глубже не растём
        created = true;
        child = ++nodes; maps[j].set(key, child); G.tile[child] = id; G.level[child] = j; G.parent[child] = node; G.sib[child] = G.kid[node]; G.kid[node] = child;
        G.cnt[child] = 0; G.str[child] = 0; G.last[child] = t; G.kid[child] = 0;
        if (G.pat) { G.pat.set(w.masks.subarray(id * W, id * W + W), child * W); G.psize[child] = w.sizes[id]; }
      }
      node = child; G.cnt[node]++;
      G.str[node] = G.str[node] * Math.exp(-(t - G.last[node]) / TAU) + 1; G.last[node] = t;
      if (GROW && created) break;                                  // один новый узел на место
    }
    if (nodes > peak) peak = nodes;
  }
  // забывание по ходу: узлы, чья сила упала ниже drop, удаляются вместе с потомками; остальные перенумеровываются
  function sweep(now) {
    const fresh = new Int32Array(nodes + 1); let k = 0;
    for (let node = 1; node <= nodes; node++) {
      const p = G.parent[node];
      if ((p === 0 || fresh[p] > 0) && G.str[node] * Math.exp(-(now - G.last[node]) / TAU) >= DROP) fresh[node] = ++k; else fresh[node] = -1;
    }
    for (const m of maps) m.clear();
    for (let i = 0; i <= k; i++) G.kid[i] = 0;
    for (let node = 1; node <= nodes; node++) {
      const id = fresh[node]; if (id < 0) continue;
      const p = G.parent[node] === 0 ? 0 : fresh[G.parent[node]], j = G.level[node];
      G.tile[id] = G.tile[node]; G.cnt[id] = G.cnt[node]; G.level[id] = j; G.str[id] = G.str[node]; G.last[id] = G.last[node]; G.parent[id] = p;
      if (G.pat) { for (let x = 0; x < W; x++) G.pat[id * W + x] = G.pat[node * W + x]; G.psize[id] = G.psize[node]; }
      G.sib[id] = G.kid[p]; G.kid[p] = id; maps[j].set(p * MULT + G.tile[id], id);
    }
    nodes = k; sweeps++;
  }
  const rules = now => ({
    'Всё': node => G.cnt[node] >= 1,
    'Повторилось': node => G.cnt[node] >= 2,
    'Частое': node => G.cnt[node] >= Math.max(2, RATE * (now - origin) / 1e6),
    'Затухание': node => G.str[node] * Math.exp(-(now - G.last[node]) / TAU) >= SMIN,
  });
  // спуск места: tiles[j] = {id, mask, size}; tolerant — если точной плитки нет, взять ребёнка с плиткой, отличающейся не больше чем на букву
  function descend(tiles, stored, tolerant, out) {
    let node = 0, depth = 0;
    for (; depth < LL; depth++) {
      const t = tiles[depth]; let child = t.id >= 0 ? maps[depth].get(node * MULT + t.id) : undefined;
      if (child !== undefined && !stored(child)) child = undefined;
      if (child === undefined && mode === 'and' && SLACK[TL[depth][0]] > 0) { const f = near(node, depth, t.mask, t.size, stored); if (f) child = f; }
      if (child === undefined && tolerant && depth > 0) {
        let best = 0, bestShared = -1; const w = win[TL[depth][0]];
        for (let c = G.kid[node]; c; c = G.sib[c]) {
          if (!stored(c)) continue;
          const base = G.tile[c] * W; let shared = 0; for (let k = 0; k < W; k++) shared += pop(t.mask[k] & w.masks[base + k]);
          if (shared >= 1 && shared >= Math.max(t.size, w.sizes[G.tile[c]]) - 1 && shared > bestShared) { bestShared = shared; best = c; }
        }
        if (best) child = best;
      }
      if (child === undefined) break;
      node = child; if (out) out[depth] = node;
    }
    return depth;
  }
  return { G, insert, sweep, descend, rules, maps, online, nodes: () => nodes, merged: () => merged, peak: () => peak, sweeps: () => sweeps };
}

// ---------- плитки места (letterAt — какая буква стоит на смещении o; так задаются помехи)
const keyStamp = new Int32Array(A); let stampNo = 0;
function tilesOf(p, letterAt, list = TILES) {
  return list.map(([width, off]) => {
    const mask = new Uint32Array(W); let a = 0, b = 0, size = 0; stampNo++;
    for (let i = 0; i < width; i++) { const c = letterAt(p, off + i); if (keyStamp[c] !== stampNo) { keyStamp[c] = stampNo; a ^= h1[c]; b ^= h2[c]; size++; mask[c >>> 5] |= 1 << (c & 31); } }
    const id = win[width].dict.get((a >>> 0) * 2097152 + ((b >>> 0) & 2097151));
    return { id: id === undefined ? -1 : id, mask, size };
  });
}
const clean = (p, o) => sym[p + o];
let noiseLetter = 0;
const NOISE = {
  far: [(p, o) => o === -3 ? noiseLetter : sym[p + o], (p, o) => o <= -3 ? sym[p + o - 1] : sym[p + o]],     // за 3 буквы: замена и пропуск
  near: [(p, o) => o === -1 ? noiseLetter : sym[p + o], (p, o) => o <= -1 ? sym[p + o - 1] : sym[p + o]],    // рядом с буквой: замена и пропуск
};
// какая доля бит отпечатка (L, C, R на слоях 1…33) содержится в узле: считается по плиткам, вошедшим в узел;
// если узел хранит не всю плитку, а общую часть (режим «И»), в счёт идут только буквы общей части
function tileMasks(p) { return ALL.map(([width, off]) => { const m = new Uint32Array(W); for (let i = 0; i < width; i++) { const c = sym[p + off + i]; m[c >>> 5] |= 1 << (c & 31); } return m; }); }
function patternBits(right, left) {                    // right и left — наборы букв вошедших плиток, по порядку от буквы
  const cum = list => { const out = [], acc = new Uint32Array(W); for (let j = 0; j < 6; j++) { if (j < list.length) for (let k = 0; k < W; k++) acc[k] |= list[j][k]; out.push(acc.slice()); } return out; };
  const R = cum(right), Lm = cum(left); let bits = right.length ? 1 : 0;
  for (let j = 0; j < 6; j++) for (let k = 0; k < W; k++) bits += pop(R[j][k]) + pop(Lm[j][k]);
  for (let j = 1; j < 6; j++) for (let k = 0; k < W; k++) bits += pop(R[j - 1][k] | Lm[j - 1][k]);
  return bits;
}
function placeInfo(p) { const masks = tileMasks(p); return { masks, total: patternBits(masks.filter((m, j) => j % 2 === 0), masks.filter((m, j) => j % 2 === 1)) }; }
// буфер эпизодов: последние BUFFER мест целиком (65 букв вокруг места), отдельно от графа
const bufKey = p => { let a = 0, b = 0; for (let o = -32; o <= 32; o++) { const c = sym[p + o]; a = (Math.imul(a, 0x01000193) ^ c) >>> 0; b = (Math.imul(b ^ c, 0x9E3779B1) + 0x7F4A7C15) >>> 0; } return a * 2097152 + (b & 2097151); };
const mean = a => a.length ? a.reduce((s, v) => s + v, 0) / a.length : 0;
const result = { text: process.argv[2], from: FROM, mem: MEM, fresh: NEWEND - END, sample: SAMPLE, levels: LEVELS, mode: MODE, slack: MODE === 'and' ? SLACK : null, buffer: BUFFER, online: ONLINE, grow: GROW, sides: SIDES, tau: TAU, smin: SMIN, drop: DROP, rate: RATE, alphabet: A };

// ---------- части графа: один общий путь (плитки справа и слева чередуются) или две боковые иерархии (sides=1)
// index — номера плиток части в общем порядке 0…11 (чётные — правые, нечётные — левые)
const order = [...Array(L).keys()];
const PARTS = (SIDES ? [order.filter(j => j % 2 === 0), order.filter(j => j % 2 === 1)] : [order]).map(index => ({ index, tiles: index.map(j => TILES[j]) }));
const makeForest = () => PARTS.map(part => makeGraph(MODE, ONLINE, part.tiles));
const placeTiles = (p, letterAt) => PARTS.map(part => tilesOf(p, letterAt, part.tiles));
function covered(info, depths, paths, forest) {
  const right = [], left = [];
  PARTS.forEach((part, i) => {
    for (let k = 0; k < depths[i]; k++) {
      const j = part.index[k], G = forest[i].G; let m = info.masks[j];
      if (G.pat) { const x = new Uint32Array(W), base = paths[i][k] * W; for (let c = 0; c < W; c++) x[c] = m[c] & G.pat[base + c]; m = x; }
      (j % 2 === 0 ? right : left).push(m);
    }
  });
  return patternBits(right, left) / info.total;
}
const sweepEvery = Math.max(20000, Math.floor(TAU / 5));

if (!HALVES) {
  const forest = makeForest(), checkpoints = [];
  for (let c = MEM; c >= 100000; c = Math.floor(c / 2)) checkpoints.unshift(c);
  s2 = 4243; const newPlaces = []; for (let i = 0; i < SAMPLE; i++) newPlaces.push(END + 64 + Math.floor(rnd() * (NEWEND - END - 128)));
  const newTiles = newPlaces.map(p => placeTiles(p, clean)), newInfo = newPlaces.map(placeInfo);
  const inBuffer = new Map(); let done = FROM + 32, nextSweep = done + sweepEvery;
  const report = [];
  for (const mark of checkpoints) {
    const now = FROM + mark;
    for (let q = done; q < now - 32; q++) {
      for (const g of forest) g.insert(q, q);
      if (BUFFER) { const k = bufKey(q); inBuffer.set(k, (inBuffer.get(k) || 0) + 1); const old = q - BUFFER; if (old >= FROM + 32) { const ko = bufKey(old), v = inBuffer.get(ko) - 1; if (v) inBuffer.set(ko, v); else inBuffer.delete(ko); } }
      if (ONLINE && q >= nextSweep) { for (const g of forest) g.sweep(q); nextSweep = q + sweepEvery; }
    }
    done = now - 32;
    const rules = forest.map(g => g.rules(now)), sum = f => forest.reduce((s, g) => s + f(g), 0);
    s2 = 4242 + mark; const own = [], recent = [];
    for (let i = 0; i < SAMPLE; i++) own.push(FROM + 64 + Math.floor(rnd() * (mark - 128)));
    for (let i = 0; i < SAMPLE; i++) recent.push(now - 64 - Math.floor(rnd() * Math.min(RECENT, mark - 128)));
    const ownTiles = own.map(p => placeTiles(p, clean)), ownInfo = own.map(placeInfo), recentTiles = recent.map(p => placeTiles(p, clean)), recentInfo = recent.map(placeInfo);
    const noisy = kind => NOISE[kind].map((fn, v) => own.map(p => { if (v === 0) { const o = sym[Math.floor(rnd() * n)], at = kind === 'far' ? -3 : -1; noiseLetter = o !== sym[p + at] ? o : (o + 1) % A; } return placeTiles(p, fn); }));
    const noiseFar = noisy('far'), noiseNear = noisy('near');
    const held = p => BUFFER > 0 && inBuffer.has(bufKey(p));
    const row = { mark, nodes: sum(g => g.nodes()), peak: sum(g => g.peak()), sweeps: forest[0].sweeps(), merged: sum(g => g.merged()), buffer: inBuffer.size, rules: {} };
    for (const name of Object.keys(rules[0])) {
      const stored = rules.map(r => r[name]), perLevel = new Int32Array(L); let total = 0;
      forest.forEach((g, i) => { const G = g.G, count = g.nodes(), index = PARTS[i].index; for (let node = 1; node <= count; node++) if (stored[i](node)) { perLevel[index[G.level[node]]]++; total++; } });
      const bands = [0, 0, 0]; perLevel.forEach((v, j) => bands[BAND(j)] += v);
      const paths = PARTS.map(part => new Int32Array(part.index.length)), depths = new Int32Array(PARTS.length), known = new Float64Array(L);
      const go = (tiles, tolerant, out) => { let d = 0; forest.forEach((g, i) => { depths[i] = g.descend(tiles[i], stored[i], tolerant, (out || paths)[i]); d += depths[i]; }); return d; };
      const dNew = [], dOwn = [], cNew = [], cOwn = [], cRecent = [];
      newTiles.forEach((t, i) => { dNew.push(go(t, false)); PARTS.forEach((part, x) => { for (let k = 0; k < depths[x]; k++) known[part.index[k]]++; }); cNew.push(held(newPlaces[i]) ? 1 : covered(newInfo[i], depths, paths, forest)); });
      ownTiles.forEach((t, i) => { dOwn.push(go(t, false)); cOwn.push(held(own[i]) ? 1 : covered(ownInfo[i], depths, paths, forest)); });
      recentTiles.forEach((t, i) => { go(t, false); cRecent.push(held(recent[i]) ? 1 : covered(recentInfo[i], depths, paths, forest)); });
      const other = PARTS.map(part => new Int32Array(part.index.length));
      const same = sets => mean(sets.map(set => mean(own.map((p, i) => {     // доля пути чистого места, пройденная по тем же узлам при помехе
        const da = go(ownTiles[i], false), cleanDepths = Array.from(depths); if (!da) return 1;
        let kept = 0; forest.forEach((g, x) => { const db = g.descend(set[i][x], stored[x], true, other[x]); let k = 0; while (k < cleanDepths[x] && k < db && paths[x][k] === other[x][k]) k++; kept += k; });
        return kept / da; }))));
      row.rules[name] = { total, perLevel: [...perLevel], bands, depthNew: mean(dNew), depthOwn: mean(dOwn), covNew: mean(cNew), covOwn: mean(cOwn), covRecent: mean(cRecent),
        knownNew: [...known].map(v => v / SAMPLE), sameFar: same(noiseFar), sameNear: same(noiseNear) };
    }
    report.push(row); lap('отметка ' + mark + ', узлов ' + row.nodes);
  }
  result.report = report;
} else {
  // воспроизводимость: граф на первой половине памяти и граф на второй — какая доля хранимых узлов одного есть и в другом
  const half = Math.floor(MEM / 2);
  const build = (start, end) => { const forest = makeForest(); let next = start + sweepEvery; for (let q = start + 32; q < end - 32; q++) { for (const g of forest) g.insert(q, q); if (ONLINE && q >= next) { for (const g of forest) g.sweep(q); next = q + sweepEvery; } } return forest; };
  const fa = build(FROM, FROM + half), fb = build(FROM + half, END);
  lap('два графа');
  const out = {};
  for (const name of Object.keys(fa[0].rules(0))) {
    const total = [0, 0, 0], shared = [0, 0, 0];
    PARTS.forEach((part, i) => {
      const a = fa[i], b = fb[i], sa = a.rules(FROM + half)[name], sb = b.rules(END)[name], stack = [[0, 0]];
      while (stack.length) {
        const [na, nb] = stack.pop();
        for (let child = a.G.kid[na]; child; child = a.G.sib[child]) {
          if (!sa(child)) continue; const k = a.G.level[child], band = BAND(part.index[k]); total[band]++;
          const twin = nb >= 0 ? b.maps[k].get(nb * MULT + a.G.tile[child]) : undefined, ok = twin !== undefined && sb(twin);
          if (ok) shared[band]++;
          stack.push([child, ok ? twin : -1]);
        }
      }
    });
    out[name] = { total, shared };
  }
  result.halves = out;
}
const json = JSON.stringify(result);
if (args.out) { fs.mkdirSync(require('path').dirname(args.out), { recursive: true }); fs.writeFileSync(args.out, json); } else console.log(json);
