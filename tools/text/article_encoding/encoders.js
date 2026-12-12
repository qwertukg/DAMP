// Кодировщики для сравнения: наш (detectors-encoding-9.html) и по статье (§2.3.5, §7.1.4.2, §7.1.4.3, §7.1.4.5).
// Код — Map «бит → вес»: у битовых кодов вес 1, у нашего «с высотами» — сколько детекторов зажгли бит.
'use strict';
const BITS = 256;

function textHash(key) {
  let v = 2166136261;
  for (const ch of key) v = Math.imul(v ^ ch.codePointAt(0), 16777619) >>> 0;
  v = Math.imul(v ^ (v >>> 16), 0x7FEB352D) >>> 0;
  v = Math.imul(v ^ (v >>> 15), 0x846CA68B) >>> 0;
  return ((v ^ (v >>> 16)) >>> 0) / 4294967296;
}

// ---------------------------------------------------------------- наш способ
// У каждого символа свой бит; детектор зажигает бит буквы один раз; окно, совпавшее с нижним, — не детектор.
function makeOurs(widths) {
  const symbolBits = new Map(), taken = new Set();
  function symbolBit(c) {
    if (!symbolBits.has(c)) {
      let bit = Math.floor(textHash('symbol/0/' + c) * BITS);
      while (taken.has(bit)) bit = (bit + 1) % BITS;
      symbolBits.set(c, bit); taken.add(bit);
    }
    return symbolBits.get(c);
  }
  function counts(text, i) {
    const n = text.length, lit = new Map();
    for (const side of ['L', 'C', 'R']) {
      let prev = null;
      for (const w of widths) {
        const l = side === 'L' ? i - w : side === 'R' ? i : i - (w - 1) / 2;
        const r = side === 'L' ? i : side === 'R' ? i + w : i + (w - 1) / 2;
        const start = Math.max(0, l), end = Math.min(n, r + 1);
        if (prev && prev[0] === start && prev[1] === end) continue;
        prev = [start, end];
        const seen = new Set();
        for (let k = start; k < end; k++) seen.add(text[k]);
        for (const c of seen) lit.set(c, (lit.get(c) || 0) + 1);
      }
    }
    return lit;  // символ → сколько детекторов зажгли его бит
  }
  return {
    symbolBit, counts,
    binary(text, i) { const m = new Map(); for (const c of counts(text, i).keys()) m.set(symbolBit(c), 1); return m; },
    weighted(text, i) { const m = new Map(); for (const [c, n] of counts(text, i)) m.set(symbolBit(c), n); return m; },
  };
}

// ---------------------------------------------------------------- по статье
// Код «символ × место» (§2.3.5; §7.1.4.1: f : ℕ × 𝕌 → 𝒞): у каждой пары свой набор случайных бит; берутся первые σ
// (§7.1.4.1: saturation limit σᵢ). Совпадения бит разных пар не исправляются — паразитное сходство, как в §4.2.1.
const pairCache = new Map();
function pairBits(family, place, c, sigma) {
  const key = family + '/' + place + '/' + c;
  let bits = pairCache.get(key);
  if (!bits || bits.length < sigma) {
    bits = [];
    for (let k = 0; k < Math.max(sigma, 8); k++) {
      let b = Math.floor(textHash(key + '/' + k) * BITS);
      while (bits.includes(b)) b = (b + 1) % BITS;
      bits.push(b);
    }
    pairCache.set(key, bits);
  }
  return bits.slice(0, sigma);
}

// Окно вокруг позиции: место — смещение d от позиции, σ убывает с |d| по нормальному распределению (§7.1.4.2:
// σᵢ ∝ CDF(i)·σmax, «We used the normal distribution»; здесь — убывающая ветвь, 2·(1 − Φ(|d|/s))), хвост — 1 бит
// (§7.1.4.3: «1 bit per character is sufficient to encode the tail»).
const WINDOW = { sigmaMax: 7, spread: 3, radius: 16 };
function erf(x) {  // Абрамовиц — Стиган 7.1.26
  const t = 1 / (1 + 0.3275911 * Math.abs(x));
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return x >= 0 ? y : -y;
}
const Phi = x => 0.5 * (1 + erf(x / Math.SQRT2));
function windowSigma(d) {
  return Math.max(1, Math.round(WINDOW.sigmaMax * 2 * (1 - Phi(Math.abs(d) / WINDOW.spread))));
}
function articleWindow(text, i) {
  const m = new Map();
  for (let d = -WINDOW.radius; d <= WINDOW.radius; d++) {
    const k = i + d;
    if (k < 0 || k >= text.length) continue;
    for (const b of pairBits('window', d, text[k], windowSigma(d))) m.set(b, 1);
  }
  return m;
}

// Слово под позицией: буквы подряд. σ по месту в слове — таблица 2 (§7.1.4.3), для 10+ — её последняя строка, дальше 1.
// Два кода (§7.1.4.5): акцент на начало — место i от начала; акцент на конец — обратный индекс j = |s| − i − 1 (и для σ,
// и для места — моё прочтение: иначе окончания слов разной длины не совпадут).
const TABLE2 = { 1: [7], 2: [7, 5], 3: [7, 5, 3], 4: [8, 7, 3, 2], 5: [6, 5, 4, 3, 2], 6: [6, 5, 4, 3, 2, 1],
  7: [6, 5, 4, 3, 2, 1, 1], 8: [6, 5, 4, 3, 2, 1, 1, 1], 9: [5, 5, 3, 3, 3, 1, 1, 1, 1] };
const TEN = [5, 5, 3, 3, 3, 2, 1, 1, 1];
const wordSigma = (len, i) => len < 10 ? TABLE2[len][i] : (i < TEN.length ? TEN[i] : 1);
const LETTER = /\p{L}/u;
function wordAt(text, i) {
  if (!LETTER.test(text[i])) return null;
  let a = i, b = i + 1;
  while (a > 0 && LETTER.test(text[a - 1])) a--;
  while (b < text.length && LETTER.test(text[b])) b++;
  return { start: a, end: b, word: text.slice(a, b) };
}
function articleWord(text, i, accent) {
  const w = wordAt(text, i), m = new Map();
  if (!w) return m;
  const s = w.word, n = s.length;
  for (let k = 0; k < n; k++) {
    const place = accent === 'head' ? k : n - k - 1;
    for (const b of pairBits(accent, place, s[k], wordSigma(n, place))) m.set(b, 1);
  }
  return m;
}

// ---------------------------------------------------------------- сходство
function cosine(a, b) {
  let dot = 0, na = 0, nb = 0;
  for (const [k, v] of a) { na += v * v; const u = b.get(k); if (u) dot += v * u; }
  for (const v of b.values()) nb += v * v;
  return na && nb ? dot / Math.sqrt(na * nb) : (na === nb ? 1 : 0);
}

module.exports = { BITS, textHash, makeOurs, pairBits, windowSigma, WINDOW, articleWindow, wordAt, articleWord, wordSigma, cosine };
