// Нечёткий поиск по тексту целиком в браузере — пробный вариант (автор проекта 2026-12-05: «сделай пробный вариант в
// браузере»). Перенос на JavaScript того, что в системе считает Python:
//
//   нормализация и разбор на символы   system/damp/stimuli/text.py        TextSymbols.clean, TextSymbols.split, TextLine
//   код позиции в своих координатах    system/damp/encoding/text_code.py  text_hash, SymbolBits, KeyholeTextCoder
//   память уровня и отклик             system/damp/cycle/text_levels.py   BookMemory.see, BookMemory.closeness
//   голоса за продолжение              system/damp/decode/text_votes.py   ContinuationVotes.branches
//
// Раскладки и детекторов здесь нет: поиску и достраиванию они не нужны (карты — только показ). Отличие от Python одно:
// сходство с кодами книги считается не перебором плотных кодов, а через индекс «бит → коды, где он стоит»; числа те же.
// Настройки — значения TEXT_* из client/config.toml на день переноса (страница в браузере конфиг не читает).
(function (root) {
  'use strict';

  const DEFAULTS = {
    widths: [1, 2, 3, 4, 8, 9, 16, 27, 32],  // TEXT_KEYHOLE_WIDTHS: степени двойки — слои 1, 2, 4, …; тройки — 1, 3, 9, …
    codeLength: 2048,  // TEXT_KEYHOLE_CODE_LENGTH
    lambda: 0.5,  // TEXT_ACTIVATION_LAMBDA
    band: 0.97,  // TEXT_VOTE_BAND
    branches: 3,  // TEXT_COMPLETE_BRANCHES
    reach: 1.0,  // TEXT_COMPLETE_REACH
    floor: 0.1,  // TEXT_COMPLETE_FLOOR
    lowercase: true,  // TEXT_LOWERCASE
  };
  const BASES = [2, 3];
  const now = () => (typeof performance !== 'undefined' ? performance.now() : Date.now());

  // ------------------------------------------------------------------------------------------ нормализация
  const INVISIBLE = /[­​-‏⁠-⁤﻿]/g;
  const SPACE_LIKE = /[\t\p{Zs}]/gu;
  const CONTROL = /[^\P{Cc}\n\f]/gu;  // управляющие, кроме перевода строки и разрыва страницы
  const PAGE_NUMBER = /(?:(?<=\n)|^)[ \t]*\p{Nd}{1,4}[ \t]*\n(?=\n*\f)/gu;
  const SPACES = / {2,}/g;
  const SPACES_AT_BREAK = / *\n */g;
  const BREAKS = /\n{2,}/g;
  // Буква в Python — [^\W\d_]: буквы и числовые знаки, кроме десятичных цифр.
  const HYPHENATED = /(?<=[\p{L}\p{Nl}\p{No}])-\n(?=([\p{L}\p{Nl}\p{No}]))/gu;
  const WRAPPED = /(?<=[\p{L}\p{Nl}\p{No}])\n(?=([\p{L}\p{Nl}\p{No}]))/gu;
  const LOWER = /^\p{Lowercase}$/u;
  const lowerAhead = (ahead) => LOWER.test(ahead) && ahead.codePointAt(0) < 0x10000;  // обычная строчная буква, не буква формулы

  // Строка символов: одна запись знаков (NFC, один вид перевода строки), вёрстка убрана, буквы — строчные.
  function clean(text, lowercase = DEFAULTS.lowercase) {
    text = String(text).normalize('NFC').replace(/\r\n/g, '\n').replace(/\r/g, '\n');
    text = text.replace(INVISIBLE, '').replace(SPACE_LIKE, ' ').replace(CONTROL, '');  // invisible
    text = text.replace(PAGE_NUMBER, '').replace(/\f/g, '\n');  // pages
    text = text.replace(SPACES, ' ').replace(SPACES_AT_BREAK, '\n');  // spaces
    text = text.replace(BREAKS, '\n');  // line_breaks
    text = text.replace(HYPHENATED, (match, ahead) => (lowerAhead(ahead) ? '' : match));  // hyphenation
    text = text.replace(WRAPPED, (match, ahead) => (lowerAhead(ahead) ? ' ' : match));  // wrapped
    text = text.replace(/[“-‟]/g, '"').replace(/[‘-‛]/g, "'");  // quotes
    text = text.replace(/[‒–―]/g, '—').replace(/[‐‑]/g, '-');  // dashes
    return lowercase ? text.toLowerCase() : text;
  }

  // Знак ставится над предыдущим (канонический класс сочетания не ноль — как unicodedata.combining): такой знак меняет
  // место с соседним знаком другого класса при разложении NFD.
  const combining = new Map();
  const MARK = /\p{M}/u;
  function isCombining(char) {
    let known = combining.get(char);
    if (known === undefined) {
      known = MARK.test(char) && (('̕' + char).normalize('NFD') !== '̕' + char.normalize('NFD')
        || (char + '̖').normalize('NFD') !== char.normalize('NFD') + '̖');
      combining.set(char, known);
    }
    return known;
  }

  // Символы строки по порядку; надстрочный знак присоединяется к символу перед ним.
  function split(text) {
    const symbols = [];
    for (const char of text) {
      if (symbols.length && char.codePointAt(0) > 0x2FF && isCombining(char)) symbols[symbols.length - 1] += char;
      else symbols.push(char);
    }
    return symbols;
  }

  // Порядок строк по знакам Юникода (как сравнение строк в Python), а не по единицам UTF-16.
  function byCodePoints(a, b) {
    const x = Array.from(a), y = Array.from(b);
    for (let n = 0; n < x.length && n < y.length; n++) {
      const d = x[n].codePointAt(0) - y[n].codePointAt(0);
      if (d) return d;
    }
    return x.length - y.length;
  }

  // Текст одной строкой символов: алфавит от частых к редким и номер символа алфавита у каждой позиции (TextLine.of).
  function line(symbols) {
    const counts = new Map();
    for (const symbol of symbols) counts.set(symbol, (counts.get(symbol) || 0) + 1);
    const alphabet = Array.from(counts.keys()).sort((a, b) => counts.get(b) - counts.get(a) || byCodePoints(a, b));
    const number = new Map(alphabet.map((symbol, place) => [symbol, place]));
    const index = new Int32Array(symbols.length);
    for (let p = 0; p < symbols.length; p++) index[p] = number.get(symbols[p]);
    return {alphabet, index, number};
  }

  // ------------------------------------------------------------------------------------------ код позиции
  // Число в [0, 1) по ключу — хеш демонстрации автора (FNV-1a и перемешивание), 32 бита.
  function textHash(key) {
    let value = 2166136261;
    for (const char of key) value = Math.imul(value ^ char.codePointAt(0), 16777619) >>> 0;
    value = Math.imul(value ^ (value >>> 16), 0x7FEB352D) >>> 0;
    value = Math.imul(value ^ (value >>> 15), 0x846CA68B) >>> 0;
    return ((value ^ (value >>> 16)) >>> 0) / 4294967296;
  }

  // Упорядоченный набор из depth разных бит символа, по одному на слой (SymbolBits.of); начало набора от его длины
  // не зависит, поэтому один набор наибольшей глубины служит всем уровням.
  function symbolBits(symbol, depth, codeLength) {
    const taken = [];
    for (let number = 0; number < depth; number++) {
      let bit = Math.floor(textHash(`symbol/${number}/${symbol}`) * codeLength);
      while (taken.includes(bit)) bit = (bit + 1) % codeLength;
      taken.push(bit);
    }
    return taken;
  }

  function widthsFor(size, base) {
    const widths = [1];
    while (widths[widths.length - 1] < size) widths.push(base * widths[widths.length - 1]);
    return widths;
  }

  // Основание слоёв окна внимания по его ширине: степень двойки — 2, степень тройки — 3 (TextDetectorGrid.base_of).
  function baseOf(width) {
    for (const base of BASES) {
      const widths = widthsFor(width, base);
      if (widths[widths.length - 1] === width) return base;
    }
    throw new Error(`ширина окна внимания — степень двойки или тройки, а не ${width}`);
  }

  // Множество с 64-битной подписью: какие биты стоят в коде. Подпись — XOR случайных чисел бит; по ней коды считаются
  // одинаковыми (совпадение подписей разных кодов — случай порядка 1e-9 на сто тысяч кодов).
  function randomWords(count, seed) {
    const words = new Uint32Array(count);
    let state = seed >>> 0;
    for (let n = 0; n < count; n++) {  // mulberry32
      state = (state + 0x6D2B79F5) >>> 0;
      let t = state;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      words[n] = (t ^ (t >>> 14)) >>> 0;
    }
    return words;
  }

  // Сумма чисел в том же порядке, что numpy (попарное сложение блоками по 8): сила продолжения — отношение сумм, и на
  // границе порога TEXT_COMPLETE_FLOOR последний знак суммы решает, показано продолжение или нет.
  function pairwiseSum(values, start = 0, count = values.length) {
    if (count < 8) {
      let sum = 0;
      for (let n = 0; n < count; n++) sum += values[start + n];
      return sum;
    }
    if (count <= 128) {
      const r = [0, 0, 0, 0, 0, 0, 0, 0];
      for (let j = 0; j < 8; j++) r[j] = values[start + j];
      let n = 8;
      for (; n < count - (count % 8); n += 8) for (let j = 0; j < 8; j++) r[j] += values[start + n + j];
      let sum = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
      for (; n < count; n++) sum += values[start + n];
      return sum;
    }
    let half = Math.floor(count / 2);
    half -= half % 8;
    return pairwiseSum(values, start, half) + pairwiseSum(values, start + half, count - half);
  }

  // ------------------------------------------------------------------------------------------ память текста
  class Memory {
    constructor(options = {}) {
      this.options = Object.assign({}, DEFAULTS, options);
      this.codeLength = this.options.codeLength;
      this.widths = Array.from(new Set(this.options.widths.map(Number))).sort((a, b) => a - b);
      this.depth = Math.max(...this.widths.map((width) => widthsFor(width, baseOf(width)).length));
      this.known = new Map();  // символ → его набор бит (и для символов, которых нет в книге)
      this.stamp = new Int32Array(this.codeLength);
      this.mark = 0;
      this.levels = [];
      this.seconds = {};
    }

    bitsOf(symbol) {
      let found = this.known.get(symbol);
      if (found === undefined) {
        found = symbolBits(symbol, this.depth, this.codeLength);
        this.known.set(symbol, found);
      }
      return found;
    }

    // Память по сырому тексту: нормализация, строка символов, уровни. progress(имя шага) зовётся перед каждым шагом.
    build(raw, progress = () => {}) {
      let clock = now();
      progress('нормализация');
      const symbols = split(clean(raw, this.options.lowercase));
      const found = line(symbols);
      this.alphabet = found.alphabet;
      this.index = found.index;
      this.size = symbols.length;
      this.seconds.normalise = (now() - clock) / 1000;
      // Таблица бит алфавита: (символ, слой) → бит.
      this.table = new Int32Array(this.alphabet.length * this.depth);
      this.alphabet.forEach((symbol, s) => this.table.set(this.bitsOf(symbol), s * this.depth));
      this.levels = [];
      for (const width of this.widths) {
        progress(`окно ${width}`);
        clock = now();
        const level = this.level(width);
        level.seconds = (now() - clock) / 1000;
        this.levels.push(level);
      }
      this.seconds.levels = this.levels.reduce((sum, level) => sum + level.seconds, 0);
      return this;
    }

    // Уровень шириной width: разные коды позиций, их места в тексте и индекс «бит → коды».
    level(width) {
      const base = baseOf(width), fields = widthsFor(width, base);
      // Сколько слоёв видят символ на расстоянии d назад от позиции: слои шириной больше d.
      const layersAt = Int32Array.from({length: width}, (_, distance) => fields.filter((field) => field > distance).length);
      const size = this.size, depth = this.depth, table = this.table, index = this.index, stamp = this.stamp, length = this.codeLength;
      const first = randomWords(length, 0x9E3779B9 ^ width), second = randomWords(length, 0x85EBCA6B ^ (width * 7919));
      // Таблица подписей: открытая адресация, по две половины подписи и номер кода.
      let capacity = 1024;
      while (capacity < 2 * size) capacity *= 2;
      const mask = capacity - 1;
      const keysA = new Uint32Array(capacity), keysB = new Uint32Array(capacity), slots = new Int32Array(capacity).fill(-1);
      const positionCode = new Int32Array(size);
      const codeFirst = [];  // позиция, где код встретился первым
      const onesList = [];
      for (let p = 0; p < size; p++) {
        const marker = ++this.mark;
        let a = 0, b = 0, ones = 0;
        const reach = Math.min(width - 1, p);
        for (let distance = 0; distance <= reach; distance++) {
          const row = index[p - distance] * depth, layers = layersAt[distance];
          for (let rank = 0; rank < layers; rank++) {
            const bit = table[row + rank];
            if (stamp[bit] !== marker) { stamp[bit] = marker; a ^= first[bit]; b ^= second[bit]; ones++; }
          }
        }
        a >>>= 0; b >>>= 0;
        let slot = (a ^ Math.imul(b, 0x9E3779B1)) & mask;
        while (slots[slot] !== -1 && (keysA[slot] !== a || keysB[slot] !== b)) slot = (slot + 1) & mask;
        if (slots[slot] === -1) {
          slots[slot] = codeFirst.length; keysA[slot] = a; keysB[slot] = b;
          codeFirst.push(p); onesList.push(ones);
        }
        positionCode[p] = slots[slot];
      }
      const distinct = codeFirst.length;
      const ones = Uint8Array.from(onesList);
      // Места текста, собранные по коду (у кода — по возрастанию).
      const starts = new Int32Array(distinct + 1);
      for (let p = 0; p < size; p++) starts[positionCode[p] + 1]++;
      for (let c = 0; c < distinct; c++) starts[c + 1] += starts[c];
      const order = new Int32Array(size), cursor = starts.slice(0, distinct);
      for (let p = 0; p < size; p++) order[cursor[positionCode[p]]++] = p;
      // Индекс «бит → коды, где он стоит»: два прохода по разным кодам (счёт, потом заполнение).
      const bitStarts = new Int32Array(length + 1);
      const visit = (code, each) => {
        const p = codeFirst[code], marker = ++this.mark, reach = Math.min(width - 1, p);
        for (let distance = 0; distance <= reach; distance++) {
          const row = index[p - distance] * depth, layers = layersAt[distance];
          for (let rank = 0; rank < layers; rank++) {
            const bit = table[row + rank];
            if (stamp[bit] !== marker) { stamp[bit] = marker; each(bit, code); }
          }
        }
      };
      for (let code = 0; code < distinct; code++) visit(code, (bit) => { bitStarts[bit + 1]++; });
      for (let bit = 0; bit < length; bit++) bitStarts[bit + 1] += bitStarts[bit];
      const bitCodes = new Int32Array(bitStarts[length]), fill = bitStarts.slice(0, length);
      for (let code = 0; code < distinct; code++) visit(code, (bit, id) => { bitCodes[fill[bit]++] = id; });
      const bytes = positionCode.byteLength + ones.byteLength + starts.byteLength + order.byteLength + bitStarts.byteLength
        + bitCodes.byteLength + distinct;  // + счётчик общих бит на код
      return {width, base, fields, layersAt, distinct, ones, positionCode, starts, order, bitStarts, bitCodes,
        shared: new Uint8Array(distinct), bytes, onesMean: onesList.reduce((sum, value) => sum + value, 0) / Math.max(1, distinct),
        reach: Math.max(1, Math.round(width * this.options.reach))};
    }

    // Разные биты кода окна внимания, которое кончается на последнем символе symbols.
    codeBits(level, symbols) {
      const marker = ++this.mark, stamp = this.stamp, found = [];
      const reach = Math.min(level.width, symbols.length);
      for (let distance = 0; distance < reach; distance++) {
        const bits = this.bitsOf(symbols[symbols.length - 1 - distance]), layers = level.layersAt[distance];
        for (let rank = 0; rank < layers; rank++) {
          if (stamp[bits[rank]] !== marker) { stamp[bits[rank]] = marker; found.push(bits[rank]); }
        }
      }
      return found;
    }

    // Набранный текст через память: на каждом уровне сходство кода позиции курсора с кодами книги и продолжения по
    // голосам мест с ближайшими кодами (BookMemory.see). Сходство — косинусное (§2.2.4); пока набрано меньше ширины
    // окна — вхождение (§2.2.2).
    see(text) {
      const started = now();
      const symbols = split(clean(text, this.options.lowercase));
      const lambda = this.options.lambda;
      const levels = this.levels.map((level) => {
        const full = symbols.length >= level.width;
        const bits = this.codeBits(level, symbols), own = bits.length;
        if (!own) return {width: level.width, best: 0, activation: 0, full, voters: 0, continuations: []};
        const shared = level.shared.fill(0), {bitStarts, bitCodes, ones, distinct} = level;
        for (const bit of bits) for (let k = bitStarts[bit], stop = bitStarts[bit + 1]; k < stop; k++) shared[bitCodes[k]]++;
        const similarity = (code) => (full ? shared[code] / Math.sqrt(own * Math.max(ones[code], 1)) : shared[code] / own);
        let best = 0;
        for (let code = 0; code < distinct; code++) {
          if (!shared[code]) continue;
          const value = similarity(code);
          if (value > best) best = value;
        }
        let voters = 0, continuations = [];
        if (best >= lambda) {
          const floor = Math.max(lambda, best * this.options.band);
          const chosen = [], values = [];
          for (let code = 0; code < distinct; code++) {
            if (!shared[code]) continue;
            const value = similarity(code);
            if (value >= floor) { chosen.push(code); values.push(value); voters += level.starts[code + 1] - level.starts[code]; }
          }
          const places = new Int32Array(voters), weights = new Float64Array(voters);
          let at = 0;
          chosen.forEach((code, n) => {
            for (let k = level.starts[code], stop = level.starts[code + 1]; k < stop; k++) { places[at] = level.order[k]; weights[at++] = values[n]; }
          });
          continuations = this.branches(places, weights, level.reach, this.options.branches, this.options.floor);
        }
        return {width: level.width, best, activation: Math.min(1, Math.max(0, (best - lambda) / Math.max(1e-9, 1 - lambda))),
          full, voters, continuations};
      });
      return {symbols, levels, ms: now() - started};
    }

    // Продолжения по голосам мест places с весами weights (ContinuationVotes.branches): по одному символу; дальше идут
    // только места, где победивший символ и стоял; сила — вес оставшихся мест к весу всех голосовавших.
    branches(places, weights, reach, count, floor) {
      const total = pairwiseSum(weights);
      if (!(total > 0) || reach < 1 || count < 1) return [];
      const index = this.index, size = this.size, letters = this.alphabet.length;
      const first = new Float64Array(letters);
      for (let n = 0; n < places.length; n++) if (places[n] + 1 < size) first[index[places[n] + 1]] += weights[n];
      // Ветви — по первому символу, от сильной к слабой; при равном весе — символ с меньшим номером (частый).
      const ranked = Array.from(first.keys()).sort((a, b) => first[b] - first[a] || a - b).slice(0, count);
      const found = [];
      for (const symbol of ranked) {
        let strength = first[symbol] / total;
        if (strength < floor || first[symbol] <= 0) break;
        let kept = [], votes = [];
        for (let n = 0; n < places.length; n++) {
          if (places[n] + 1 < size && index[places[n] + 1] === symbol) { kept.push(places[n]); votes.push(weights[n]); }
        }
        const symbols = [this.alphabet[symbol]], strengths = [strength];
        for (let step = 2; step <= reach; step++) {
          const tally = new Float64Array(letters);
          let ahead = false;
          for (let n = 0; n < kept.length; n++) if (kept[n] + step < size) { tally[index[kept[n] + step]] += votes[n]; ahead = true; }
          if (!ahead) break;
          let best = 0;
          for (let s = 1; s < letters; s++) if (tally[s] > tally[best]) best = s;
          strength = tally[best] / total;
          if (strength < floor || tally[best] <= 0) break;
          const nextKept = [], nextVotes = [];
          for (let n = 0; n < kept.length; n++) {
            if (kept[n] + step < size && index[kept[n] + step] === best) { nextKept.push(kept[n]); nextVotes.push(votes[n]); }
          }
          kept = nextKept; votes = nextVotes;
          symbols.push(this.alphabet[best]);
          strengths.push(strength);
        }
        found.push({symbols, strength: strengths});
      }
      return found;
    }

    // Близость двух текстов по уровням: сходство кодов окон, которые кончаются в конце текстов (BookMemory.closeness).
    closeness(first, second) {
      const one = split(clean(first, this.options.lowercase)), two = split(clean(second, this.options.lowercase));
      return this.levels.map((level) => {
        const mine = this.codeBits(level, one), theirs = new Set(this.codeBits(level, two));
        const shared = mine.filter((bit) => theirs.has(bit)).length;
        const similarity = mine.length && theirs.size ? shared / Math.sqrt(mine.length * theirs.size) : 0;
        return {width: level.width, first: mine.length, second: theirs.size, shared, similarity};
      });
    }

    // Сводка для страницы: что построено, сколько времени и памяти заняло.
    summary() {
      return {
        symbols: this.size,
        alphabet: this.alphabet.length,
        seconds: this.seconds,
        bytes: this.index.byteLength + this.table.byteLength + this.levels.reduce((sum, level) => sum + level.bytes, 0),
        levels: this.levels.map((level) => ({width: level.width, base: level.base, fields: level.fields, distinct: level.distinct,
          onesMean: level.onesMean, postings: level.bitCodes.length, bytes: level.bytes, seconds: level.seconds, reach: level.reach})),
      };
    }
  }

  const api = {DEFAULTS, clean, split, line, textHash, symbolBits, widthsFor, baseOf, pairwiseSum, Memory};
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  root.DampText = api;
})(typeof self !== 'undefined' ? self : globalThis);
