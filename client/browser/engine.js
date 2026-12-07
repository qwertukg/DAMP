// Нечёткий поиск по тексту целиком в браузере — пробный вариант (автор проекта 2026-12-05: «сделай пробный вариант в
// браузере»). Перенос на JavaScript того, что в системе считает Python:
//
//   нормализация и разбор на символы   system/damp/stimuli/text.py        TextSymbols.clean, TextSymbols.split, TextLine
//   код позиции в своих координатах    system/damp/encoding/text_code.py  text_hash, SymbolBits, KeyholeTextCoder
//   память уровня и отклик             system/damp/cycle/text_levels.py   BookMemory.see, BookMemory.closeness
//   голоса за продолжение              system/damp/decode/text_votes.py   ContinuationVotes.branches
//
// Раскладки и детекторов здесь нет: поиску и достраиванию они не нужны (карты — только показ). Отличий от Python два:
// сходство с кодами книги считается не перебором плотных кодов, а через индекс «бит → коды, где он стоит» — числа те
// же; и начало набранного (что стояло перед ним) достраивается только здесь. Правило ответа «узнанный отрезок» и
// правило молчания (stretch, known, gate; в Python — TEXT_STRETCH, TEXT_KNOWN, TEXT_GATE) считаются одинаково.
// Настройки — значения TEXT_* из client/config.toml на день переноса (страница в браузере конфиг не читает).
//
// Страница работает и с диска (двойной щелчок по index.html; автор 2026-12-05: «страница без Python»): поток счёта
// собирается из текста этого же файла (source, serve), а не из отдельного файла — его Chrome со страницы с диска
// запускать не даёт.
(function dampTextEngine(root) {
  'use strict';

  const DEFAULTS = {
    // TEXT_KEYHOLE_WIDTHS. Слои окна — степени наименьшего основания его ширины: 8 — слои 1, 2, 4, 8; 27 — 1, 3, 9, 27;
    // 25 — 1, 5, 25; ширина, которая ничьей степенью не является (6, 10), — два слоя: 1 и она сама.
    widths: [1, 2, 3, 4, 8, 9, 16, 27, 32],
    codeLength: 2048,  // TEXT_KEYHOLE_CODE_LENGTH
    lambda: 0.5,  // TEXT_ACTIVATION_LAMBDA
    band: 0.97,  // TEXT_VOTE_BAND
    branches: 3,  // TEXT_COMPLETE_BRANCHES
    reach: 1.0,  // TEXT_COMPLETE_REACH
    floor: 0.1,  // TEXT_COMPLETE_FLOOR
    lowercase: true,  // TEXT_LOWERCASE
    // TEXT_WINDOWS: где лежат окна — 'cursor' (у курсора: одинаковый кусок текста даёт одинаковый код) или 'text' (на
    // всём тексте, как в методе автора: неподвижная сетка, набранное кодируется целиком и сверяется всеми позициями).
    // Шаг 2 пробы — 'centre': окна стоят по центру позиции (слой шириной w видит w/2 символов в каждую сторону), у
    // левой и правой стороны свои наборы бит; положение на сетке на код не влияет.
    // В браузере по умолчанию 'text' (автор 2026-12-05: «сделай в браузере это» — о сверке всего набранного); в
    // client/config.toml TEXT_WINDOWS остаётся "cursor": страница с картами включает режим ключом --windows text.
    // С 2026-12-05 по умолчанию 'centre' (автор: «включай» — после проверки шагов: окна по центру вдвое быстрее, находят
    // ровно те места и терпят опечатку у конца набранного; сверка всего набранного остаётся).
    windows: 'centre',
    fitSymbols: 64,  // TEXT_FIT_SYMBOLS: сколько последних символов набранного сверяется с книгой (окна на весь текст)
    fitBudget: 200000,  // TEXT_FIT_BUDGET: пар «позиция набранного × место книги» на уровень за нажатие
    // Проба (автор 2026-12-05: «проверь первые два шага»), по умолчанию выключено.
    // Шаг 1: уровень сверяет отрезок набранного по своему масштабу — fitScale × ширина уровня последних символов (0 — все
    // fitSymbols), и говорит, только когда его сходство выше фона — доли background лучших сходств на перемешанных
    // отрезках самой книги (0 — общий порог lambda); backgroundSamples — сколько отрезков.
    fitScale: 0,
    background: 0,
    backgroundSamples: 40,
    // Проба идеи автора (2026-12-05: «накладываем на детектор пространство саб-детекторов расстояния до курсора. 5 слоев
    // для любой ширины родителя, от — ширина родителя и делим на 2, и так 5 раз … вместо 1 бита получаем 5 бит символа
    // на слой, и кодируем относительную позицию места, влево и вправо … 0 в середине»). subLayers — число саб-слоёв
    // (0 — выключено); subWidest — саб-детекторы только у самого широкого слоя уровня, остальные слои в код не идут.
    subLayers: 0,
    subWidest: false,
    // TEXT_UNFILLED_EXACT: пока окно не заполнено, набранная часть сравнивается точно, прощается только ненабранная.
    // Выключено вместе с правилом пробела (автор 2026-12-05: «выключай правило пробела - это костыль какой-то!»).
    unfilledExact: false,
    // Этап вывода, шаг 4 — правило ответа (автор 2026-12-05: «делай все по порядку»; окна на весь текст и по центру).
    // stretch — уровень отвечает по самому длинному отрезку от курсора, который память узнаёт (matchWhole): знакомый
    // текст узнаётся целиком, у незнакомого — его конец, сколько книга знает; known — среднее сходство, с которого
    // отрезок считается узнанным. gate — память молчит, пока ни один уровень не узнал отрезка такой длины (0 — правило
    // молчания выключено). Замер на «Войне и мире» без каждого двадцатого куска, 60 запросов на клетку, главная
    // строка: бессмыслица из 6–24 частых букв предложена в 7–8 % случаев вместо 90–100 %; на отложенном тексте верный
    // следующий символ при 16 / 24 / 48 набранных — 58 / 50 / 55 % вместо 52 / 47 / 42 % (таблица частот: 62 / 55 / 48 %),
    // начало достраивается в 52 / 45 / 63 % вместо 10 / 8 / 17 %; при пропуске и вставке буквы начало — 98 % вместо
    // 0–3 %; своё — без изменений (98–100 % при 16+); на отложенном тексте память молчит в 2–5 % случаев. С gate = 4
    // бессмыслица проходит в 10–23 % случаев; с 6 — в 0–5 %, но на отложенном тексте память молчит в 5–12 % случаев.
    // В Python то же правило (TextLevel.match, BookMemory.see); сверка — tests/test_text_browser.py.
    stretch: true,
    known: 0.85,
    gate: 5,
    blend: 0,  // проба: смешение мест с узнанным отрезком разной длины (степень веса; 0 — голосуют только лучшие места)
    // Где искать места на первом шаге сверки при окнах по центру (автор 2026-12-05: «теперь можно записи индекса
    // убрать?» — «делай, сначала в копии и замерь»; 2026-12-06: «хранить только адреса слов» — «ставь в страницу»).
    // 'tree' — книга и адреса её слов (WordTree): записей индекса нет вовсе, код места пересчитывается из книги.
    // 'codes' — указатель «бит → коды» (как в Python; сверка движка с Python идёт так). Замер на «Войне и мире» (1, 2,
    // 4, 16; 60 запросов на клетку): по кодам — 84 МБ, дерево по символам — 16 МБ, адреса слов — 4 МБ; отклик медиана
    // 119 → 89 → 76 мс; верный следующий символ — не меньше, чем по кодам (две замены у курсора 73 → 82 %, пропуск
    // 20 → 25 %, вставка 23 → 27 %, остальное то же). При окнах на сетке и у курсора — всегда 'codes'.
    index: 'tree',
    // TEXT_BLANK_SYMBOL_BITS: дают ли биты символа пробел, перевод строки и другие непечатаемые символы. Дают: правило
    // «непечатаемые символы без бит» выключено (автор 2026-12-05: «выключай правило пробела - это костыль какой-то!»).
    blankBits: true,
  };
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

  // Непечатаемый символ — знак без начертания: пробел, перевод строки, табуляция (is_blank в text_code.py).
  const BLANK = /^[\p{Zs}\p{Zl}\p{Zp}\p{Cc}\p{Cf}]/u;
  const isBlank = (symbol) => !symbol || BLANK.test(symbol);

  // Упорядоченный набор из depth разных бит символа, по одному на слой (SymbolBits.of); начало набора от его длины
  // не зависит, поэтому один набор наибольшей глубины служит всем уровням.
  function symbolBits(symbol, depth, codeLength, family = 'symbol') {
    const taken = [];
    for (let number = 0; number < depth; number++) {
      let bit = Math.floor(textHash(`${family}/${number}/${symbol}`) * codeLength);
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

  // Основание слоёв окна внимания по его ширине — наименьшее число, степенью которого она является
  // (TextDetectorGrid.base_of): 8 — 2, 27 — 3, 25 — 5; не степень (6, 10) — она сама: слои 1 и ширина.
  function baseOf(width) {
    if (!Number.isInteger(width) || width < 1) throw new Error(`ширина окна внимания — целое число не меньше 1, а не ${width}`);
    for (let base = 2; base <= width; base++) {
      const widths = widthsFor(width, base);
      if (widths[widths.length - 1] === width) return base;
    }
    return 2;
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

  // ------------------------------------------------------------------------------------------ сжатое хранение
  // Память без потерь (автор 2026-12-05: «подумай как сжимать память вообще… предложи план только из действенных
  // решений» — «делай»). Код позиции не хранится вовсе: он пересчитывается из книги (spanBits); хранятся указатели —
  // как в полнотекстовом поиске, и сжимаются как там. Ответы те же, бит в бит.

  // Целые массивом наименьшей ширины, в которую влезают числа меньше limit.
  function narrow(values, limit) {
    const Kind = limit <= 0x100 ? Uint8Array : limit <= 0x10000 ? Uint16Array : Uint32Array;
    return values instanceof Kind ? values : Kind.from(values);
  }

  // Списки возрастающих целых (номера кодов у бита, места у кода): у списка — разности соседних чисел переменной
  // длиной (по 7 бит в байте, старший бит — «дальше ещё байт»), а список, которому битовая карта короче, — картой (бит
  // на каждое число от 0 до universe). Строятся в два прохода: measure — узнать длины, allocate, put — записать
  // (числа внутри списка — по возрастанию), finish. Читаются целиком: add — прибавить единицу у каждого числа списка,
  // copy — выписать числа по порядку.
  class Lists {
    constructor(lists, universe) {
      this.lists = lists;
      this.universe = universe;
      this.count = new Uint32Array(lists);
      this.size = new Float64Array(lists);  // байт у списка разностями (первый проход)
      this.last = new Float64Array(lists).fill(-1);
    }

    static bytesOf(value) { return value < 0x80 ? 1 : value < 0x4000 ? 2 : value < 0x200000 ? 3 : value < 0x10000000 ? 4 : 5; }

    measure(list, value) {
      this.size[list] += Lists.bytesOf(value - this.last[list]);
      this.last[list] = value;
      this.count[list]++;
    }

    allocate() {
      const lists = this.lists, map = Math.ceil(this.universe / 8);
      this.dense = new Uint8Array(lists);
      this.start = new Float64Array(lists + 1);
      for (let list = 0; list < lists; list++) {
        this.dense[list] = this.size[list] > map ? 1 : 0;
        this.start[list + 1] = this.start[list] + (this.dense[list] ? map : this.size[list]);
      }
      this.bytes = new Uint8Array(this.start[lists]);
      this.at = this.start.slice(0, lists);
      this.last.fill(-1);
      this.size = null;
    }

    put(list, value) {
      const bytes = this.bytes;
      if (this.dense[list]) { bytes[this.start[list] + (value >>> 3)] |= 1 << (value & 7); return; }
      let delta = value - this.last[list], at = this.at[list];
      this.last[list] = value;
      while (delta >= 0x80) { bytes[at++] = (delta & 0x7F) | 0x80; delta >>>= 7; }
      bytes[at++] = delta;
      this.at[list] = at;
    }

    finish() {
      this.at = null;
      this.last = null;
      // Начала списков — 32-битными (байт меньше 4 ГБ); счёт записей — для сводки.
      this.start = Uint32Array.from(this.start);
      this.entries = this.count.reduce((sum, value) => sum + value, 0);
      return this;
    }

    add(list, target) {
      const bytes = this.bytes, start = this.start[list], end = this.start[list + 1];
      if (this.dense[list]) {
        for (let at = start; at < end; at++) {
          let byte = bytes[at];
          const base = (at - start) << 3;
          while (byte) { const low = byte & -byte; target[base + 31 - Math.clz32(low)]++; byte ^= low; }
        }
        return;
      }
      let value = -1;
      for (let at = start; at < end;) {
        let byte = bytes[at++], delta = byte & 0x7F, shift = 7;
        while (byte & 0x80) { byte = bytes[at++]; delta |= (byte & 0x7F) << shift; shift += 7; }
        value += delta;
        target[value]++;
      }
    }

    copy(list, out, from) {
      const bytes = this.bytes, start = this.start[list], end = this.start[list + 1];
      let to = from;
      if (this.dense[list]) {
        for (let at = start; at < end; at++) {
          let byte = bytes[at];
          const base = (at - start) << 3;
          while (byte) { const low = byte & -byte; out[to++] = base + 31 - Math.clz32(low); byte ^= low; }
        }
        return to;
      }
      let value = -1;
      for (let at = start; at < end;) {
        let byte = bytes[at++], delta = byte & 0x7F, shift = 7;
        while (byte & 0x80) { byte = bytes[at++]; delta |= (byte & 0x7F) << shift; shift += 7; }
        value += delta;
        out[to++] = value;
      }
      return to;
    }

    get byteLength() { return this.bytes.byteLength + this.start.byteLength + this.count.byteLength + this.dense.byteLength; }
  }

  // Места кодов уровня: первое место каждого кода — массивом, остальные — сжатыми списками и только у кодов, которые в
  // тексте повторяются (у окна 16 — 3 % кодов); такой код находится двоичным поиском. Места кода — по возрастанию.
  class Places {
    constructor(positionCode, first) {
      const distinct = first.length, size = positionCode.length, count = new Uint32Array(distinct);
      for (let place = 0; place < size; place++) count[positionCode[place]]++;
      const repeated = [];
      for (let code = 0; code < distinct; code++) if (count[code] > 1) repeated.push(code);
      this.first = first;
      this.repeated = Int32Array.from(repeated);
      const rank = new Int32Array(distinct).fill(-1);
      this.repeated.forEach((code, at) => { rank[code] = at; });
      this.extra = new Lists(repeated.length, size);
      for (let pass = 0; pass < 2; pass++) {
        for (let place = 0; place < size; place++) {
          const code = positionCode[place], at = rank[code];
          if (at < 0 || place === first[code]) continue;
          if (pass) this.extra.put(at, place); else this.extra.measure(at, place);
        }
        if (!pass) this.extra.allocate();
      }
      this.extra.finish();
    }

    rankOf(code) {
      const repeated = this.repeated;
      let low = 0, high = repeated.length - 1;
      while (low <= high) {
        const middle = (low + high) >>> 1, value = repeated[middle];
        if (value === code) return middle;
        if (value < code) low = middle + 1; else high = middle - 1;
      }
      return -1;
    }

    count(code) {
      const at = this.rankOf(code);
      return at < 0 ? 1 : 1 + this.extra.count[at];
    }

    copy(code, out, from) {
      out[from] = this.first[code];
      const at = this.rankOf(code);
      return at < 0 ? from + 1 : this.extra.copy(at, out, from + 1);
    }

    get byteLength() { return this.first.byteLength + this.repeated.byteLength + this.extra.byteLength; }
  }

  // Дерево по словам (автор 2026-12-06: «можно не хранить всю книгу, хранить только адреса слов а слова сложить в
  // сет» — «делай, сначала в копии и замерь» — «поправь оба места и перемерь» — «делай, ставь в страницу»). Хранятся
  // книга и адреса слов: начала слов, упорядоченные по самому слову (heads), и концы слов, упорядоченные по слову,
  // прочитанному от конца (tails), — по 4 байта на слово в каждую сторону, а не на каждый символ, как было у дерева по
  // символам (суффиксных массивов). Первый шаг сверки при окнах по центру (index: 'tree'); набранное у якоря — от
  // курсора влево или от начала вправо, сколько видит окно уровня:
  //   - окно, которое видит 5 символов и больше (окно 16 — 9): сначала ищется слово у якоря — спуском по heads или
  //     tails с допуском ошибок (замена, лишний символ набранного, лишний символ книги), потом символы рядом
  //     (разделители, соседние слова) сверяются прямо по книге наименьшим числом правок; всего ошибок — не больше
  //     допуска. Если слово у якоря упирается в край набранного (где слово кончается в книге, неизвестно) — как узкое
  //     окно;
  //   - лишний разделитель внутри слова у якоря («кня зь»): при допуске ошибок слово ищется ещё и склеенным со
  //     следующим словом, убранные разделители — ошибки (как лишний символ у дерева по символам);
  //   - узкие окна (до 4 символов, обычно посреди слова) — по местам символов книги: без ошибок — по местам символа
  //     якоря, с ошибками — по местам первых errors + 1 символов (у места, где не больше errors замен, хотя бы один из
  //     них совпал). Места символов держатся только на время одного ответа (release), на «Войне и мире» — до 2.4 МБ.
  // Допуск ошибок прежний: окно в 1 символ — 0, до 4 символов — 1, дальше — 2; сначала точно, нет точного — с одной,
  // потом с двумя. Места без ошибок берутся все и не проверяются (их код заведомо содержит код якоря), остальные —
  // тем же вхождением кода якоря и порогом (λ и полоса от лучшего), что у указателя «бит → коды».
  // Замер на «Войне и мире» (1, 2, 4, 16; 60 запросов на клетку, 14 клеток) против дерева по символам: память 16.1 →
  // 4.0 МБ (книга 1.8 + адреса слов 2.2), подготовка 1.4 → 0.8 с; верный следующий символ тот же во всех клетках, кроме
  // пропущенного пробела у конца 47 → 45 % (один запрос из 60, оба ответа неверные); ответ тот же в 789 из 840; отклик
  // медиана 93 → 76 мс, 90 % 166 → 132 мс, худший 265 → 214 мс.
  class WordTree {
    constructor(memory) {
      const index = memory.index, size = memory.size, base = memory.alphabet.length + 1;
      this.index = index;
      this.size = size;
      const letter = this.letter = Uint8Array.from(memory.alphabet, (symbol) => (/^[\p{L}\p{M}]/u.test(symbol) ? 1 : 0));
      let words = 0;
      for (let p = 0; p < size; p++) if (letter[index[p]] && (p === 0 || !letter[index[p - 1]])) words++;
      const starts = new Int32Array(words), ends = new Int32Array(words);
      let longest = 0;
      for (let p = 0, s = 0, e = 0; p < size; p++) {
        if (!letter[index[p]]) continue;
        if (p === 0 || !letter[index[p - 1]]) starts[s++] = p;
        if (p === size - 1 || !letter[index[p + 1]]) { ends[e] = p + 1; longest = Math.max(longest, p + 1 - starts[e]); e++; }
      }
      // heads — по тому, что стоит от начала слова вправо; tails — по тому, что стоит от конца слова влево. symbolAt —
      // номер символа + 1 (0 — за краем книги). Глубина упорядочения — самое длинное слово книги и запас на две ошибки
      // «лишний символ книги».
      this.headAt = (s, d) => (s + d < size ? index[s + d] + 1 : 0);
      this.tailAt = (e, d) => (e - 1 - d >= 0 ? index[e - 1 - d] + 1 : 0);
      this.depth = Math.min(64, longest + 2);
      this.heads = WordTree.sorted(starts, this.headAt, base, this.depth);
      this.tails = WordTree.sorted(ends, this.tailAt, base, this.depth);
      this.words = words;
      this.bytes = this.heads.byteLength + this.tails.byteLength;
      this.number = new Map(memory.alphabet.map((symbol, n) => [symbol, n]));
      this.cache = null;  // места символов книги на время одного ответа
      this.row = new Int32Array(64);
      this.next = new Int32Array(64);
    }

    // Адреса по первым depth символам: поразрядная сортировка с последнего символа.
    static sorted(entries, symbolAt, base, depth) {
      let order = entries, next = new Int32Array(entries.length);
      const count = new Int32Array(base + 1);
      for (let d = depth - 1; d >= 0; d--) {
        count.fill(0);
        for (let k = 0; k < order.length; k++) count[symbolAt(order[k], d) + 1]++;
        for (let c = 0; c < base; c++) count[c + 1] += count[c];
        for (let k = 0; k < order.length; k++) { const i = order[k]; next[count[symbolAt(i, d)]++] = i; }
        [order, next] = [next, order];
      }
      return order;
    }

    // Отрезки массива, чьё начало совпадает с запросом query (номера символов, −1 — символа нет в книге) не больше чем с
    // errors ошибками (замена, лишний символ запроса, лишний символ книги): четвёрки [lo, hi, ошибок, пройдено символов
    // книги]. Лишний символ допускается и у первого символа запроса: запрос — слово от границы, а не от якоря, и на
    // границе тоже бывает опечатка («жрасклад» — пробел перед «расклад» заменён буквой; найдено на тесте
    // test_tree_index_answers_like_codes).
    ranges(array, symbolAt, query, errors) {
      const found = [], length = query.length, depthLimit = this.depth;
      const bound = (lo, hi, depth, symbol) => {  // первый индекс в [lo, hi), где символ на глубине depth больше symbol
        while (lo < hi) { const middle = (lo + hi) >>> 1; if (symbolAt(array[middle], depth) <= symbol) lo = middle + 1; else hi = middle; }
        return lo;
      };
      const walk = (lo, hi, depth, at, used) => {  // depth — пройдено символов книги, at — символов запроса
        if (at === length) { found.push(lo, hi, used, depth); return; }
        if (depth >= depthLimit) return;  // глубже массив не упорядочен
        const wanted = query[at] + 1;
        if (used < errors) walk(lo, hi, depth, at + 1, used + 1);  // символ запроса лишний
        if (used >= errors) {
          if (wanted <= 0) return;
          const from = bound(lo, hi, depth, wanted - 1), to = bound(from, hi, depth, wanted);
          if (from < to) walk(from, to, depth + 1, at + 1, used);
          return;
        }
        for (let k = lo; k < hi;) {
          const symbol = symbolAt(array[k], depth), to = bound(k, hi, depth, symbol);
          if (symbol > 0) {
            walk(k, to, depth + 1, at + 1, used + (symbol === wanted ? 0 : 1));  // совпадение или замена
            walk(k, to, depth + 1, at, used + 1);  // символ книги лишний (в запросе пропущен)
          }
          k = to;
        }
      };
      walk(0, array.length, 0, 0, 0);
      return found;
    }

    // Наименьшее число правок между seq (по порядку от места from наружу) и символами книги от from в сторону direction;
    // длина куска книги — любая в пределах ±r от длины seq. Возвращает [правок, длина куска] или null (правок больше r).
    close(seq, from, direction, r) {
      const index = this.index, size = this.size, m = seq.length, most = m + r;
      if (!m) return [0, 0];
      if (this.row.length <= most) { this.row = new Int32Array(most + 1); this.next = new Int32Array(most + 1); }
      let row = this.row, next = this.next;
      for (let a = 0; a <= most; a++) row[a] = a;
      for (let i = 1; i <= m; i++) {
        next[0] = i;
        let low = i;
        for (let a = 1; a <= most; a++) {
          const at = from + direction * (a - 1), symbol = at >= 0 && at < size ? index[at] : -2;
          const value = Math.min(row[a] + 1, next[a - 1] + 1, row[a - 1] + (symbol === seq[i - 1] ? 0 : 1));
          next[a] = value;
          if (value < low) low = value;
        }
        if (low > r) return null;
        [row, next] = [next, row];
      }
      let best = null;
      for (let a = Math.max(0, m - r); a <= most; a++) {
        if (row[a] <= r && (!best || row[a] < best[0] || (row[a] === best[0] && Math.abs(a - m) < Math.abs(best[1] - m)))) best = [row[a], a];
      }
      return best;
    }

    // Места книги для первого шага сверки (Memory.matchWhole): {first — лучшее вхождение кода якоря, ends — места не хуже
    // порога, по возрастанию}.
    ends(memory, level, codes, tail, anchor, forward) {
      const size = this.size, most = level.grid.left, own = codes[0][anchor];
      const numberOf = (at) => { const number = this.number.get(tail[at]); return number === undefined ? -1 : number; };
      const typed = [];  // от якоря наружу, сколько видит окно: у курсора — влево, у начала набранного — вправо
      for (let d = 0; d <= most; d++) {
        const at = forward ? anchor + d : anchor - d;
        if (at < 0 || at >= tail.length) break;
        typed.push(numberOf(at));
      }
      const allowed = typed.length <= 1 ? 0 : typed.length <= 4 ? 1 : 2;
      const seq = [];  // набранное от якоря наружу по всему хвосту — слово у якоря и соседние берутся целиком
      for (let at = anchor; at >= 0 && at < tail.length; at += forward ? 1 : -1) seq.push(numberOf(at));
      const exactWords = typed.length > 4 ? this.byWords(seq, forward, typed.length, 0) : null, wide = exactWords !== null;
      // Места без ошибок: код места заведомо содержит код якоря (сходство 1) — берутся все, сверка кодом не нужна.
      const exact = wide ? Int32Array.from(new Set(Array.from(exactWords, (key) => Math.floor(key / 4)))) : this.exact(typed, forward);
      if (exact.length) return {first: 1, ends: exact};
      const candidates = wide ? (errors) => this.byWords(seq, forward, typed.length, errors) : (errors) => this.scan(typed, forward, errors);
      const stamp = memory.stamp, out = memory.out;
      let checked = new Int32Array(0), places = [], values = [], first = 0;
      for (let errors = 1; errors <= allowed; errors++) {
        const keys = candidates(errors);  // место · 4 + ошибок, по возрастанию
        let fresh = 0, previous = 0, last = -1;
        for (let k = 0; k < keys.length; k++) {
          const place = Math.floor(keys[k] / 4);
          if (place === last) continue;
          last = place;
          while (previous < checked.length && checked[previous] < place) previous++;
          if (previous < checked.length && checked[previous] === place) continue;  // оценено при меньшем допуске
          const count = memory.spanBits(level, memory.index, size, level.book, place, 0), marker = memory.nextMark();
          for (let b = 0; b < count; b++) stamp[out[b]] = marker;
          let shared = 0;
          for (const bit of own) if (stamp[bit] === marker) shared++;
          const value = own.length ? shared / own.length : 0;
          fresh++; places.push(place); values.push(value);
          if (value > first) first = value;
        }
        if (fresh) checked = Int32Array.from(places).sort();
        if (first >= 1) break;  // лучше не будет
      }
      const floor = Math.max(memory.options.lambda, first * memory.options.band), chosen = [];
      for (let n = 0; n < places.length; n++) if (values[n] >= floor) chosen.push(places[n]);
      return {first, ends: Int32Array.from(chosen).sort()};
    }

    // Места символа книги — одним проходом по книге; держатся до конца ответа (release): окна 1, 2 и 4 видят одни и те
    // же символы у якоря и берут из этих мест свои.
    positionsOf(symbol) {
      if (!this.cache) this.cache = new Map();
      let positions = this.cache.get(symbol);
      if (positions) return positions;
      const index = this.index, size = this.size, found = [];
      for (let p = 0; p < size; p++) if (index[p] === symbol) found.push(p);
      positions = Int32Array.from(found);
      this.cache.set(symbol, positions);
      return positions;
    }

    release() { this.cache = null; }

    // Узкие окна без ошибок: места, где символы у места совпадают с набранным, — из мест символа якоря.
    exact(typed, forward) {
      if (typed[0] < 0) return new Int32Array(0);
      const positions = this.positionsOf(typed[0]), length = typed.length;
      if (length === 1) return positions.slice();
      const index = this.index, size = this.size, found = [];
      for (const p of positions) {
        let same = true;
        for (let d = 1; d < length && same; d++) {
          const at = forward ? p + d : p - d;
          same = at >= 0 && at < size && index[at] === typed[d];
        }
        if (same) found.push(p);
      }
      return Int32Array.from(found);
    }

    // Узкие окна с ошибками: места, где символы у места совпадают с набранным с не больше чем errors заменами. Набранных
    // символов больше, чем ошибок, — значит, хотя бы один из первых errors + 1 символов совпал с книгой: места берутся из
    // мест этих символов, каждое — по первому совпавшему символу, без повторов (тот же набор, что у прохода по всей
    // книге). Ключи — место · 4 + замен, по возрастанию.
    scan(typed, forward, errors) {
      const index = this.index, size = this.size, length = typed.length, found = [];
      const symbolAt = (p, d) => { const at = forward ? p + d : p - d; return at >= 0 && at < size ? index[at] : -2; };
      for (let d = 0; d <= errors && d < length; d++) {
        if (typed[d] < 0) continue;
        for (const q of this.positionsOf(typed[d])) {
          const p = forward ? q - d : q + d;
          if (p < 0 || p >= size) continue;
          let earlier = false;
          for (let e = 0; e < d && !earlier; e++) earlier = symbolAt(p, e) === typed[e];
          if (earlier) continue;  // место уже взято по более раннему символу
          let wrong = d;
          for (let e = d + 1; e < length && wrong <= errors; e++) if (symbolAt(p, e) !== typed[e]) wrong++;
          if (wrong <= errors) found.push(p * 4 + wrong);
        }
      }
      return Float64Array.from(found).sort();
    }

    // Широкие окна: места по слову у якоря. seq — набранное от якоря наружу по всему хвосту набранного (у курсора —
    // влево, у начала — вправо); window — сколько символов видит окно. Лишний разделитель внутри слова у якоря: при
    // допуске ошибок слово ищется ещё и склеенным со следующим наружу словом, убранные разделители — ошибки.
    // null — слово у якоря упирается в край набранного или его нет в окне (тогда места ищутся как у узкого окна).
    byWords(seq, forward, window, errors) {
      const plain = this.wordPlaces(seq, forward, window, errors);
      if (plain === null || errors === 0) return plain;
      const letter = this.letter, isLetter = (symbol) => symbol >= 0 && letter[symbol];
      let g = 0;
      while (g < seq.length && !isLetter(seq[g])) g++;
      let m = 0;
      while (g + m < seq.length && isLetter(seq[g + m])) m++;
      const from = g + m;
      let gap = 0;
      while (from + gap < seq.length && !isLetter(seq[from + gap])) gap++;
      if (!gap || gap > errors || from + gap >= seq.length) return plain;
      const glued = this.wordPlaces(seq.slice(0, from).concat(seq.slice(from + gap)), forward, window - gap, errors - gap);
      if (!glued || !glued.length) return plain;
      const both = new Float64Array(plain.length + glued.length);
      both.set(plain);
      for (let k = 0; k < glued.length; k++) both[plain.length + k] = glued[k] + gap;
      return both.sort();
    }

    // Слово у якоря (якорь в нём) или ближайшее к якорю слово (у якоря — разделители) — по адресам слов, потом
    // остальное, что видит окно, — по книге. Слово берётся целиком, до следующего разделителя:
    //   курсор, якорь в слове:          слово — по началам (heads), место = начало + длина − 1, остальное — левее начала;
    //   курсор, у якоря разделители:     слово — по концам (tails), разделители — правее конца, остальное — левее слова;
    //   начало, якорь в слове:          слово — по концам, место = конец − длина, остальное — правее конца;
    //   начало, у якоря разделители:     слово — по началам, разделители — левее начала, остальное — правее слова.
    wordPlaces(seq, forward, window, errors) {
      const letter = this.letter, size = this.size, found = [];
      const isLetter = (symbol) => symbol >= 0 && letter[symbol];
      let g = 0;
      while (g < seq.length && !isLetter(seq[g])) g++;
      let m = 0;
      while (g + m < seq.length && isLetter(seq[g + m])) m++;
      if (!m || g + m >= seq.length || g >= window) return null;
      const seps = seq.slice(0, g), outward = seq.slice(g, g + m), rest = seq.slice(g + m, Math.max(g + m, window));
      const fromHead = forward ? g > 0 : g === 0;
      const word = g === 0 ? outward.slice().reverse() : outward;  // в том порядке, в каком слово читается от границы
      const array = fromHead ? this.heads : this.tails, symbolAt = fromHead ? this.headAt : this.tailAt;
      const spans = this.ranges(array, symbolAt, word, Math.min(errors, Math.max(0, m - 1)));
      const away = forward ? 1 : -1;
      for (let k = 0; k < spans.length; k += 4) {
        const used = spans[k + 2], took = spans[k + 3];
        for (let r = spans[k]; r < spans[k + 1]; r++) {
          const boundary = array[r];  // heads — начало слова книги, tails — конец (за последней буквой)
          let place, restFrom, edits = used;
          if (g === 0) {
            if (forward) { place = boundary - took; restFrom = boundary; } else { place = boundary + took - 1; restFrom = boundary - 1; }
          } else {
            const inner = fromHead ? boundary - 1 : boundary, towards = fromHead ? -1 : 1;
            const fit = this.close(seps.slice().reverse(), inner, towards, errors - edits);
            if (!fit || !fit[1]) continue;
            edits += fit[0];
            place = inner + towards * (fit[1] - 1);
            restFrom = fromHead ? boundary + took : boundary - took - 1;
          }
          const restFit = this.close(rest, restFrom, away, errors - edits);
          if (!restFit) continue;
          edits += restFit[0];
          if (place >= 0 && place < size) found.push(place * 4 + edits);
        }
      }
      return Float64Array.from(found).sort();
    }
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
      this.top = new Int8Array(this.codeLength);  // старший номер бита набора, зажёгший бит кода (для текущего кода)
      this.out = new Int32Array(this.codeLength);  // биты кода, который считается сейчас (окна на весь текст)
      this.mark = 0;
      this.levels = [];
      this.seconds = {};
    }

    // Пометки «уже посчитано» — растущий номер в массивах Int32 (stamp, seenStamp, layerStamp): номер больше 2^31
    // в такой массив не ложится, и после нескольких тысяч нажатий (сотни тысяч сверок на каждое) пометки перестали бы
    // совпадать — ответ стал бы неверным. Поэтому задолго до предела, в начале очередного кода, все пометки
    // стираются и счёт идёт заново. nextMark — номер для одного кода, который не держит других пометок.
    fresh() {
      if (this.mark < 0x40000000) return;
      this.stamp.fill(0);
      if (this.seenStamp) { this.seenStamp.fill(0); this.layerStamp.fill(0); }
      this.mark = 0;
    }

    nextMark() {
      this.fresh();
      return ++this.mark;
    }

    bitsOf(symbol) {
      let found = this.known.get(symbol);
      if (found === undefined) {
        // Непечатаемый символ бит символа не даёт: на месте его бит стоит −1.
        found = !this.options.blankBits && isBlank(symbol) ? new Array(this.depth).fill(-1) : symbolBits(symbol, this.depth, this.codeLength);
        this.known.set(symbol, found);
      }
      return found;
    }

    // Наборы бит символа для левой и правой стороны окна (окна по центру позиции): свои, не те, что у самого символа.
    sideBits(symbol, family) {
      const key = family + symbol;
      let found = this.known.get(key);
      if (found === undefined) {
        found = !this.options.blankBits && isBlank(symbol) ? new Array(this.depth).fill(-1) : symbolBits(symbol, this.depth, this.codeLength, family);
        this.known.set(key, found);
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
      this.blankSymbol = Uint8Array.from(this.alphabet, (symbol) => (isBlank(symbol) ? 1 : 0));  // пробел, перевод строки…
      // Метки символов для счёта «на скольких слоях символ виден» (окна на весь текст; набранное — до fitSymbols символов).
      const kinds = Math.max(found.alphabet.length, this.options.fitSymbols, 512);
      this.seenStamp = new Int32Array(kinds); this.layerStamp = new Int32Array(kinds);
      this.symbolCount = new Int32Array(kinds); this.symbolList = new Int32Array(kinds);
      this.index = narrow(found.index, found.alphabet.length);  // номер символа — в байт, пока символов не больше 256
      this.size = symbols.length;
      this.seconds.normalise = (now() - clock) / 1000;
      // Таблица бит алфавита: (символ, слой) → бит.
      this.table = new Int32Array(this.alphabet.length * this.depth);
      this.alphabet.forEach((symbol, s) => this.table.set(this.bitsOf(symbol), s * this.depth));
      this.tables = {centre: this.table, left: this.table, right: this.table};
      if (this.options.windows === 'centre') {
        for (const side of ['left', 'right']) {
          this.tables[side] = new Int32Array(this.alphabet.length * this.depth);
          this.alphabet.forEach((symbol, s) => this.tables[side].set(this.sideBits(symbol, side), s * this.depth));
        }
      }
      this.levels = [];
      for (const width of this.widths) {
        progress(`окно ${width}`);
        clock = now();
        const level = this.options.windows === 'cursor' ? this.level(width) : this.levelWhole(width);
        level.seconds = (now() - clock) / 1000;
        this.levels.push(level);
      }
      this.seconds.levels = this.levels.reduce((sum, level) => sum + level.seconds, 0);
      this.tree = null;
      if (this.levels.some((level) => level.tree)) {
        progress('адреса слов');
        clock = now();
        this.tree = new WordTree(this);
        this.seconds.tree = (now() - clock) / 1000;
      }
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
        const marker = this.nextMark();
        let a = 0, b = 0, ones = 0;
        const reach = Math.min(width - 1, p);
        for (let distance = 0; distance <= reach; distance++) {
          const row = index[p - distance] * depth, layers = layersAt[distance];
          for (let rank = 0; rank < layers; rank++) {
            const bit = table[row + rank];
            if (bit >= 0 && stamp[bit] !== marker) { stamp[bit] = marker; a ^= first[bit]; b ^= second[bit]; ones++; }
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
      // Единиц в коде не больше суммы слоёв по всем местам окна; у очень широкого окна она не влезает в байт.
      const Counts = layersAt.reduce((sum, layers) => sum + layers, 0) > 255 ? Uint16Array : Uint8Array;
      const ones = Counts.from(onesList);
      // Места текста, собранные по коду (у кода — по возрастанию).
      const places = new Places(positionCode, Int32Array.from(codeFirst));
      // Индекс «бит → коды, где он стоит»: два прохода по разным кодам (длины списков, потом запись).
      const postings = new Lists(length, distinct);
      const visit = (code, each) => {
        const p = codeFirst[code], marker = this.nextMark(), reach = Math.min(width - 1, p);
        for (let distance = 0; distance <= reach; distance++) {
          const row = index[p - distance] * depth, layers = layersAt[distance];
          for (let rank = 0; rank < layers; rank++) {
            const bit = table[row + rank];
            if (bit >= 0 && stamp[bit] !== marker) { stamp[bit] = marker; each(bit, code); }
          }
        }
      };
      for (let code = 0; code < distinct; code++) visit(code, (bit, id) => postings.measure(bit, id));
      postings.allocate();
      for (let code = 0; code < distinct; code++) visit(code, (bit, id) => postings.put(bit, id));
      postings.finish();
      // Точная часть незаполненного окна: near[r − 1][код] — сколько в коде бит, зажжённых слоем не ниже r (такие биты
      // ставят только символы ближе ширины соответствующего слоя; KeyholeTextCoder.near_ones).
      const layersCount = fields.length, top = this.top;
      const near = Array.from({length: Math.max(0, layersCount - 1)}, () => new Counts(distinct));
      if (this.options.unfilledExact && layersCount > 1) {
        const lit = new Int32Array(layersAt.reduce((sum, layers) => sum + layers, 0)), tally = new Int32Array(layersCount);
        for (let code = 0; code < distinct; code++) {
          const p = codeFirst[code], marker = this.nextMark(), reach = Math.min(width - 1, p);
          let count = 0;
          for (let distance = 0; distance <= reach; distance++) {
            const row = index[p - distance] * depth, layers = layersAt[distance];
            for (let rank = 0; rank < layers; rank++) {
              const bit = table[row + rank];
              if (bit < 0) continue;
              if (stamp[bit] !== marker) { stamp[bit] = marker; top[bit] = rank; lit[count++] = bit; } else if (rank > top[bit]) top[bit] = rank;
            }
          }
          tally.fill(0);
          for (let k = 0; k < count; k++) tally[top[lit[k]]]++;
          for (let rank = layersCount - 1, sum = 0; rank >= 1; rank--) { sum += tally[rank]; near[rank - 1][code] = sum; }
        }
      }
      const codeOf = narrow(positionCode, distinct);
      const bytes = codeOf.byteLength + ones.byteLength + places.byteLength + postings.byteLength
        + distinct * Counts.BYTES_PER_ELEMENT  // + счётчик общих бит на код
        + near.reduce((sum, counts) => sum + counts.byteLength, 0);
      return {width, base, fields, layersAt, distinct, ones, positionCode: codeOf, places, postings, near,
        shared: new Counts(distinct), bytes, onesMean: onesList.reduce((sum, value) => sum + value, 0) / Math.max(1, distinct),
        reach: Math.max(1, Math.round(width * this.options.reach))};
    }

    // Сколько в коде последней позиции symbols бит, зажжённых слоем не ниже layer (KeyholeTextCoder.near_bits).
    nearBits(level, symbols, layer) {
      const found = new Set(), reach = Math.min(level.width, symbols.length);
      for (let distance = 0; distance < reach; distance++) {
        const bits = this.bitsOf(symbols[symbols.length - 1 - distance]);
        for (let rank = layer; rank < level.layersAt[distance]; rank++) if (bits[rank] >= 0) found.add(bits[rank]);
      }
      return found.size;
    }

    // Разные биты кода окна внимания, которое кончается на последнем символе symbols.
    codeBits(level, symbols) {
      const marker = this.nextMark(), stamp = this.stamp, found = [];
      const reach = Math.min(level.width, symbols.length);
      for (let distance = 0; distance < reach; distance++) {
        const bits = this.bitsOf(symbols[symbols.length - 1 - distance]), layers = level.layersAt[distance];
        for (let rank = 0; rank < layers; rank++) {
          if (bits[rank] >= 0 && stamp[bits[rank]] !== marker) { stamp[bits[rank]] = marker; found.push(bits[rank]); }
        }
      }
      return found;
    }

    // Набранный текст через память: на каждом уровне сходство кода позиции курсора с кодами книги и продолжения по
    // голосам мест с ближайшими кодами (BookMemory.see). Сходство — косинусное (§2.2.4). Пока набрано меньше ширины
    // окна — вхождение (§2.2.2) с точной ближней частью (TextLevel.unfilled_similarity): ближние позиции, которые
    // набранное заполняет целиком, у места книги не должны нести лишних бит; прощается только ненабранное.
    see(text) {
      const started = now();
      const symbols = split(clean(text, this.options.lowercase));
      const lambda = this.options.lambda;
      const levels = this.levels.map((level) => {
        if (level.whole) return this.seeWhole(level, symbols);
        const full = symbols.length >= level.width;
        const bits = this.codeBits(level, symbols), own = bits.length;
        if (!own) return {width: level.width, best: 0, activation: 0, full, voters: 0, continuations: [], before: []};
        const shared = level.shared.fill(0), {postings, ones, distinct} = level;
        for (const bit of bits) postings.add(bit, shared);
        let similarity = (code) => (full ? shared[code] / Math.sqrt(own * Math.max(ones[code], 1)) : shared[code] / own);
        if (!full && this.options.unfilledExact && level.near.length) {
          // Точная часть — ширина самого широкого слоя, который набранное заполняет целиком; layer — сколько слоёв
          // видят позицию сразу за ней.
          const span = Math.max(...level.fields.filter((field) => field <= Math.max(1, symbols.length)));
          const layer = level.layersAt[span], mine = this.nearBits(level, symbols, layer), theirs = level.near[layer - 1];
          similarity = (code) => shared[code] / Math.sqrt(own * ((own - mine) + Math.max(theirs[code], mine)));
        }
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
            if (value >= floor) { chosen.push(code); values.push(value); voters += level.places.count(code); }
          }
          const places = new Int32Array(voters), weights = new Float64Array(voters);
          let at = 0;
          chosen.forEach((code, n) => {
            const from = at;
            at = level.places.copy(code, places, at);
            weights.fill(values[n], from, at);
          });
          continuations = this.branches(places, weights, level.reach, this.options.branches, this.options.floor);
        }
        return {width: level.width, best, activation: Math.min(1, Math.max(0, (best - lambda) / Math.max(1e-9, 1 - lambda))),
          full, voters, continuations, before: []};
      });
      const sight = {symbols, levels, ms: 0};
      if (this.options.stretch && this.levels.length && this.levels[0].whole) {  // у окон у курсора правила нет
        levels.forEach((answer, n) => this.beforeWhole(this.levels[n], symbols, answer));
        this.gate(sight);
      }
      if (this.tree) this.tree.release();  // места символов книги — только на время ответа
      sight.ms = now() - started;
      return sight;
    }

    // Правило молчания (этап вывода, шаг 4): память говорит, когда хотя бы один уровень узнал отрезок набранного не
    // короче options.gate символов (или всё набранное, если оно короче). Иначе набранное ей незнакомо — случайные
    // буквы, которых в книге нет дальше двух-трёх символов подряд, — и продолжения не показываются ни на одном уровне.
    // Для продолжения счёт идёт по отрезкам у курсора (span), для начала — по отрезкам от первой позиции (spanBefore).
    gate(sight) {
      const need = Math.min(sight.symbols.length, this.options.gate);
      const known = (field) => sight.levels.reduce((most, level) => Math.max(most, level[field] || 0), 0);
      // known: сколько символов набранного узнано у курсора (after) и у начала (before), сколько нужно, чтобы говорить.
      sight.known = {after: known('span'), before: known('spanBefore'), need, typed: Math.min(sight.symbols.length, this.options.fitSymbols)};
      if (!(this.options.gate > 0)) return;
      for (const level of sight.levels) {
        if (sight.known.after < need) { level.continuations = []; level.fixAfter = []; level.edgeAfter = []; }
        if (sight.known.before < need) { level.before = []; level.fixBefore = []; level.edgeBefore = []; }
      }
    }

    // ------------------------------------------------------------------ окна на весь текст (WholeTextCoder, TextLevel.respond)
    // Автор 2026-12-05: «сделай окна на весь текст как в моем методе», «убери биты позиции», «кодируется весь входящий
    // текст и потом ищутся похожие коды в памяти». Сетка окон лежит на тексте неподвижно: окна слоя шириной w идут через
    // 2w/3 символа от начала текста. Код позиции — первые k бит набора каждого символа, k — число слоёв, чьи накрывшие
    // позицию окна его видят (по обе стороны от позиции); бит самих окон в коде нет. Как позиция легла на окна — её фаза;
    // фазы повторяются через period позиций.

    // Сетка уровня: период фаз и сколько символов слева и справа от позиции видят накрывшие её окна каждого слоя.
    grid(width, fields) {
      const gcd = (a, b) => (b ? gcd(b, a % b) : a);
      let period = 1;
      for (const field of fields) { const step = 2 * field / gcd(3, 2 * field); period = period * step / gcd(period, step); }
      const far = period * (Math.floor(8 * width / period) + 2);
      const reach = [], reachRight = [];
      for (const field of fields) {
        const left = new Int32Array(period), right = new Int32Array(period);
        for (let phase = 0; phase < period; phase++) {
          const place = far + phase, centre = 6 * place + 3;  // удвоенная середина символа, в третях символа
          const upper = Math.floor(centre / (4 * field));
          const lower = Math.min(Math.max(Math.floor((centre - 6 * field) / (4 * field)) + 1, 0), upper);
          left[phase] = place - Math.max(0, Math.ceil((4 * field * lower - 3) / 6));
          right[phase] = Math.ceil((4 * field * upper + 6 * field - 3) / 6) - 1 - place;
        }
        reach.push(left); reachRight.push(right);
      }
      const most = (rows) => Math.max(...rows.map((row) => Math.max(...row)));
      return {period, reach, reachRight, left: most(reach), right: most(reachRight)};
    }

    // Биты кода позиции place текста index (size символов, наборы бит символов — table) при фазе phase: в this.out,
    // возвращает их число. За краями текста пусто.
    spanBits(level, index, size, table, place, phase) {
      this.fresh();  // пометки этого кода не должны пережить сброс
      if (level.sub) return this.subBits(level, index, size, table, place, phase);
      if (level.sided) return this.sidedBits(level, index, size, table, place);
      const {reach, reachRight} = level.grid, layers = level.fields.length, depth = this.depth;
      const seen = this.seenStamp, inLayer = this.layerStamp, count = this.symbolCount, symbols = this.symbolList;
      const tag = ++this.mark;
      let found = 0;
      for (let layer = 0; layer < layers; layer++) {
        const low = Math.max(0, place - reach[layer][phase]), high = Math.min(size - 1, place + reachRight[layer][phase]);
        const layerTag = ++this.mark;
        for (let at = low; at <= high; at++) {
          const symbol = index[at];
          if (inLayer[symbol] === layerTag) continue;  // на слое символ считается один раз
          inLayer[symbol] = layerTag;
          if (seen[symbol] !== tag) { seen[symbol] = tag; count[symbol] = 0; symbols[found++] = symbol; }
          count[symbol]++;
        }
      }
      const stamp = this.stamp, out = this.out, marker = ++this.mark;
      let ones = 0;
      for (let n = 0; n < found; n++) {
        const row = symbols[n] * depth, layersSeen = count[symbols[n]];
        for (let rank = 0; rank < layersSeen; rank++) {
          const bit = table[row + rank];
          if (bit >= 0 && stamp[bit] !== marker) { stamp[bit] = marker; out[ones++] = bit; }
        }
      }
      return ones;
    }

    // Саб-детекторы уровня (идея автора). У слоя шириной w своя ось — расстояние от курсора до символа со знаком (ноль у
    // курсора, минус слева, плюс справа). На оси subLayers слоёв саб-детекторов шириной w, w/2, w/4, …; устроены как
    // родители: соседние перекрываются на треть (шаг 2/3 ширины), саб-детектор k накрывает расстояния от (2k/3 − 1/2)
    // до (2k/3 + 1/2) своей ширины — точку накрывает один или два. Символ, который видит слой, зажигает по биту на
    // каждый накрывший его расстояние саб-детектор; бит — по ключу «sub/ширина слоя/саб-слой/номер/символ».
    // Возвращает: spans — как далеко видит слой; lists[слой][расстояние + span] — места бит в строке символа; keys.
    subSpace(level) {
      const count = this.options.subLayers, grid = level.grid, keys = [], lists = [];
      const spans = level.fields.map((_, layer) => Math.max(...grid.reach[layer], ...grid.reachRight[layer]));
      level.fields.forEach((field, layer) => {
        const span = spans[layer], base = [];
        for (let sub = 0; sub < count; sub++) {
          const width = field / 2 ** sub;
          const least = Math.floor(1.5 * (-span / width - 0.5)) + 1, most = Math.floor(1.5 * (span / width + 0.5));
          base.push({least, offset: keys.length});
          for (let k = least; k <= most; k++) keys.push([field, sub, k]);
        }
        const perDistance = [];
        for (let distance = -span; distance <= span; distance++) {
          const found = [];
          for (let sub = 0; sub < count; sub++) {
            const at = distance / (field / 2 ** sub);
            for (let k = Math.floor(1.5 * (at - 0.5)) + 1, last = Math.floor(1.5 * (at + 0.5)); k <= last; k++) found.push(base[sub].offset + k - base[sub].least);
          }
          perDistance.push(Int32Array.from(found));
        }
        lists.push(perDistance);
      });
      return {spans, lists, keys, rowSize: keys.length, rows: new Map()};
    }

    // Биты саб-детекторов символа на уровне: строка длиной rowSize (−1 — у непечатаемого символа без бит).
    subRow(level, symbol) {
      let row = level.sub.rows.get(symbol);
      if (row === undefined) {
        const blank = !this.options.blankBits && isBlank(symbol);
        row = Int32Array.from(level.sub.keys, ([field, sub, k]) => (blank ? -1 : Math.floor(textHash(`sub/${field}/${sub}/${k}/${symbol}`) * this.codeLength)));
        level.sub.rows.set(symbol, row);
      }
      return row;
    }

    // Биты кода позиции place с саб-детекторами: каждый символ, который видит слой (каждое его вхождение), зажигает
    // биты саб-детекторов, накрывших его расстояние до позиции. rows — строки бит символов (rowSize на символ).
    subBits(level, index, size, rows, place, phase) {
      const sub = level.sub, grid = level.grid, layers = level.fields.length, rowSize = sub.rowSize;
      const stamp = this.stamp, out = this.out, marker = ++this.mark;
      let ones = 0;
      for (let layer = this.options.subWidest ? layers - 1 : 0; layer < layers; layer++) {
        const low = Math.max(0, place - grid.reach[layer][phase]), high = Math.min(size - 1, place + grid.reachRight[layer][phase]);
        const lists = sub.lists[layer], shift = sub.spans[layer] - place;
        for (let at = low; at <= high; at++) {
          const row = index[at] * rowSize, list = lists[at + shift];
          for (let n = 0; n < list.length; n++) {
            const bit = rows[row + list[n]];
            if (bit >= 0 && stamp[bit] !== marker) { stamp[bit] = marker; out[ones++] = bit; }
          }
        }
      }
      return ones;
    }

    // Сетка уровня с окнами по центру позиции: слой шириной w видит ⌊w/2⌋ символов в каждую сторону; фаз нет.
    gridCentre(fields) {
      const radii = fields.map((field) => Math.floor(field / 2)), most = radii[radii.length - 1];
      const within = Int32Array.from({length: most + 1}, (_, distance) => radii.filter((radius) => radius >= distance).length);
      return {period: 1, reach: radii.map((radius) => Int32Array.of(radius)), reachRight: radii.map((radius) => Int32Array.of(radius)),
        left: most, right: most, within};
    }

    // Биты кода позиции place при окнах по центру: сам символ — все слои, свой набор бит; символ слева или справа —
    // первые k бит набора своей стороны, k — число слоёв, которые до него дотягиваются (по ближайшему вхождению с этой
    // стороны). tables — наборы бит: centre, left, right.
    sidedBits(level, index, size, tables, place) {
      const {within, left: most} = level.grid, layers = level.fields.length, depth = this.depth;
      const stamp = this.stamp, out = this.out, seen = this.seenStamp, marker = ++this.mark;
      let ones = 0;
      const light = (table, symbol, count) => {
        const row = symbol * depth;
        for (let rank = 0; rank < count; rank++) {
          const bit = table[row + rank];
          if (bit >= 0 && stamp[bit] !== marker) { stamp[bit] = marker; out[ones++] = bit; }
        }
      };
      light(tables.centre, index[place], layers);
      let tag = ++this.mark;
      for (let distance = 1, far = Math.min(most, place); distance <= far; distance++) {
        const symbol = index[place - distance];
        if (seen[symbol] !== tag) { seen[symbol] = tag; light(tables.left, symbol, within[distance]); }
      }
      tag = ++this.mark;
      for (let distance = 1, far = Math.min(most, size - 1 - place); distance <= far; distance++) {
        const symbol = index[place + distance];
        if (seen[symbol] !== tag) { seen[symbol] = tag; light(tables.right, symbol, within[distance]); }
      }
      return ones;
    }

    // Уровень шириной width с окнами на всём тексте: разные коды позиций (отдельно по фазам), их места и индекс
    // «фаза, бит → коды».
    levelWhole(width) {
      const base = baseOf(width), fields = widthsFor(width, base), sided = this.options.windows === 'centre';
      const grid = sided ? this.gridCentre(fields) : this.grid(width, fields);
      const level = {width, base, fields, grid, whole: true, sided};
      let book = sided ? this.tables : this.table;
      if (this.options.subLayers > 0) {
        level.sub = this.subSpace(level);
        book = new Int32Array(this.alphabet.length * level.sub.rowSize);
        this.alphabet.forEach((symbol, number) => book.set(this.subRow(level, symbol), number * level.sub.rowSize));
      }
      level.book = book;
      if (this.options.index === 'tree' && sided && !level.sub) {
        // Без записей индекса: места ищут адреса слов книги (Memory.tree, WordTree), коды мест пересчитываются из книги.
        Object.assign(level, {tree: true, distinct: null, ones: null, phaseOf: null, places: null, postings: null, positionCode: null,
          shared: null, near: [], bytes: 0, onesMean: null, reach: Math.max(1, Math.round(width * this.options.reach))});
        return level;
      }
      const size = this.size, index = this.index, length = this.codeLength, period = grid.period, out = this.out;
      const first = randomWords(length, 0x9E3779B9 ^ width), second = randomWords(length, 0x85EBCA6B ^ (width * 7919));
      const salt = randomWords(period, 0x51ED270B ^ width);
      let capacity = 1024;
      while (capacity < 2 * size) capacity *= 2;
      const mask = capacity - 1;
      const keysA = new Uint32Array(capacity), keysB = new Uint32Array(capacity), slots = new Int32Array(capacity).fill(-1);
      const positionCode = new Int32Array(size);
      const firstPlace = [], onesList = [], phaseList = [];
      let most = 0;
      for (let place = 0; place < size; place++) {
        const phase = place % period, ones = this.spanBits(level, index, size, book, place, phase);
        let a = salt[phase], b = Math.imul(phase + 1, 0x9E3779B1);
        for (let k = 0; k < ones; k++) { a ^= first[out[k]]; b ^= second[out[k]]; }
        a >>>= 0; b >>>= 0;
        let slot = (a ^ Math.imul(b, 0x9E3779B1)) & mask;
        while (slots[slot] !== -1 && (keysA[slot] !== a || keysB[slot] !== b)) slot = (slot + 1) & mask;
        if (slots[slot] === -1) {
          slots[slot] = firstPlace.length; keysA[slot] = a; keysB[slot] = b;
          firstPlace.push(place); onesList.push(ones); phaseList.push(phase);
          if (ones > most) most = ones;
        }
        positionCode[place] = slots[slot];
      }
      const distinct = firstPlace.length;
      const Counts = most > 255 ? Uint16Array : Uint8Array;
      // Фаза кода нужна только сетке с несколькими фазами; у окон по центру она всегда 0.
      const ones = Counts.from(onesList), phaseOf = period > 1 ? (period > 255 ? Uint16Array : Uint8Array).from(phaseList) : null;
      const places = new Places(positionCode, Int32Array.from(firstPlace));
      // Индекс «фаза, бит → коды»: набранное сверяется только с местами своей фазы.
      const postings = new Lists(period * length, distinct);
      for (let pass = 0; pass < 2; pass++) {
        for (let code = 0; code < distinct; code++) {
          const phase = phaseOf ? phaseOf[code] : 0, from = phase * length;
          const count = this.spanBits(level, index, size, book, places.first[code], phase);
          for (let k = 0; k < count; k++) if (pass) postings.put(from + out[k], code); else postings.measure(from + out[k], code);
        }
        if (!pass) postings.allocate();
      }
      postings.finish();
      const codeOf = narrow(positionCode, distinct);
      const bytes = codeOf.byteLength + ones.byteLength + (phaseOf ? phaseOf.byteLength : 0) + places.byteLength + postings.byteLength
        + distinct * Counts.BYTES_PER_ELEMENT;
      Object.assign(level, {distinct, ones, phaseOf, positionCode: codeOf, places, postings,
        shared: new Counts(distinct), near: [], bytes,
        onesMean: onesList.reduce((sum, value) => sum + value, 0) / Math.max(1, distinct),
        reach: Math.max(1, Math.round(width * this.options.reach))});
      this.calibrate(level);
      return level;
    }

    // Сколько последних символов набранного сверяет уровень: все fitSymbols либо отрезок по масштабу уровня (fitScale).
    stretch(level) {
      const scale = this.options.fitScale;
      return scale > 0 ? Math.min(this.options.fitSymbols, Math.max(1, Math.round(scale * level.width))) : this.options.fitSymbols;
    }

    // Порог уровня по его фону (background): лучшее сходство, которого уровень достигает на отрезках книги с
    // перемешанными символами — тот же набор букв, порядка нет. Ниже этого сходства уровень молчит.
    calibrate(level) {
      const share = this.options.background;
      if (!(share > 0)) return;
      const span = this.stretch(level), samples = this.options.backgroundSamples, noise = randomWords(samples * (span + 1), 0xB5297A4D ^ level.width);
      const found = [];
      let used = 0;
      for (let sample = 0; sample < samples; sample++) {
        const at = span + (noise[used++] % Math.max(1, this.size - span));
        const piece = Array.from({length: span}, (_, n) => this.alphabet[this.index[at - span + n]]);
        for (let n = span - 1; n > 0; n--) { const k = noise[used++] % (n + 1); [piece[n], piece[k]] = [piece[k], piece[n]]; }
        found.push(this.matchWhole(level, piece, 0).best);
      }
      found.sort((a, b) => a - b);
      level.backgroundValue = found[Math.min(samples - 1, Math.floor(share * samples))];
      level.lambda = Math.max(this.options.lambda, Math.min(0.98, level.backgroundValue));
    }

    // Набранный текст tail как свой маленький текст: номера его символов и их наборы бит.
    typedText(tail, level = null) {
      const sided = Boolean(level && level.sided);
      const numbers = new Map(), index = new Int32Array(tail.length), kinds = [];
      tail.forEach((symbol, place) => {
        if (!numbers.has(symbol)) { numbers.set(symbol, numbers.size); kinds.push(symbol); }
        index[place] = numbers.get(symbol);
      });
      if (level && level.sub) {  // саб-детекторы: строки бит символов набранного
        const rows = new Int32Array(kinds.length * level.sub.rowSize);
        kinds.forEach((symbol, number) => rows.set(this.subRow(level, symbol), number * level.sub.rowSize));
        return {index, table: rows};
      }
      const filled = (bitsOf) => {
        const table = new Int32Array(kinds.length * this.depth);
        kinds.forEach((symbol, number) => table.set(bitsOf(symbol), number * this.depth));
        return table;
      };
      const table = filled((symbol) => this.bitsOf(symbol));
      if (!sided) return {index, table};
      return {index, table: {centre: table, left: filled((symbol) => this.sideBits(symbol, 'left')), right: filled((symbol) => this.sideBits(symbol, 'right'))}};
    }

    // Набранное, закодированное целиком для каждой фазы сетки (WholeTextCoder.placed): codes[phase][i] — биты кода
    // позиции i, лежи она на позиции книги с фазой phase; complete[i] — позиция полна (её окна не выходят за набранное).
    placedWhole(level, tail) {
      const count = tail.length, {period, left, right} = level.grid, {index, table} = this.typedText(tail, level);
      const codes = [];
      for (let phase = 0; phase < period; phase++) {
        const row = [];
        for (let place = 0; place < count; place++) {
          row.push(Int32Array.from(this.out.subarray(0, this.spanBits(level, index, count, table, place, phase))));
        }
        codes.push(row);
      }
      const complete = tail.map((_, place) => place >= left && place <= count - 1 - right);
      return {codes, complete};
    }

    // Код последней позиции строки symbols как отдельного текста (WholeTextCoder.last) — для сравнения двух текстов.
    lastWhole(level, symbols) {
      const count = symbols.length;
      if (!count) return [];
      const tail = symbols.slice(Math.max(0, count - 1 - level.grid.left)), {index, table} = this.typedText(tail, level);
      const ones = this.spanBits(level, index, tail.length, table, tail.length - 1, (count - 1) % level.grid.period);
      return Array.from(this.out.subarray(0, ones));
    }

    // Места книги, на которых кончается набранное tail (TextLevel.respond): набранное кодируется целиком и сверяется с
    // книгой каждой своей позицией — полная позиция косинусом (её код обязан совпасть с кодом места), неполная
    // вхождением; место получает среднее сходство всех позиций. Сначала курсор — вхождение кода последнего символа по
    // всем местам книги (индекс), затем всё набранное сверяется в местах, прошедших первый шаг. lambda — порог уровня.
    // Возвращает лучшее сходство, места не хуже порога и полосы band и их сходства.
    //
    // Узнанный отрезок (options.stretch; этап вывода, шаг 4). Место сверяется не всем набранным сразу, а самым длинным
    // отрезком от якоря, который память узнаёт: среднее сходство первых S позиций от якоря считается для каждого S, и
    // берётся наибольшее S, при котором лучшее место даёт не меньше options.known. Знакомый текст узнаётся целиком;
    // у текста, которого в книге нет, узнаётся его конец — столько, сколько книга знает (как самый длинный знакомый
    // хвост в таблице частот); у бессмыслицы — два-три символа. Длина узнанного отрезка — span в ответе.
    // forward — якорь не курсор, а первая позиция набранного, отрезок растёт вперёд (для достраивания начала).
    matchWhole(level, tail, lambda, forward = false) {
      const band = this.options.band, count = tail.length;
      const nothing = {best: 0, places: new Int32Array(0), weights: new Float64Array(0), span: 0, taken: 0};
      if (!count) return nothing;
      const period = level.grid.period, length = this.codeLength, book = level.book;
      const {codes, complete} = this.placedWhole(level, tail);
      const {postings, phaseOf, distinct, ones, positionCode} = level, codePlaces = level.places;
      const anchor = forward ? 0 : count - 1, step = forward ? 1 : -1;
      // Единиц в коде якоря при фазе кода (у окон по центру фаза одна).
      const single = phaseOf || level.tree ? -1 : codes[0][anchor].length;
      const ownOf = (code) => (single >= 0 ? single : codes[phaseOf[code]][anchor].length);
      // 1. Курсор: места, где код якоря входит в код места не хуже порога, — по адресам слов или по указателю.
      let ends, found;
      if (level.tree) {
        const picked = this.tree.ends(this, level, codes, tail, anchor, forward);
        if (picked.first < this.options.lambda) return nothing;
        ends = picked.ends; found = ends.length;
      } else {
        const shared = level.shared.fill(0);
        for (let phase = 0; phase < period; phase++) {
          const from = phase * length;
          for (const bit of codes[phase][anchor]) postings.add(from + bit, shared);
        }
        let first = 0;
        for (let code = 0; code < distinct; code++) {
          if (!shared[code]) continue;
          const value = shared[code] / ownOf(code);
          if (value > first) first = value;
        }
        if (first < this.options.lambda) return nothing;
        const floor = Math.max(this.options.lambda, first * band);
        found = 0;
        for (let code = 0; code < distinct; code++) {
          if (shared[code] && shared[code] / ownOf(code) >= floor) found += codePlaces.count(code);
        }
        ends = new Int32Array(found);
        found = 0;
        for (let code = 0; code < distinct; code++) {
          if (shared[code] && shared[code] / ownOf(code) >= floor) found = codePlaces.copy(code, ends, found);
        }
        ends.sort();
      }
      // 2. Всё набранное — в этих местах: позиция набранного за back символов до курсора лежит на месте книги за back
      // символов до конца.
      const budget = this.options.fitBudget;
      const taken = found * count <= budget ? count : Math.min(count, Math.max(2, Math.floor(budget / found)));
      const scores = new Float64Array(found), values = new Float64Array(taken), stamp = this.stamp;
      const known = new Map();  // код места → его биты
      const bitsOfCode = (code) => {
        let bits = known.get(code);
        if (bits === undefined) {
          bits = Int32Array.from(this.out.subarray(0, this.spanBits(level, this.index, this.size, book, codePlaces.first[code], phaseOf ? phaseOf[code] : 0)));
          known.set(code, bits);
        }
        return bits;
      };
      const stretch = this.options.stretch, size = this.size;
      // Узнанный отрезок: средние сходства первых S позиций от якоря у каждого места и лучшее из них для каждого S.
      const means = stretch ? new Float64Array(found * taken) : null, bestAt = stretch ? new Float64Array(taken) : null;
      let best = 0;
      for (let n = 0; n < found; n++) {
        let counted = 0, sum = 0;
        for (let back = 0; back < taken; back++) {
          const which = anchor + step * back, place = ends[n] + step * back;
          values[back] = 0;
          if (place < 0 || place >= size) {  // набранное не может выходить за края книги
            if (codes[0][which].length) counted++;
          } else {
            const mine = codes[place % period][which];
            if (mine.length) {
              counted++;
              // Код места: по указателю — по номеру кода (с запасом в known), без записей индекса — из книги.
              let theirs, theirOnes;
              if (level.tree) {
                theirOnes = this.spanBits(level, this.index, size, book, place, 0);
                theirs = this.out;
              } else {
                const code = positionCode[place];
                theirs = bitsOfCode(code); theirOnes = ones[code];
              }
              const marker = this.nextMark();
              for (let k = 0; k < theirOnes; k++) stamp[theirs[k]] = marker;
              let common = 0;
              for (let k = 0; k < mine.length; k++) if (stamp[mine[k]] === marker) common++;
              values[back] = complete[which] ? common / Math.sqrt(Math.max(mine.length * theirOnes, 1)) : common / Math.max(mine.length, 1);
            }
          }
          if (stretch) {
            sum += values[back];
            const mean = sum / Math.max(counted, 1);
            means[n * taken + back] = mean;
            if (mean > bestAt[back]) bestAt[back] = mean;
          }
        }
        if (!stretch) {
          scores[n] = pairwiseSum(values, 0, taken) / Math.max(counted, 1);
          if (scores[n] > best) best = scores[n];
        }
      }
      let span = taken;
      if (stretch) {
        const need = Math.max(lambda, this.options.known);
        span = 0;
        for (let back = taken - 1; back >= 0; back--) if (bestAt[back] >= need) { span = back + 1; break; }
        if (!span) return {best: bestAt[0], places: nothing.places, weights: nothing.weights, span: 0, taken};
        best = bestAt[span - 1];
        for (let n = 0; n < found; n++) scores[n] = means[n * taken + span - 1];
        if (this.options.blend > 0) {
          // Смешение (проба): голосуют все места, у которых узнан хоть какой-то отрезок от якоря; вес места — доля его
          // собственного узнанного отрезка от самого длинного в степени blend. Места с самым длинным отрезком решают,
          // но когда их одно-два, им помогают места с отрезком покороче (как смешение порядков в таблицах частот).
          const places = [], weights = [];
          for (let n = 0; n < found; n++) {
            let own = 0;
            for (let back = span - 1; back >= 0; back--) if (means[n * taken + back] >= need) { own = back + 1; break; }
            if (!own) continue;
            const weight = Math.pow(own / span, this.options.blend);
            if (weight >= 1e-4) { places.push(ends[n]); weights.push(weight); }
          }
          return {best, places: Int32Array.from(places), weights: Float64Array.from(weights), span, taken};
        }
      }
      if (best < lambda) return {best, places: nothing.places, weights: nothing.weights, span: 0, taken};
      const cut = Math.max(lambda, best * band), places = [], weights = [];
      for (let n = 0; n < found; n++) if (scores[n] >= cut) { places.push(ends[n]); weights.push(scores[n]); }
      return {best, places: Int32Array.from(places), weights: Float64Array.from(weights), span, taken};
    }

    // Отклик уровня на набранное: места, на которых оно кончается, — по последним символам (все fitSymbols либо отрезок
    // по масштабу уровня), продолжение — что стоит после этих мест; начало — что стояло перед набранным.
    seeWhole(level, symbols) {
      const lambda = level.lambda === undefined ? this.options.lambda : level.lambda;
      const span = this.stretch(level), tail = symbols.slice(-span);
      const found = this.matchWhole(level, tail, lambda);
      const answer = {width: level.width, best: found.best, activation: Math.min(1, Math.max(0, (found.best - lambda) / Math.max(1e-9, 1 - lambda))),
        full: false, voters: found.places.length, continuations: [], before: [], span: found.span, spanBefore: 0};
      if (this.options.stretch) {
        // Узнанный отрезок: продолжение — по местам, где кончается узнанный конец набранного. Начало достраивается вторым
        // проходом (beforeWhole), когда известно, узнал ли хоть один уровень всё набранное; places и weights — для него.
        if (found.places.length) {
          answer.continuations = this.branches(found.places, found.weights, level.reach, this.options.branches, this.options.floor);
          answer.fixAfter = this.recognised(found.places, found.weights, found.span, -1);
          answer.edgeAfter = this.bookWord(this.leading(found.places, found.weights, answer.continuations, 1), -1);
        }
        answer.places = found.places; answer.weights = found.weights;
        return answer;
      }
      if (!found.places.length) return answer;
      answer.continuations = this.branches(found.places, found.weights, level.reach, this.options.branches, this.options.floor);
      // Что стояло в книге перед набранным. Если уровень сверял всё набранное (или отрезок не задан), начало известно по
      // тем же местам; если только последний отрезок — места начала ищутся по первому отрезку набранного.
      let starts = Int32Array.from(found.places, (end) => end - (symbols.length - 1)), weights = found.weights;
      if (this.options.fitScale > 0 && tail.length < symbols.length) {
        const head = symbols.slice(0, span), front = this.matchWhole(level, head, lambda);
        starts = Int32Array.from(front.places, (end) => end - (head.length - 1));
        weights = front.weights;
      }
      if (starts.length) answer.before = this.branches(starts, weights, level.reach, this.options.branches, this.options.floor, -1);
      return answer;
    }

    // Начало набранного при правиле узнанного отрезка. Если уровень узнал всё набранное, оно стоит в книге целиком, и
    // начало известно по местам его конца. Иначе конец и начало набранного могут стоять в разных местах книги (или на
    // символ в стороне — пропуск, вставка): начало ищется своим отрезком от первой позиции набранного, вперёд от неё.
    // Решает каждый уровень сам: места узкого уровня, узнавшего только хвост, о начале ничего не говорят.
    beforeWhole(level, symbols, answer) {
      const lambda = level.lambda === undefined ? this.options.lambda : level.lambda;
      let starts = answer.places, weights = answer.weights;
      if (answer.span >= symbols.length && starts.length) {
        starts = Int32Array.from(starts, (end) => end - (symbols.length - 1));
        answer.spanBefore = answer.span;
      } else {
        const front = this.matchWhole(level, symbols.slice(0, this.stretch(level)), lambda, true);
        starts = front.places; weights = front.weights;
        answer.spanBefore = front.span;
      }
      delete answer.places; delete answer.weights;
      if (starts.length) {
        answer.before = this.branches(starts, weights, level.reach, this.options.branches, this.options.floor, -1);
        answer.fixBefore = this.recognised(starts, weights, answer.spanBefore, 1);
        answer.edgeBefore = this.bookWord(this.leading(starts, weights, answer.before, -1), 1);
      }
    }

    // Место, по которому показано продолжение: самое весомое из мест, где стоит первый символ первой ветви (direction
    // 1 — после места, −1 — перед ним); нет ветвей — самое весомое место. −1 — мест нет.
    leading(places, weights, branches, direction) {
      const symbol = branches.length ? this.alphabet.indexOf(branches[0].symbols[0]) : -1;
      let best = -1, value = -Infinity;
      for (let n = 0; n < places.length; n++) {
        const at = places[n] + direction;
        if (symbol >= 0 && !(at >= 0 && at < this.size && this.index[at] === symbol)) continue;
        if (weights[n] > value) { value = weights[n]; best = places[n]; }
      }
      return best;
    }

    // Слово книги у места (этап вывода: слово у края набранного, к которому пристраивается строка, показывается так,
    // как в книге). direction −1 — от начала слова до места включительно (последнее набранное слово), 1 — от места до
    // конца слова (первое набранное слово; его начало — в строке слева). Пробел на месте — пустое слово.
    bookWord(place, direction, limit = 48) {
      if (place < 0 || place >= this.size || this.blankSymbol[this.index[place]]) return [];
      let from = place, to = place;
      if (direction < 0) while (from > 0 && place - from < limit && !this.blankSymbol[this.index[from - 1]]) from--;
      else while (to + 1 < this.size && to - place < limit && !this.blankSymbol[this.index[to + 1]]) to++;
      return Array.from(this.index.subarray(from, to + 1), (number) => this.alphabet[number]);
    }

    // Как узнанный отрезок набранного стоит в книге (этап вывода; автор 2026-12-05: «там должно быть исправлено уже»):
    // места places с весами weights голосуют за символ каждой позиции отрезка — тем же голосованием, что продолжения.
    // direction = −1 — отрезок у курсора: место — позиция книги последнего набранного символа, отрезок идёт назад от
    // неё; 1 — отрезок у начала: место — позиция книги первого набранного символа. Возвращает символы книги по порядку
    // набранного: у курсора — для последних span позиций, у начала — для первых. Где набранное с книгой расходится
    // (опечатка), здесь стоит символ книги.
    recognised(places, weights, span, direction) {
      const index = this.index, size = this.size, letters = this.alphabet.length, tally = new Float64Array(letters), found = [];
      for (let step = 0; step < span; step++) {
        tally.fill(0);
        let any = false;
        for (let n = 0; n < places.length; n++) {
          const at = places[n] + direction * step;
          if (at >= 0 && at < size) { tally[index[at]] += weights[n]; any = true; }
        }
        if (!any) break;
        let best = 0;
        for (let s = 1; s < letters; s++) if (tally[s] > tally[best]) best = s;
        found.push(this.alphabet[best]);
      }
      return direction < 0 ? found.reverse() : found;
    }

    // Продолжения по голосам мест places с весами weights (ContinuationVotes.branches): по одному символу; дальше идут
    // только места, где победивший символ и стоял; сила — вес оставшихся мест к весу всех голосовавших.
    // direction = 1 — что стоит после мест (вперёд), −1 — что стоит перед ними (назад; автор 2026-12-05: достраивание в
    // обе стороны): символы продолжения идут от ближнего к месту к дальнему.
    branches(places, weights, reach, count, floor, direction = 1) {
      const total = pairwiseSum(weights);
      if (!(total > 0) || reach < 1 || count < 1) return [];
      const index = this.index, size = this.size, letters = this.alphabet.length;
      const inside = (place) => place >= 0 && place < size;
      const first = new Float64Array(letters);
      for (let n = 0; n < places.length; n++) if (inside(places[n] + direction)) first[index[places[n] + direction]] += weights[n];
      // Ветви — по первому символу, от сильной к слабой; при равном весе — символ с меньшим номером (частый).
      const ranked = Array.from(first.keys()).sort((a, b) => first[b] - first[a] || a - b).slice(0, count);
      const found = [];
      for (const symbol of ranked) {
        let strength = first[symbol] / total;
        if (strength < floor || first[symbol] <= 0) break;
        let kept = [], votes = [];
        for (let n = 0; n < places.length; n++) {
          if (inside(places[n] + direction) && index[places[n] + direction] === symbol) { kept.push(places[n]); votes.push(weights[n]); }
        }
        const symbols = [this.alphabet[symbol]], strengths = [strength];
        for (let step = 2; step <= reach; step++) {
          const tally = new Float64Array(letters);
          let ahead = false;
          for (let n = 0; n < kept.length; n++) {
            if (inside(kept[n] + direction * step)) { tally[index[kept[n] + direction * step]] += votes[n]; ahead = true; }
          }
          if (!ahead) break;
          let best = 0;
          for (let s = 1; s < letters; s++) if (tally[s] > tally[best]) best = s;
          strength = tally[best] / total;
          if (strength < floor || tally[best] <= 0) break;
          const nextKept = [], nextVotes = [];
          for (let n = 0; n < kept.length; n++) {
            if (inside(kept[n] + direction * step) && index[kept[n] + direction * step] === best) { nextKept.push(kept[n]); nextVotes.push(votes[n]); }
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
        const mine = level.whole ? this.lastWhole(level, one) : this.codeBits(level, one);
        const theirs = new Set(level.whole ? this.lastWhole(level, two) : this.codeBits(level, two));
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
        bytes: this.index.byteLength + this.table.byteLength + (this.tree ? this.tree.bytes : 0) + this.levels.reduce((sum, level) => sum + level.bytes, 0),
        book: this.index.byteLength,
        tree: this.tree ? {bytes: this.tree.bytes, words: this.tree.words, depth: this.tree.depth, seconds: this.seconds.tree} : null,
        levels: this.levels.map((level) => ({width: level.width, base: level.base, fields: level.fields, distinct: level.distinct,
          tree: Boolean(level.tree), radius: level.grid ? level.grid.left : level.width - 1,
          onesMean: level.onesMean, postings: level.postings ? level.postings.entries : null, bytes: level.bytes, seconds: level.seconds, reach: level.reach,
          lambda: level.lambda, background: level.backgroundValue})),
      };
    }
  }

  // Поток счёта страницы: память строится и отвечает здесь, страница не замирает. Сообщения: build {raw, widths,
  // windows, options} → progress {step} … built {summary}; see {text} → seen {sight}; compare {first, second} → compared
  // {levels}; options {options} → set {} — настройки ответа без перестройки памяти (правило молчания); ошибка — failed
  // {error}. Поле id возвращается как пришло.
  function serve(scope) {
    let memory = null;
    scope.onmessage = (event) => {
      const message = event.data;
      try {
        if (message.type === 'build') {
          const started = now();
          const options = message.widths && message.widths.length ? {widths: message.widths} : {};
          if (message.windows) options.windows = message.windows;
          Object.assign(options, message.options || {});
          memory = new Memory(options).build(message.raw, (step) => scope.postMessage({type: 'progress', id: message.id, step}));
          scope.postMessage({type: 'built', id: message.id, summary: memory.summary(), ms: now() - started});
        } else if (message.type === 'see') {
          scope.postMessage({type: 'seen', id: message.id, sight: memory ? memory.see(message.text) : null});
        } else if (message.type === 'options') {
          if (memory) Object.assign(memory.options, message.options || {});
          scope.postMessage({type: 'set', id: message.id});
        } else if (message.type === 'compare') {
          scope.postMessage({type: 'compared', id: message.id, levels: memory ? memory.closeness(message.first, message.second) : null});
        }
      } catch (error) {
        scope.postMessage({type: 'failed', id: message.id, error: String(error && error.message ? error.message : error)});
      }
    };
  }

  // Текст потока счёта: этот файл целиком и запуск serve — для new Worker(URL.createObjectURL(new Blob([...]))).
  const source = () => `(${dampTextEngine.toString()})(self);\nself.DampText.serve(self);\n`;

  const api = {DEFAULTS, clean, split, line, textHash, symbolBits, isBlank, widthsFor, baseOf, pairwiseSum, Memory, WordTree, serve, source};
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  root.DampText = api;
})(typeof self !== 'undefined' ? self : globalThis);
