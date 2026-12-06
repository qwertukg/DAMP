// Ядро графа откликов (client/browser-graph; автор 2026-12-06: «делай в браузере с графиками, сначала в копии» →
// «перенеси в ветку» → «делай всё, и на нескольких ядрах»). Одно на страницу (поток счёта) и на сборку вне браузера
// (tools/text/graph_build.js, несколько ядер): граф, собранный там, загружается сюда и доливается дальше. Замеры — README,
// блок «Граф откликов». Текст приходит кусками и доливается без пересчёта старого:
//   - символы — номера по мере появления (255 номеров, дальше — «прочее»): у старых узлов отпечатки не меняются;
//   - узел слоя = (узел поуже, отклик слоя) у того же конца окна; отпечаток — две 32-битные полосы, по цепочке;
//   - связь — следующий символ и счёт; таблицы фиксированного размера; заполнилась — редкое забывается;
//   - на стыке файлов и вокруг отложенного куска окна начинаются заново (ложных связей через стык нет);
//   - от каждого куска откладывается holdShare % в конце: оттуда проверочные запросы, в граф он не идёт;
//   - забывание: таблица слоя заполнилась — забывается самое редкое, ровно столько, чтобы освободить пятую часть
//     (порог — наименьший счёт, при котором оставшееся помещается; растёт только если иначе не помещается).
// Статистика после каждого куска: узлы и связи по слоям, новые за кусок, доля мест, попавших в уже известный узел
// (слияние), порог забывания, память, скорость, качество на отложенном.
function graphEngine() {
  'use strict';
  const OTHER = 255;
  const now = () => (typeof performance !== 'undefined' ? performance.now() : Date.now());

  function fmix(h) {
    h ^= h >>> 16; h = Math.imul(h, 0x85ebca6b); h ^= h >>> 13; h = Math.imul(h, 0xc2b2ae35); h ^= h >>> 16;
    return h >>> 0;
  }
  function seeded(seed) {
    let value = seed >>> 0;
    return () => { value = (Math.imul(value, 1664525) + 1013904223) >>> 0; return value; };
  }

  // Таблица «отпечаток → счёт» с открытой адресацией; при заполнении забывает редкое (порог растёт). Место записи — по
  // первой полосе отпечатка (верхние 32 бита ключа).
  // fill — доля мест, при которой таблица полна и включается забывание (options.fill, по умолчанию 0.6; опыт 2026-12-06,
  // автор: «больше связей уместить» — плотнее заполнять: больше связей в той же памяти, поиск дольше)
  class CountTable {
    constructor(bits, fill = 0.6) {
      this.bits = bits;
      this.capacity = 1 << bits;
      this.mask = this.capacity - 1;
      this.keys = new Float64Array(this.capacity);
      this.counts = new Uint32Array(this.capacity);
      this.used = 0;
      this.limit = Math.floor(this.capacity * fill);
      this.threshold = 1;
      this.prunes = 0;
      this.forgotten = 0;
    }
    add(key, hash) {  // 1 — запись новая
      const keys = this.keys, mask = this.mask;
      let i = hash & mask;
      while (keys[i] !== 0 && keys[i] !== key) i = (i + 1) & mask;
      let fresh = 0;
      if (keys[i] === 0) { keys[i] = key; this.used++; fresh = 1; }
      this.counts[i]++;
      if (this.used > this.limit) this.prune();
      return fresh;
    }
    bump(key, hash) {  // сито: запись есть — счёт +1 (1); нет — 0, таблица не меняется
      const keys = this.keys, mask = this.mask;
      let i = hash & mask;
      while (keys[i] !== 0 && keys[i] !== key) i = (i + 1) & mask;
      if (keys[i] !== key) return 0;
      this.counts[i]++;
      return 1;
    }
    insert(key, hash, count) {  // сито: новая запись сразу со счётом count
      const keys = this.keys, mask = this.mask;
      let i = hash & mask;
      while (keys[i] !== 0 && keys[i] !== key) i = (i + 1) & mask;
      if (keys[i] === 0) { keys[i] = key; this.used++; }
      this.counts[i] += count;
      if (this.used > this.limit) this.prune();
    }
    get(key, hash) {
      const keys = this.keys, mask = this.mask;
      let i = hash & mask;
      while (keys[i] !== 0 && keys[i] !== key) i = (i + 1) & mask;
      return keys[i] === key ? this.counts[i] : 0;
    }
    put(key, count) {  // запись при загрузке и после забывания
      let i = Math.floor(key / 2097152) & this.mask;
      while (this.keys[i] !== 0) i = (i + 1) & this.mask;
      this.keys[i] = key; this.counts[i] = count; this.used++;
    }
    prune() {
      this.prunes++;
      // Порог: наименьший счёт t, при котором записей со счётом не ниже t — не больше 0.8 предела.
      const CAP = 4096, histogram = new Float64Array(CAP + 1), target = this.limit * 0.8;
      for (let i = 0; i < this.capacity; i++) if (this.keys[i] !== 0) histogram[Math.min(CAP, this.counts[i])]++;
      let above = 0, threshold = CAP + 1;
      for (let t = CAP; t >= 2; t--) { if (above + histogram[t] > target) break; above += histogram[t]; threshold = t; }
      this.threshold = Math.max(2, threshold);
      const {keys, counts} = this.dump(this.threshold);
      this.forgotten += this.used - keys.length;
      this.keys.fill(0); this.counts.fill(0); this.used = 0;
      for (let n = 0; n < keys.length; n++) this.put(keys[n], counts[n]);
    }
    kept(minCount) {
      let n = 0;
      const counts = this.counts;
      for (let i = 0; i < this.capacity; i++) if (counts[i] >= minCount) n++;
      return n;
    }
    // Записи со счётом не ниже minCount — для сохранения графа и для забывания.
    dump(minCount = 1) {
      const keys = new Float64Array(this.kept(minCount)), counts = new Uint32Array(keys.length);
      let n = 0;
      for (let i = 0; i < this.capacity; i++) if (this.counts[i] >= minCount && this.keys[i] !== 0) { keys[n] = this.keys[i]; counts[n] = this.counts[i]; n++; }
      return {keys, counts};
    }
    static restore(info, keys, counts, fill) {
      const table = new CountTable(info.bits, fill);
      for (let n = 0; n < keys.length; n++) table.put(keys[n], counts[n]);
      Object.assign(table, {threshold: info.threshold, prunes: info.prunes, forgotten: info.forgotten});
      return table;
    }
    get bytes() { return this.keys.byteLength + this.counts.byteLength; }
  }

  // Упакованная таблица связей (автор 2026-12-06: «делай оба» — без таблиц узлов и с плотной записью): у слоёв шире 3
  // запись — 8 байт вместо 12: первая полоса отпечатка (32 бита, она же место в таблице), младшие 16 бит второй полосы и
  // счёт до 65 535 (дальше не растёт). Тождество — 48 бит. Первая версия брала 8 бит (7 байт, тождество 40 бит), и этого
  // не хватило: ответ проверяет у узла все 256 следующих символов на каждом слое (~2300 проверок на запрос), и ~1 %
  // запросов находил чужую связь у незнакомого узла широкого слоя — отвечал редким символом; постоянный набор на 550 млн
  // символов — 61.1 % против 61.6 % без упаковки. С 16 битами ложных находок в ~250 раз меньше. Пустое место — счёт 0. Тот
  // же порядок работы, что у CountTable; в файле ключ — как у CountTable, но без бит 16–20 второй полосы: граф с
  // options.packed читается только так же упакованным (настройка — в заголовке файла).
  class PackedTable {
    constructor(bits, fill = 0.6) {
      this.bits = bits;
      this.capacity = 1 << bits;
      this.mask = this.capacity - 1;
      this.hi = new Uint32Array(this.capacity);
      this.lo = new Uint16Array(this.capacity);
      this.counts = new Uint16Array(this.capacity);
      this.used = 0;
      this.limit = Math.floor(this.capacity * fill);
      this.threshold = 1;
      this.prunes = 0;
      this.forgotten = 0;
    }
    find(hash, lo) {  // место записи (hash, lo) или пустое место, где ей быть
      const hi = this.hi, low = this.lo, counts = this.counts, mask = this.mask, h = hash >>> 0;
      let i = h & mask;
      while (counts[i] !== 0 && (hi[i] !== h || low[i] !== lo)) i = (i + 1) & mask;
      return i;
    }
    add(key, hash) {
      const lo = key % 65536, i = this.find(hash, lo);
      let fresh = 0;
      if (this.counts[i] === 0) { this.hi[i] = hash >>> 0; this.lo[i] = lo; this.used++; fresh = 1; }
      if (this.counts[i] < 65535) this.counts[i]++;
      if (this.used > this.limit) this.prune();
      return fresh;
    }
    bump(key, hash) {
      const i = this.find(hash, key % 65536);
      if (this.counts[i] === 0) return 0;
      if (this.counts[i] < 65535) this.counts[i]++;
      return 1;
    }
    insert(key, hash, count) {
      const lo = key % 65536, i = this.find(hash, lo);
      if (this.counts[i] === 0) { this.hi[i] = hash >>> 0; this.lo[i] = lo; this.used++; }
      this.counts[i] = Math.min(65535, this.counts[i] + count);
      if (this.used > this.limit) this.prune();
    }
    get(key, hash) { return this.counts[this.find(hash, key % 65536)]; }
    put(key, count) {
      const hash = Math.floor(key / 2097152) >>> 0, lo = key % 65536, i = this.find(hash, lo);
      this.hi[i] = hash; this.lo[i] = lo; this.counts[i] = Math.min(65535, count); this.used++;
    }
    prune() {
      this.prunes++;
      const CAP = 4096, histogram = new Float64Array(CAP + 1), target = this.limit * 0.8, counts = this.counts;
      for (let i = 0; i < this.capacity; i++) if (counts[i] !== 0) histogram[Math.min(CAP, counts[i])]++;
      let above = 0, threshold = CAP + 1;
      for (let t = CAP; t >= 2; t--) { if (above + histogram[t] > target) break; above += histogram[t]; threshold = t; }
      this.threshold = Math.max(2, threshold);
      const {keys, counts: kept} = this.dump(this.threshold);
      this.forgotten += this.used - keys.length;
      this.hi.fill(0); this.lo.fill(0); this.counts.fill(0); this.used = 0;
      for (let n = 0; n < keys.length; n++) this.put(keys[n], kept[n]);
    }
    kept(minCount) {
      let n = 0;
      const counts = this.counts;
      for (let i = 0; i < this.capacity; i++) if (counts[i] >= minCount && counts[i] !== 0) n++;
      return n;
    }
    dump(minCount = 1) {
      const keys = new Float64Array(this.kept(minCount)), counts = new Uint32Array(keys.length);
      let n = 0;
      for (let i = 0; i < this.capacity; i++) if (this.counts[i] >= minCount && this.counts[i] !== 0) { keys[n] = this.hi[i] * 2097152 + this.lo[i]; counts[n] = this.counts[i]; n++; }
      return {keys, counts};
    }
    static restore(info, keys, counts, fill) {
      const table = new PackedTable(info.bits, fill);
      for (let n = 0; n < keys.length; n++) table.put(keys[n], counts[n]);
      Object.assign(table, {threshold: info.threshold, prunes: info.prunes, forgotten: info.forgotten});
      return table;
    }
    get bytes() { return this.hi.byteLength + this.lo.byteLength + this.counts.byteLength; }
  }
  // Какая таблица у слоя: связи слоёв шире 3 — упакованные, если options.packed; узлов нет, если options.nodeTables
  // === false (они нужны только графику «Слияние»: ответ строится по связям, а узлы занимали ~треть памяти).
  const packedEdges = (options, r) => Boolean(options.packed) && r >= 2;
  const hasNodes = (options) => options.nodeTables !== false;
  const edgeTable = (options, r, bits) => (packedEdges(options, r) ? new PackedTable(bits, options.fill) : new CountTable(bits, options.fill));
  function restoreTable(options, r, kind, info, keys, counts) {
    if (kind === 'nodes' && !hasNodes(options)) return null;
    return (kind === 'edges' && packedEdges(options, r) ? PackedTable : CountTable).restore(info, keys, counts, options.fill);
  }
  // Пустая часть файла — у таблиц, которых нет (узлы при nodeTables: false).
  const emptyPart = () => ({info: {bits: 0, threshold: 1, prunes: 0, forgotten: 0}, keys: new Float64Array(0), counts: new Uint32Array(0)});

  // Размер таблиц: scale 0 — малые, 1 — средние, 2 — большие, 3 — очень большие, 4 — огромные.
  const edgeBits = (r, scale) => (r === 0 ? 16 : r === 1 ? 20 + scale : 22 + scale);
  const nodeBits = (r, scale) => (r === 0 ? 12 : r === 1 ? 19 + scale : 21 + scale);

  // Сито (опыт 2026-12-06, автор: «перенести сито в ветку»; настройка options.sieve — бит, 0 — нет): у слоёв шире 3 связь,
  // встреченная впервые, в таблицу не пишется — только 16-битный отпечаток в массиве 2^sieve мест; при второй встрече
  // (тот же отпечаток на месте) — запись сразу со счётом 2. Одиночек в широких слоях большинство: без сита они за 10–15
  // млн символов забивают таблицу, и забывание каждые ~2 млн символов выбрасывает и их, и связи, которым не хватило
  // повтора; с ситом повтор узнаётся, пока отпечаток не затёрт (~2^sieve новых связей). Замер на 550 млн символов прогона
  // автора (сито 2^25, +448 МБ к 2.0 ГБ при 9 слоях): постоянный набор 60.6 → 61.6 % — как без сита на вдвое большем
  // тексте; сборка не медленнее. В файл графа сито не пишется: после загрузки оно пустое.
  const sieveFor = (options, r) => (options.sieve > 0 && r >= 2 ? new Uint16Array(1 << options.sieve) : null);
  const sieveBytes = (g) => (g.sieve || []).reduce((sum, sieve) => sum + (sieve ? sieve.byteLength : 0), 0);

  // owned — какие таблицы ведёт этот поток (сборка на нескольких ядрах): номера 2j (связи слоя j) и 2j + 1 (узлы слоя
  // j); null — все.
  function create(options, owned = null) {
    const radii = [...new Set(options.widths.map((w) => Math.floor(w / 2)))].sort((a, b) => a - b);
    const scale = options.tables;
    const random = seeded(20261206), table = () => Uint32Array.from({length: 256}, () => random());
    const mine = (id) => !owned || owned.includes(id);
    return {
      options, radii, rmax: radii[radii.length - 1], owned,
      edges: radii.map((r, j) => (mine(2 * j) ? edgeTable(options, r, edgeBits(r, scale)) : null)),
      sieve: radii.map((r, j) => (mine(2 * j) ? sieveFor(options, r) : null)),
      nodes: radii.map((r, j) => (mine(2 * j + 1) && hasNodes(options) ? new CountTable(nodeBits(r, scale)) : null)),
      leftA: table(), leftB: table(), rightA: table(), rightB: table(), selfA: table(), selfB: table(),
      number: new Map(), alphabet: [], other: 0,
      symbols: 0, trained: 0, held: 0, chunks: 0, busy: 0,
      tail: new Uint8Array(0), source: null, decoder: null,
      probes: [], probeRandom: seeded(777), quality: null, sinceQuality: 0,
    };
  }

  // Символы (уже нормализованные, по одному) → номера; новые символы получают номера, пока их меньше 255.
  function encode(g, symbols, grow) {
    const out = new Uint8Array(symbols.length);
    for (let k = 0; k < symbols.length; k++) {
      let n = g.number.get(symbols[k]);
      if (n === undefined) {
        if (grow && g.alphabet.length < OTHER) { n = g.alphabet.length; g.alphabet.push(symbols[k]); g.number.set(symbols[k], n); } else { n = OTHER; if (grow) g.other++; }
      }
      out[k] = n;
    }
    return out;
  }

  // Узлы и связи слоёв у каждого конца окна p куска (с хвостом прошлого куска того же файла). Слои, которых этот поток
  // не ведёт (g.owned), только считаются по цепочке — их таблиц здесь нет.
  function train(g, symbols) {
    const text = new Uint8Array(g.tail.length + symbols.length);
    text.set(g.tail); text.set(symbols, g.tail.length);
    const {leftA, leftB, rightA, rightB, selfA, selfB, edges, nodes, radii} = g;
    const L = g.owned ? (g.owned.length ? Math.floor(Math.max(...g.owned) / 2) + 1 : 0) : radii.length, A = 256, from = Math.max(0, g.tail.length - 1);
    const left = radii.map(() => new Int32Array(A)), right = radii.map(() => new Int32Array(A));
    const la = new Uint32Array(L), lb = new Uint32Array(L), ra = new Uint32Array(L), rb = new Uint32Array(L), ready = new Uint8Array(L);
    const hits = new Float64Array(radii.length), places = new Float64Array(radii.length), newEdges = new Float64Array(radii.length), newNodes = new Float64Array(radii.length);
    for (let p = from; p + 1 < text.length; p++) {
      let a = 0x9e3779b9, b = 0x85ebca6b;
      const next = text[p + 1];
      for (let j = 0; j < L; j++) {
        const r = radii[j];
        if (p < 2 * r) break;
        if (r > 0) {
          const lc = left[j], rc = right[j];
          if (!ready[j]) {
            ready[j] = 1;
            for (let k = p - 2 * r; k < p - r; k++) { const x = text[k]; if (lc[x]++ === 0) { la[j] ^= leftA[x]; lb[j] ^= leftB[x]; } }
            for (let k = p - r + 1; k <= p; k++) { const x = text[k]; if (rc[x]++ === 0) { ra[j] ^= rightA[x]; rb[j] ^= rightB[x]; } }
          } else {
            let x = text[p]; if (rc[x]++ === 0) { ra[j] ^= rightA[x]; rb[j] ^= rightB[x]; }
            x = text[p - r]; if (--rc[x] === 0) { ra[j] ^= rightA[x]; rb[j] ^= rightB[x]; }
            x = text[p - r - 1]; if (lc[x]++ === 0) { la[j] ^= leftA[x]; lb[j] ^= leftB[x]; }
            x = text[p - 2 * r - 1]; if (--lc[x] === 0) { la[j] ^= leftA[x]; lb[j] ^= leftB[x]; }
          }
        }
        const centre = text[p - r];
        a = fmix(a ^ fmix(((selfA[centre] ^ la[j] ^ ra[j]) + Math.imul(j + 1, 0x27d4eb2d)) >>> 0));
        b = fmix((b + fmix((selfB[centre] ^ lb[j] ^ rb[j]) ^ Math.imul(j, 0x165667b1))) >>> 0);
        if (nodes[j]) {
          let nodeKey = a * 2097152 + (b & 0x1fffff);
          if (nodeKey === 0) nodeKey = 1;
          const freshNode = nodes[j].add(nodeKey, a);
          newNodes[j] += freshNode; hits[j] += 1 - freshNode; places[j]++;
        }
        if (edges[j]) {
          const ea = fmix(a ^ fmix(next + 4096 + (j << 9))), eb = fmix((b + Math.imul(next + 1, 0x9e3779b1)) >>> 0);
          let key = ea * 2097152 + (eb & 0x1fffff);
          if (key === 0) key = 1;
          const sieve = g.sieve[j];
          if (sieve) {
            // Сито: запись есть — счёт +1; нет — первая встреча только отмечается отпечатком, вторая — запись со счётом 2.
            if (!edges[j].bump(key, ea)) {
              const slot = (ea ^ Math.imul(eb, 0x9e3779b1)) & (sieve.length - 1), mark = (eb >>> 16) | 1;
              if (sieve[slot] === mark) { edges[j].insert(key, ea, 2); sieve[slot] = 0; newEdges[j]++; } else sieve[slot] = mark;
            }
          } else newEdges[j] += edges[j].add(key, ea);
        }
      }
    }
    g.tail = text.slice(Math.max(0, text.length - 2 * g.rmax - 1));  // последний символ ещё без связи — она в следующем куске
    g.trained += symbols.length;
    return {hits, places, newEdges, newNodes};
  }

  function sample(g, symbols) {
    const perChunk = 10, max = 400;
    for (let k = 0; k < perChunk && symbols.length > 40; k++) {
      const at = 24 + (g.probeRandom() % (symbols.length - 28));
      const probe = {typed: Array.from(symbols.subarray(at - 24, at)), next: Array.from(symbols.subarray(at, at + 4))};
      if (g.probes.length < max) g.probes.push(probe); else g.probes[g.probeRandom() % max] = probe;
    }
  }

  // Постоянный проверочный набор (автор 2026-12-06, «делай всё, что точно»: проверочные из отложенного менялись вместе с
  // последним датасетом, и график качества прыгал 57–65 % не из-за графа): тексты {имя: текст} — куски датасетов, которых
  // граф не читал (tools/text/graph_testset.py); из каждого per запросов — 24 набранных символа и 4 следующих — в местах
  // от генератора с постоянным зерном. Символы — строками: номера берутся по алфавиту графа в момент проверки. Одна
  // функция для страницы и для tools/text/graph_eval.js — цифры совпадают.
  // Набрано — до typedLength символов перед местом (автор 2026-12-06: «удлини запросы»): ответ графа зависит только от
  // последних 17, поэтому цифры те же, что при 24; длинный набранный текст нужен дальним связям — «память документа»
  // (documentMatch) меряется на нём. Места те же, что были при 24 набранных. 1000 — замер на графе автора: правило
  // «повтор от 8 символов» даёт 61.5 → 61.9 % при 200 набранных, 62.3 % при 1000, 62.2 % при 3000.
  function fixedProbes(texts, clean, split, per = 300, typedLength = 3000) {
    return Object.entries(texts).map(([name, raw]) => {
      const symbols = split(clean(raw)), random = seeded(20261206 + name.length), probes = [];
      for (let k = 0; k < per && symbols.length > 40; k++) {
        const at = 24 + (random() % (symbols.length - 28));
        probes.push({typed: symbols.slice(Math.max(0, at - typedLength), at), next: symbols.slice(at, at + 4)});
      }
      return {name, probes};
    });
  }
  // «Память документа» (дальняя связь внутри набранного; так устроены механизмы копирования в нейросетях и модель
  // совпадений в сжатии, в мозге — кратковременная память): самый длинный повтор конца набранного раньше в нём же и
  // символ, который шёл за повтором. Из равных — самый поздний. {length, next} или null (повтор короче minLength).
  function documentMatch(t, minLength = 4, maxLength = 64) {
    const n = t.length;
    let best = 0, next = -1;
    for (let e = n - 2; e >= 0; e--) {
      let length = 0;
      while (length < maxLength && e - length >= 0 && t[e - length] === t[n - 1 - length]) length++;
      if (length > best) { best = length; next = t[e + 1]; }
    }
    return best >= minLength ? {length: best, next} : null;
  }
  // Сводка «памяти документа» по запросам: как часто повтор есть (по длине), прав ли он, где он прав, а граф — нет
  // (спасение), и наоборот (вред); правило «повтор не короче L — отвечает он, иначе граф» — верный первый символ.
  const MATCH_BUCKETS = [4, 8, 16, 32], MATCH_RULES = [8, 12, 16, 24, 32];
  function matchStats(probes, answers) {
    const buckets = MATCH_BUCKETS.map((from, k) => ({from, to: MATCH_BUCKETS[k + 1] || Infinity, n: 0, right: 0, rescue: 0, harm: 0}));
    const rules = MATCH_RULES.map((length) => ({length, right: 0}));
    let graphRight = 0, longerRight = 0;  // «длиннее слоя»: повтор отвечает, если он длиннее контекста ответившего слоя
    probes.forEach((probe, k) => {
      const want = probe.next[0], answer = answers[k], graph = answer.line.length > 0 && answer.line[0] === want, match = documentMatch(Array.from(probe.typed));
      if (graph) graphRight++;
      if (match) {
        const bucket = buckets.find((b) => match.length >= b.from && match.length < b.to), right = match.next === want;
        bucket.n++; if (right) bucket.right++; if (right && !graph) bucket.rescue++; if (!right && graph) bucket.harm++;
      }
      for (const rule of rules) if (match && match.length >= rule.length ? match.next === want : graph) rule.right++;
      if (match && match.length >= 6 && match.length > (answer.line.length ? answer.known : 0) ? match.next === want : graph) longerRight++;
    });
    return {n: probes.length, typed: probes.length ? Math.round(probes.reduce((sum, probe) => sum + probe.typed.length, 0) / probes.length) : 0,
      graph: 100 * graphRight / (probes.length || 1), buckets, rules: rules.map((rule) => ({length: rule.length, right: 100 * rule.right / (probes.length || 1)})),
      longer: 100 * longerRight / (probes.length || 1)};
  }

  // Память текста (автор 2026-12-06: «смотри, как создавать связи на длинных дистанциях… предложи только рабочие
  // варианты» → «делай»): дальняя связь внутрь своего же текста, без таблиц и без переобучения — поверх выбора графа:
  //   повтор: самый длинный повтор конца набранного (documentMatch, от 6 символов) длиннее контекста ответившего слоя —
  //     символ, шедший за повтором;
  //   кэш слов: граф ответил слоем не шире 7 (или молчит), а начало текущего слова (от 1 буквы) встречалось в набранном
  //     как начало слова, и в ≥ 70 % случаев за ним шла одна и та же буква, — она.
  // Набранное — последние RECALL_BACK символов. Замер (правило подобрано на половине постоянного набора, проверено на
  // другой): граф 110 млн 60.7 → 63.0 %, 550 млн с ситом 62.0 → 64.1 %; растёт с длиной набранного: 300 символов +0.9,
  // 1000 — +1.75, 3000 — +2.1. Длинные слои 25/33/49 по корпусу — 0 изменённых ответов, пара слов — 0.
  const RECALL_BACK = 3000;
  function lettersOf(g) {
    const under = Boolean(g.options && g.options.recallUnderscore);  // опыт: «_» — часть имени (код)
    if (!g.letterMask || g.letterMask.size !== g.alphabet.length || g.letterMask.under !== under) {
      const mask = new Uint8Array(256), letter = under ? /[\p{L}\p{N}_]/u : /[\p{L}\p{N}]/u;
      g.alphabet.forEach((symbol, n) => { mask[n] = letter.test(symbol) ? 1 : 0; });
      g.letterMask = {size: g.alphabet.length, under, mask};
    }
    return g.letterMask.mask;
  }
  // t — набранное (номера), chosen — выбор графа (−1 — нет), width — ширина ответившего слоя (0 — молчит). Возвращает
  // символ ответа (тот же chosen, если память текста не вмешалась).
  function recall(g, t, chosen, width) {
    const view = t.length > RECALL_BACK ? t.slice(t.length - RECALL_BACK) : t, n = view.length;
    // recallAlways: повтор набранного не короче стольких символов главнее графа, какой бы слой ни ответил. У кода по
    // умолчанию 4 (замер 2026-12-06 на постоянном наборе Kotlin, попарно: граф 0.56 млрд 78.8 → 81.8 %, +86 / −33,
    // z 4.9; граф 67 млн 74.7 → 78.1 %); у текста — нет (русский: 4 — −4 пункта, 8 — без разницы).
    const always = g.options ? (g.options.recallAlways !== undefined ? g.options.recallAlways : (g.options.text === 'code' ? 4 : 0)) : 0;
    const match = documentMatch(view, always ? Math.min(6, always) : 6);
    if (match && always && match.length >= always) return match.next;
    if (match && match.length >= 6 && match.length > width) return match.next;
    // Кэш слов набранного — настройки опыта (по умолчанию как было): слой не шире recallWordWidth (7), начало слова не
    // короче recallWordMin (1), продолжение — у доли не меньше recallWordShare (0.7) таких слов.
    const options = g.options || {}, wordWidth = options.recallWordWidth ?? 7, wordMin = options.recallWordMin ?? 1, wordShare = options.recallWordShare ?? 0.7;
    if (width > wordWidth) return chosen;
    const letters = lettersOf(g);
    let k = n - 1;
    while (k >= 0 && letters[view[k]]) k--;
    const p = n - 1 - k;  // длина начала текущего слова
    if (p < wordMin) return chosen;
    const counts = new Map();
    let total = 0;
    for (let i = 0; i <= k;) {
      if (!letters[view[i]]) { i++; continue; }
      let j = i;
      while (j <= k && letters[view[j]]) j++;
      if (j - i > p) {
        let same = true;
        for (let q = 0; q < p; q++) if (view[i + q] !== view[k + 1 + q]) { same = false; break; }
        if (same) { const s = view[i + p]; counts.set(s, (counts.get(s) || 0) + 1); total++; }
      }
      i = j;
    }
    let best = -1, top = 0;
    for (const [s, c] of counts) if (c > top) { top = c; best = s; }
    return best >= 0 && top >= wordShare * total ? best : chosen;
  }

  // Кусок номеров символов: конец (holdShare %) откладывается для проверки, остальное — в граф; за отложенным окна
  // начинаются заново. last — кусок последний в файле (следующий файл начнётся с новых окон).
  function feed(g, symbols, last) {
    g.symbols += symbols.length;
    g.chunks++;
    const hold = Math.floor(symbols.length * (g.options.holdShare || 0) / 100);
    let result;
    if (hold >= 200) {
      result = train(g, symbols.subarray(0, symbols.length - hold));
      sample(g, symbols.subarray(symbols.length - hold));
      g.held += hold;
      g.tail = new Uint8Array(0);
    } else {
      result = train(g, symbols);
    }
    if (last) g.tail = new Uint8Array(0);
    return result;
  }

  // Узлы слоёв для окон, кончающихся у последнего символа t.
  function nodesAt(g, t) {
    const c = t.length - 1, out = [];
    let a = 0x9e3779b9, b = 0x85ebca6b;
    for (let j = 0; j < g.radii.length; j++) {
      const r = g.radii[j];
      if (c - 2 * r < 0) break;
      let la = 0, lb = 0, ra = 0, rb = 0;
      const left = new Set(), right = new Set();
      for (let k = c - 2 * r; k < c - r; k++) if (!left.has(t[k])) { left.add(t[k]); la ^= g.leftA[t[k]]; lb ^= g.leftB[t[k]]; }
      for (let k = c - r + 1; k <= c; k++) if (!right.has(t[k])) { right.add(t[k]); ra ^= g.rightA[t[k]]; rb ^= g.rightB[t[k]]; }
      const centre = t[c - r];
      a = fmix(a ^ fmix(((g.selfA[centre] ^ la ^ ra) + Math.imul(j + 1, 0x27d4eb2d)) >>> 0));
      b = fmix((b + fmix((g.selfB[centre] ^ lb ^ rb) ^ Math.imul(j, 0x165667b1))) >>> 0);
      out.push([a, b]);
    }
    return out;
  }

  // Ответ: самый широкий слой, у узла которого есть связи не реже minCount, даёт следующий символ.
  // useRecall — с памятью текста (recall): её ответ не глушится правилом молчания, слой ответа — −2.
  function see(g, typed, minCount, length, useRecall = false) {
    const t = Array.from(typed), line = [];
    let known = 0, layer = -1, recalled = false;
    for (let step = 0; step < length; step++) {
      const nodes = nodesAt(g, t);
      let chosen = -1, depth = -1;
      for (let j = nodes.length - 1; j >= 0 && chosen < 0; j--) {
        let best = 0;
        for (let s = 0; s < 256; s++) {
          const ea = fmix(nodes[j][0] ^ fmix(s + 4096 + (j << 9))), eb = fmix((nodes[j][1] + Math.imul(s + 1, 0x9e3779b1)) >>> 0);
          let key = ea * 2097152 + (eb & 0x1fffff);
          if (key === 0) key = 1;
          const count = g.edges[j].get(key, ea);
          if (count >= minCount && count > best) { best = count; chosen = s; }
        }
        if (chosen >= 0) depth = j;
      }
      if (useRecall) {
        // ширина ответившего слоя; на первом шаге ответ, который заглушило бы правило молчания, — как молчание
        let width = chosen >= 0 ? 2 * g.radii[depth] + 1 : 0;
        if (step === 0 && width < needKnown(g, typed.length)) width = 0;
        const own = recall(g, t, width ? chosen : -1, width);
        if (own >= 0 && own !== (width ? chosen : -1)) {
          if (step === 0) { known = Infinity; layer = -2; recalled = true; }
          line.push(own); t.push(own);
          continue;
        }
        if (step === 0 && !width) break;
      }
      if (chosen < 0 || (step > 0 && g.radii[depth] < 1)) break;
      if (step === 0) { known = 2 * g.radii[depth] + 1; layer = depth; }
      line.push(chosen); t.push(chosen);
    }
    const silent = !line.length || known < needKnown(g, typed.length);
    return {line: silent ? [] : line, known, layer: silent ? -1 : layer, recalled: !silent && recalled};
  }
  // Молчит, если ответивший слой уже gate (5) или уже самого широкого слоя, который помещается в набранное. Раньше —
  // уже min(gate, длина набранного): при нечётных ширинах 2 или 4 набранных символа не мог «узнать» ни один слой, и граф
  // молчал всегда («каши», «стат», «ма» — найдено автором 2026-12-06).
  function needKnown(g, typed) {
    let fits = 1;
    for (const r of g.radii) if (2 * r + 1 <= typed) fits = Math.max(fits, 2 * r + 1);
    return Math.min(g.options.gate, fits);
  }

  function measure(g) {
    let right = 0, four = 0, silent = 0;
    for (const probe of g.probes) {
      const answer = see(g, probe.typed, 2, 4);
      if (!answer.line.length) { silent++; continue; }
      if (answer.line[0] === probe.next[0]) right++;
      if (answer.line.length === 4 && answer.line.every((s, k) => s === probe.next[k])) four++;
    }
    const n = g.probes.length;
    g.quality = {at: g.symbols, n, right: 100 * right / n, four: 100 * four / n, silent: 100 * silent / n};
  }

  function stats(g, last) {
    const layers = g.radii.map((r, j) => ({
      width: 2 * r + 1, nodes: g.nodes[j] ? g.nodes[j].used : 0, edges: g.edges[j].kept(2), table: g.edges[j].used, threshold: g.edges[j].threshold,
      prunes: g.edges[j].prunes, forgotten: g.edges[j].forgotten,
      newEdges: last ? last.newEdges[j] : 0, newNodes: last ? last.newNodes[j] : 0,
      hit: last && last.places[j] ? 100 * last.hits[j] / last.places[j] : null,
    }));
    const edges = layers.reduce((sum, layer) => sum + layer.edges, 0);
    return {
      symbols: g.symbols, trained: g.trained, held: g.held, chunks: g.chunks, alphabet: g.alphabet.length, other: g.other,
      busy: g.busy, speed: g.busy ? g.trained / (g.busy / 1000) : 0, bytes: edges * 10,
      tableBytes: g.edges.concat(g.nodes).reduce((sum, t) => sum + (t ? t.bytes : 0), 0) + sieveBytes(g), probes: g.probes.length, quality: g.quality, layers,
    };
  }

  // Счёты всех 256 возможных следующих символов у узла (a, b) слоя j — по таблице связей этого слоя (её держит один
  // поток; страница с несколькими потоками спрашивает его).
  function edgeCounts(table, j, a, b, out = new Uint32Array(256)) {
    for (let s = 0; s < 256; s++) {
      const ea = fmix(a ^ fmix(s + 4096 + (j << 9))), eb = fmix((b + Math.imul(s + 1, 0x9e3779b1)) >>> 0);
      let key = ea * 2097152 + (eb & 0x1fffff);
      if (key === 0) key = 1;
      out[s] = table.get(key, ea);
    }
    return out;
  }

  // Состояние таблицы для статистики страницы.
  const tableStats = (table, kind) => ({used: table.used, kept: kind === 'edges' ? table.kept(2) : table.used, threshold: table.threshold,
    prunes: table.prunes, forgotten: table.forgotten, bytes: table.bytes});

  // Файл графа (.dgraph): «DGRAPH1\n», длина заголовка (4 байта), заголовок JSON, выравнивание до 8, затем по слоям —
  // отпечатки и счёты связей и узлов, встреченных не реже minCount раз (одиночки не сохраняются — как и не считаются в
  // памяти графа). Книги в файле нет. sources — что прочитано: «датасет|конфигурация|раздел» → до какой строки;
  // charsRead — сколько символов (после загрузки датасеты продолжаются с прочитанного, а не с начала).
  const MAGIC = 'DGRAPH1\n';
  // Код (options.text === 'code', автор 2026-12-06: «пробуй теперь учить котлин»): обычная нормализация текста
  // схлопывает отступы, склеивает строки и делает буквы строчными — для кода только NFC, один вид перевода строки,
  // без невидимых и управляющих знаков (табуляция и перевод строки остаются).
  const INVISIBLE_CODE = /[­​-‏⁠-⁤﻿]/g, CONTROL_CODE = /[^\P{Cc}\n\t]/gu;
  const codeClean = (text) => String(text).normalize('NFC').replace(/\r\n?/g, '\n').replace(INVISIBLE_CODE, '').replace(CONTROL_CODE, '');
  const meta = (g) => ({version: 1, options: g.options, radii: g.radii, alphabet: g.alphabet, other: g.other, symbols: g.symbols, trained: g.trained,
    held: g.held, chunks: g.chunks, busy: g.busy, sources: g.sources || {}, charsRead: g.charsRead || {}});
  // tables[j] = {edges: {info, keys, counts}, nodes: {…}} — части файла (из таблиц одного потока или нескольких).
  function saveParts(head, tables) {
    const parts = [], layers = tables.map((layer) => {
      const info = {};
      for (const kind of ['edges', 'nodes']) {
        info[kind] = Object.assign({}, layer[kind].info, {used: layer[kind].keys.length});
        parts.push(layer[kind].keys, layer[kind].counts);
      }
      return info;
    });
    const header = new TextEncoder().encode(JSON.stringify(Object.assign({}, head, {layers})));
    let offset = 12 + header.length;
    offset += (8 - offset % 8) % 8;
    const start = offset;
    for (const part of parts) { offset += part.byteLength; offset += (8 - offset % 8) % 8; }
    const buffer = new ArrayBuffer(offset), bytes = new Uint8Array(buffer);
    bytes.set(new TextEncoder().encode(MAGIC), 0);
    new DataView(buffer).setUint32(8, header.length, true);
    bytes.set(header, 12);
    offset = start;
    for (const part of parts) { bytes.set(new Uint8Array(part.buffer, part.byteOffset, part.byteLength), offset); offset += part.byteLength; offset += (8 - offset % 8) % 8; }
    return buffer;
  }
  const tableInfo = (table) => ({bits: table.bits, threshold: table.threshold, prunes: table.prunes, forgotten: table.forgotten});
  function save(g, minCount = 2) {
    return saveParts(meta(g), g.radii.map((r, j) => {
      const layer = {};
      for (const kind of ['edges', 'nodes']) layer[kind] = g[kind][j] ? Object.assign({info: tableInfo(g[kind][j])}, g[kind][j].dump(minCount)) : emptyPart();
      return layer;
    }));
  }
  // Файл → заголовок и части таблиц (ключи и счёты — окна в тот же буфер, без копий).
  function readFile(buffer) {
    const bytes = new Uint8Array(buffer);
    if (new TextDecoder().decode(bytes.subarray(0, 8)) !== MAGIC) throw new Error('это не файл графа (.dgraph)');
    const length = new DataView(buffer).getUint32(8, true), header = JSON.parse(new TextDecoder().decode(bytes.subarray(12, 12 + length)));
    let offset = 12 + length;
    offset += (8 - offset % 8) % 8;
    const tables = header.layers.map((info) => {
      const layer = {};
      for (const kind of ['edges', 'nodes']) {
        const used = info[kind].used, keys = new Float64Array(buffer, offset, used);
        offset += keys.byteLength; offset += (8 - offset % 8) % 8;
        const counts = new Uint32Array(buffer, offset, used);
        offset += counts.byteLength; offset += (8 - offset % 8) % 8;
        layer[kind] = {info: info[kind], keys, counts};
      }
      return layer;
    });
    return {header, tables};
  }
  function load(buffer) {
    const {header, tables} = readFile(buffer);
    return loadParts(header, (j, kind) => tables[j][kind]);
  }
  // Граф по заголовку и частям, которые отдаёт part(j, kind) → {info, keys, counts} (файл больше 4 ГБ читается частями).
  function loadParts(header, part) {
    const g = create(header.options, []);  // без пустых таблиц: их заменят сохранённые
    g.owned = null;
    header.layers.forEach((_, j) => { for (const kind of ['edges', 'nodes']) { const p = part(j, kind); g[kind][j] = restoreTable(g.options, g.radii[j], kind, p.info, p.keys, p.counts); } });
    g.sieve = g.radii.map((r) => sieveFor(g.options, r));  // сито не сохраняется: после загрузки — пустое
    g.alphabet = header.alphabet;
    g.number = new Map(header.alphabet.map((s, n) => [s, n]));
    Object.assign(g, {other: header.other, symbols: header.symbols, trained: header.trained, held: header.held, chunks: header.chunks, busy: header.busy,
      sources: header.sources || {}, charsRead: header.charsRead || {}});
    return g;
  }

  return {OTHER, now, seeded, CountTable, PackedTable, restoreTable, emptyPart, hasNodes, sieveFor, create, encode, train, feed, sample, fixedProbes, documentMatch, matchStats, recall, RECALL_BACK, nodesAt, see, needKnown, measure, stats, save, load, loadParts, codeClean, meta, saveParts, readFile, MAGIC, edgeCounts, tableStats, edgeBits, nodeBits};
}

// Дочерний поток страницы: свои таблицы (связи или узлы какого-то слоя — как у сборки вне браузера). Учится на кусках,
// которые раздаёт главный поток, и отдаёт счёты следующих символов по запросу (для ответа и проверки).
function graphSubMain(self) {
  'use strict';
  const E = graphEngine();
  let g = null;
  const tails = new Map();  // источник → хвост окон (источники читаются и вперемешку)
  const owned = () => g.owned.map((id) => ({j: Math.floor(id / 2), kind: id % 2 ? 'nodes' : 'edges'}));
  const tables = () => owned().filter(({j, kind}) => g[kind][j]).map(({j, kind}) => {
    const state = Object.assign({j, kind}, E.tableStats(g[kind][j], kind));
    if (kind === 'edges' && g.sieve[j]) state.bytes += g.sieve[j].byteLength;  // сито — в «выделено»
    return state;
  });
  self.onmessage = (event) => {
    const message = event.data;
    try {
      if (message.type === 'init') {
        // empty — таблицы придут из файла графа (restore): пустые заранее не выделяются
        g = E.create(message.options, message.empty ? [] : message.owned);
        g.owned = message.owned;
        self.postMessage({type: 'ok', id: message.id, tables: message.empty ? [] : tables()});
      } else if (message.type === 'train') {
        g.tail = message.reset ? new Uint8Array(0) : tails.get(message.source) || new Uint8Array(0);  // хвост окон — у каждого источника свой
        const result = E.train(g, new Uint8Array(message.buffer));
        tails.set(message.source, g.tail);
        self.postMessage({type: 'trained', id: message.id, hits: result.hits, places: result.places, newEdges: result.newEdges, newNodes: result.newNodes, tables: tables()});
      } else if (message.type === 'counts') {
        // Счёты 256 следующих символов для узлов слоя j: lanes — пары полос (a, b) подряд.
        const lanes = message.lanes, n = lanes.length / 2, out = new Uint32Array(n * 256);
        for (let k = 0; k < n; k++) E.edgeCounts(g.edges[message.j], message.j, lanes[2 * k], lanes[2 * k + 1], out.subarray(256 * k, 256 * k + 256));
        self.postMessage({type: 'counts', id: message.id, counts: out}, [out.buffer]);
      } else if (message.type === 'dump') {
        const parts = [], transfer = [];
        for (const {j, kind} of owned()) {
          const table = g[kind][j], {keys, counts} = table.dump(message.minCount);
          parts.push({j, kind, info: {bits: table.bits, threshold: table.threshold, prunes: table.prunes, forgotten: table.forgotten}, keys, counts});
          transfer.push(keys.buffer, counts.buffer);
        }
        self.postMessage({type: 'dump', id: message.id, parts}, transfer);
      } else if (message.type === 'kept') {
        // Сохранение частями (сервис графа): сколько записей уйдёт в файл из каждой своей таблицы — для заголовка.
        const parts = owned().map(({j, kind}) => { const table = g[kind][j]; return {j, kind, info: {bits: table.bits, threshold: table.threshold, prunes: table.prunes, forgotten: table.forgotten}, used: table.kept(message.minCount)}; });
        self.postMessage({type: 'kept', id: message.id, parts});
      } else if (message.type === 'dumpOne') {
        const table = g[message.kind][message.j], {keys, counts} = table.dump(message.minCount);
        self.postMessage({type: 'dumpOne', id: message.id, keys, counts}, [keys.buffer, counts.buffer]);
      } else if (message.type === 'restore') {
        for (const part of message.parts) {
          g[part.kind][part.j] = E.restoreTable(g.options, g.radii[part.j], part.kind, part.info, part.keys, part.counts);
          if (part.kind === 'edges') g.sieve[part.j] = E.sieveFor(g.options, g.radii[part.j]);  // сито после загрузки — пустое
        }
        self.postMessage({type: 'ok', id: message.id, tables: tables()});
      }
    } catch (error) {
      self.postMessage({type: 'failed', id: message.id, error: String(error && error.stack ? error.stack : error)});
    }
  };
}

// Главный поток счёта страницы (сообщения init, chunk, see, save, load — как раньше): раскодирует и нормализует текст,
// нумерует символы, откладывает проверочное, раздаёт обучение дочерним потокам (таблицы — у них: таблица 2j — связи
// слоя j, 2j + 1 — узлы; самая дорогая — потоку, у которого пока меньше всего). Пока дочерние учатся на куске, главный
// уже готовит следующий. Ответ и проверка спрашивают счёты у владельцев таблиц связей.
function graphWorkerMain(self) {
  'use strict';
  const {clean: proseClean, split} = self.DampText;
  const clean = (text) => (g && g.options && g.options.text === 'code' ? E.codeClean(text) : proseClean(text));  // код — без нормализации текста
  const E = graphEngine();
  let g = null, subs = [], owner = [], subSource = null, chain = Promise.resolve();
  // tableState: «j:kind» → состояние таблицы (из ответов дочерних). Источников (файлов, датасетов) может читаться
  // несколько сразу, куски вперемешку: у каждого свой раскодировщик байтов (decoders) и свой «окна заново» (resetNext),
  // у дочерних — свой хвост окон (автор 2026-12-06: «делай всё, что точно» — несколько датасетов сразу).
  let tableState = new Map(), resetNext = new Map(), decoders = new Map();
  const waiting = new Map();
  let asked = 0;
  const encode = (text, grow) => E.encode(g, split(clean(text)), grow);
  const ask = (n, message, transfer) => new Promise((resolve, reject) => {
    const id = ++asked;
    waiting.set(id, {resolve, reject});
    subs[n].postMessage(Object.assign({id}, message), transfer || []);
  });
  const remember = (reply) => { for (const t of reply.tables || []) tableState.set(`${t.j}:${t.kind}`, t); return reply; };

  // Дочерние потоки: таблицы по ним жадно по цене (размер таблицы и цепочка слоёв поуже).
  async function spawn(options, count, empty) {
    for (const sub of subs) sub.terminate();
    subs = []; tableState = new Map(); chain = Promise.resolve(); resetNext = new Map(); decoders = new Map();
    const radii = [...new Set(options.widths.map((w) => Math.floor(w / 2)))].sort((a, b) => a - b), L = radii.length;
    count = Math.max(1, Math.min(E.hasNodes(options) ? 2 * L : L, count));  // потоков не больше, чем таблиц
    const cost = (id) => { const j = Math.floor(id / 2), r = radii[j]; return (r === 0 ? 0.2 : r === 1 ? 0.6 : 1 + (id % 2 ? 0 : 0.3)) + 0.15 * j; };
    const groups = Array.from({length: count}, () => []), load = new Float64Array(count);
    const ids = Array.from({length: 2 * L}, (_, k) => k).filter((id) => id % 2 === 0 || E.hasNodes(options));  // без узлов — только связи
    for (const id of ids.sort((x, y) => cost(y) - cost(x))) { const k = load.indexOf(Math.min(...load)); groups[k].push(id); load[k] += cost(id); }
    owner = radii.map(() => ({edges: -1, nodes: -1}));
    const url = URL.createObjectURL(new Blob([subSource], {type: 'text/javascript'}));
    groups.forEach((ids, n) => {
      const sub = new Worker(url);
      sub.onmessage = (event) => {
        const reply = event.data, asked = waiting.get(reply.id);
        if (!asked) return;
        waiting.delete(reply.id);
        if (reply.type === 'failed') asked.reject(new Error(reply.error)); else asked.resolve(reply);
      };
      subs.push(sub);
      for (const id of ids) owner[Math.floor(id / 2)][id % 2 ? 'nodes' : 'edges'] = n;
    });
    await Promise.all(groups.map((ids, n) => ask(n, {type: 'init', options, owned: ids.sort((a, b) => a - b), empty}).then(remember)));
    return groups;
  }

  // Кусок номеров символов: конец (holdShare %) — в проверочное; остальное — дочерним, по порядку кусков.
  function feed(symbols, last, source) {
    g.symbols += symbols.length;
    g.chunks++;
    const hold = Math.floor(symbols.length * (g.options.holdShare || 0) / 100);
    let train = symbols;
    if (hold >= 200) { train = symbols.subarray(0, symbols.length - hold); E.sample(g, symbols.subarray(symbols.length - hold)); g.held += hold; }
    const reset = resetNext.has(source) ? resetNext.get(source) : true;  // новый источник — окна заново
    if (last) resetNext.delete(source); else resetNext.set(source, hold >= 200);  // за отложенным — окна заново
    g.trained += train.length;
    const step = chain.then(() => Promise.all(subs.map((_, n) => { const copy = train.slice(); return ask(n, {type: 'train', buffer: copy.buffer, reset, source}, [copy.buffer]); })));
    chain = step.catch(() => {});
    return step.then((replies) => {
      const L = g.radii.length, sum = (field) => { const out = new Float64Array(L); for (const reply of replies) for (let j = 0; j < L; j++) out[j] += reply[field][j]; return out; };
      replies.forEach(remember);
      return {hits: sum('hits'), places: sum('places'), newEdges: sum('newEdges'), newNodes: sum('newNodes')};
    });
  }

  // Счёты следующих символов для пачки узлов слоя j (у владельца таблицы связей).
  const counts = (j, nodes) => {
    const lanes = new Uint32Array(2 * nodes.length);
    nodes.forEach(([a, b], k) => { lanes[2 * k] = a; lanes[2 * k + 1] = b; });
    return ask(owner[j].edges, {type: 'counts', j, lanes}, [lanes.buffer]).then((reply) => reply.counts);
  };
  // Ответ для многих набранных сразу (проверка — пачкой по слою): самый широкий слой, у узла которого есть связи не
  // реже minCount, даёт следующий символ; и так length символов. Как see в ядре.
  async function seeMany(typedList, minCount, length, useRecall = false) {
    const state = typedList.map((typed) => ({t: Array.from(typed), typed: typed.length, line: [], known: 0, layer: -1, done: false, recalled: false}));
    for (let step = 0; step < length; step++) {
      const active = state.filter((s) => !s.done);
      if (!active.length) break;
      const nodes = active.map((s) => E.nodesAt(g, s.t)), chosen = active.map(() => -1), depth = active.map(() => -1);
      for (let j = g.radii.length - 1; j >= 0; j--) {
        const need = [];
        active.forEach((s, k) => { if (chosen[k] < 0 && nodes[k].length > j) need.push(k); });
        if (!need.length) continue;
        const all = await counts(j, need.map((k) => nodes[k][j]));
        need.forEach((k, n) => {
          let best = 0;
          for (let s = 0; s < 256; s++) { const c = all[256 * n + s]; if (c >= minCount && c > best) { best = c; chosen[k] = s; } }
          if (chosen[k] >= 0) depth[k] = j;
        });
      }
      active.forEach((s, k) => {
        if (useRecall) {  // память текста — как в E.see
          let width = chosen[k] >= 0 ? 2 * g.radii[depth[k]] + 1 : 0;
          if (step === 0 && width < E.needKnown(g, s.typed)) width = 0;
          const own = E.recall(g, s.t, width ? chosen[k] : -1, width);
          if (own >= 0 && own !== (width ? chosen[k] : -1)) {
            if (step === 0) { s.known = Infinity; s.layer = -2; s.recalled = true; }
            s.line.push(own); s.t.push(own);
            return;
          }
          if (step === 0 && !width) { s.done = true; return; }
        }
        if (chosen[k] < 0 || (step > 0 && g.radii[depth[k]] < 1)) { s.done = true; return; }
        if (step === 0) { s.known = 2 * g.radii[depth[k]] + 1; s.layer = depth[k]; }
        s.line.push(chosen[k]); s.t.push(chosen[k]);
      });
    }
    return state.map((s) => {
      const silent = !s.line.length || s.known < E.needKnown(g, s.typed);
      return {line: silent ? [] : s.line, known: s.known, layer: silent ? -1 : s.layer, recalled: !silent && s.recalled};
    });
  }
  // Граф слова (карточка «Граф слова» страницы; автор 2026-12-06: «строй граф прямо на нашей странице по всему что есть
  // в инпуте», «узлы с высоким рейтингом показывай, с низким — скрывай», затем «убери „до пробела“, делай ползунок,
  // который будет регулировать глубину»). В центре — набираемое слово (от последней не буквы; набранное кончается не
  // буквой — последний символ). Справа — продолжения на depth символов (через пробелы и знаки; из набранного, а если
  // выбрана левая строка — из «левая строка + слово»), связь — у самого широкого слоя, знающего её (как ответ графа).
  // Слева — что граф знает перед словом, на depth символов (не больше, чем накроет окно 17): строка «x … слово» жива, если
  // окно, накрывшее x, знает её (≥ MIN); порядок x и соседей справа проверяется связями вперёд в узких окнах (узел хранит
  // символы по сторону от центра окна набором). У узла показаны дети со счётом не меньше share от всех его детей, не
  // больше top, остальные скрыты (сколько и с каким счётом); раскрываются сильнейшие, всего не больше nodes узлов.
  async function wordGraph(message) {
    // budget — узлов на сторону поровну по уровням (не меньше 3 на уровень): на уровне остаются сильнейшие связи всей стороны —
    // вглубь идут самые сильные цепочки (иначе узлы съедают первые уровни и глубина не растёт, а без предела — сотни узлов)
    const MIN = 2, share = message.share ?? 0.03, top = message.top ?? 5, depth = Math.max(1, Math.min(24, message.depth ?? 8)), budget = message.nodes ?? 40;
    const perLevel = Math.max(3, Math.ceil(budget / depth));
    const isWord = new Uint8Array(256), pattern = g.options.text === 'code' ? /[\p{L}\p{N}_]/u : /[\p{L}\p{N}]/u;
    g.alphabet.forEach((s, n) => { isWord[n] = pattern.test(s) ? 1 : 0; });
    const name = (s) => (s < g.alphabet.length ? g.alphabet[s] : '¤');
    const typed = Array.from(encode(message.text || '', false));
    let k = typed.length;
    while (k > 0 && isWord[typed[k - 1]]) k--;
    // whole (страница, автор 2026-12-06: «можно сделать, чтобы по всему, что есть в поле ввода, строился?») — в центре всё
    // набранное: справа — его продолжения, слева — что перед его началом (окно 17 накрывает новый символ и столько начала
    // набранного, сколько поместится); иначе — последнее слово
    const whole = Boolean(message.whole);
    const core = whole ? typed : k < typed.length ? typed.slice(k) : typed.slice(-1);
    const head = (taken) => core.slice(0, Math.min(core.length, 17 - taken));  // начало центра, что накроет окно вместе с taken символами слева
    const leftText = typeof message.leftText === 'string' ? Array.from(encode(message.leftText, false)) : null;
    // счёты следующего символа пачкой; strict — только самый широкий слой, что помещается, иначе — самый широкий знающий
    async function nextMany(contexts, strict) {
      const nodes = contexts.map((t) => E.nodesAt(g, t.length > 40 ? t.slice(t.length - 40) : t)), out = contexts.map(() => null), width = contexts.map(() => 0);
      for (let j = g.radii.length - 1; j >= 0; j--) {
        const need = [];
        contexts.forEach((_, i) => { if (!out[i] && nodes[i].length > j && (!strict || nodes[i].length - 1 === j)) need.push(i); });
        if (!need.length) continue;
        const all = await counts(j, need.map((i) => nodes[i][j]));
        need.forEach((i, n) => {
          const c = all.subarray(256 * n, 256 * n + 256);
          if (strict || c.some((v) => v >= MIN)) { out[i] = c; width[i] = 2 * g.radii[j] + 1; }
        });
      }
      return contexts.map((_, i) => ({c: out[i] || new Uint32Array(256), w: width[i]}));
    }
    const leaf = (ch, c, w) => ({ch, c, w, kids: [], total: 0, hidden: 0, hiddenSum: 0});
    // само набранное — куски от развилки до развилки (автор 2026-12-06: «склеенные показывай склеенными, хочу видеть, из
    // каких кусков всё состоит»): после символа i — развилка, если у графа там ≥ 2 сильных продолжений (не слабее share от
    // всех, как у веток); cuts — места в слове, где начинается новый кусок
    const base = leftText ? leftText : typed.slice(0, typed.length - core.length), cutCtx = [];
    for (let i = 1; i < core.length; i++) cutCtx.push([...base.slice(-40), ...core.slice(0, i)]);
    const cuts = [];
    (cutCtx.length ? await nextMany(cutCtx, false) : []).forEach(({c}, n) => {
      let total = 0, strong = 0;
      for (let x = 0; x < 256; x++) if (c[x] >= MIN) total += c[x];
      for (let x = 0; x < 256; x++) if (c[x] >= MIN && c[x] >= share * total) strong++;
      if (strong >= 2) cuts.push(n + 1);
    });
    // справа — продолжения на depth символов
    const right = leaf('', 0, 0);
    let frontier = [{node: right, t: leftText ? [...leftText, ...core] : typed, d: 0}];
    while (frontier.length) {
      const got = await nextMany(frontier.map((f) => f.t), false), cands = [];
      frontier.forEach((f, i) => {
        const {c, w} = got[i], kids = [];
        let total = 0;
        for (let s = 0; s < 256; s++) if (c[s] >= MIN) { total += c[s]; kids.push(s); }
        Object.assign(f.node, {total, width: w});
        kids.sort((a, b) => c[b] - c[a]);
        kids.forEach((s, r) => {
          if (r >= top || c[s] < share * total) { f.node.hidden++; f.node.hiddenSum += c[s]; return; }
          cands.push({f, s, c: c[s], w});
        });
      });
      cands.sort((a, b) => b.c - a.c);  // уровень — сильнейшие связи всей стороны
      const next = [];
      let taken = 0;
      for (const q of cands) {
        if (taken >= perLevel) { q.f.node.hidden++; q.f.node.hiddenSum += q.c; continue; }
        const kid = leaf(name(q.s), q.c, q.w);
        q.f.node.kids.push(kid); taken++;
        if (q.f.d + 1 < depth) next.push({node: kid, t: [...q.f.t.slice(-40), q.s], d: q.f.d + 1}); else kid.cut = 'depth';
      }
      frontier = next;
    }
    for (const f of frontier) f.node.cut = 'nodes';
    // слева — что граф знает перед словом
    const left = Object.assign(leaf('', 0, 0), {s: []});
    let front = [left];
    for (let d = 1; d <= depth && front.length; d++) {
      const probe = [];
      for (const node of front) for (let s = 0; s < g.alphabet.length; s++) { const S = [s, ...node.s, ...head(node.s.length + 1)]; if (S.length <= 18 && S.length > node.s.length + 1) probe.push({node, s, S}); }
      if (!probe.length) break;
      // окно должно накрыть x: длина контекста нечётная — связь «S без последней → последняя» или все продолжения S
      const odd = (S) => (S.length - 1) % 2 === 1;
      const got = await nextMany(probe.map((q) => (odd(q.S) ? q.S.slice(0, -1) : q.S)), true), groups = new Map();
      probe.forEach((q, i) => {
        const {c, w} = got[i], n = odd(q.S) ? c[q.S[q.S.length - 1]] : c.reduce((x, v) => x + (v >= MIN ? v : 0), 0);
        if (n < MIN) return;
        if (!groups.has(q.node)) groups.set(q.node, []);
        groups.get(q.node).push({node: q.node, s: q.s, n, w, S: q.S});
      });
      const cands = [];
      for (const [node, list] of groups) {
        list.sort((a, b) => b.n - a.n);
        node.total = list.reduce((x, q) => x + q.n, 0);
        list.forEach((q, r) => { if (r < top + 4 && q.n >= share * node.total) cands.push(q); else { node.hidden++; node.hiddenSum += q.n; } });
      }
      // порядок: связи вперёд «x → сосед» (окно 1) и «x сосед → следующий» (окно 3)
      const ctxs = [], owner = [];
      cands.forEach((q, i) => { for (const m of [1, 3]) if (m < q.S.length) { ctxs.push(q.S.slice(0, m)); owner.push([i, q.S[m]]); } });
      const vgot = await nextMany(ctxs, true), weakest = cands.map(() => Infinity);
      vgot.forEach(({c}, n) => { const [i, s] = owner[n]; weakest[i] = Math.min(weakest[i], c[s]); });
      const kept = new Map(), grow = [], order = cands.map((q, i) => i).sort((a, b) => cands[b].n - cands[a].n);
      let taken = 0;
      for (const i of order) {
        const q = cands[i], list = kept.get(q.node) || [];
        kept.set(q.node, list);
        if (weakest[i] >= MIN && list.length < top && taken < perLevel) {
          const kid = Object.assign(leaf(name(q.s), q.n, q.w), {s: [q.s, ...q.node.s]});
          q.node.kids.push(kid); list.push(kid); taken++;
          if (d < depth && kid.s.length + Math.min(core.length, whole ? 1 : core.length) + 1 <= 18) grow.push(kid); else kid.cut = 'depth';
        } else { q.node.hidden++; q.node.hiddenSum += q.n; }
      }
      for (const node of kept.keys()) node.kids.sort((a, b) => b.c - a.c);
      front = grow;
    }
    const strip = (node) => { delete node.s; node.kids.forEach(strip); return node; };
    return {word: core.map(name).join(''), whole, leftText: leftText ? message.leftText : null, depth, cuts, left: strip(left), right};
  }
  async function measure() {
    // Снимок проверочных: пока проверка ждёт ответов дочерних, следующий кусок может добавить или заменить проверочные.
    const probes = g.probes.slice(), at = g.symbols;
    const answers = await seeMany(probes.map((probe) => probe.typed), 2, 4);
    let right = 0, four = 0, silent = 0;
    answers.forEach((answer, k) => {
      const next = probes[k].next;
      if (!answer.line.length) { silent++; return; }
      if (answer.line[0] === next[0]) right++;
      if (answer.line.length === 4 && answer.line.every((s, n) => s === next[n])) four++;
    });
    const n = probes.length;
    let diag;
    try { diag = await diagnose(probes, answers); } catch (error) { diag = {error: String(error)}; }  // разбор не должен мешать обучению
    g.quality = {at, n, right: 100 * right / n, four: 100 * four / n, silent: 100 * silent / n, diag};
  }
  // Постоянный проверочный набор (E.fixedProbes): меряется раз в FIXED_EVERY кусков, в конце каждого источника и сразу
  // после загрузки набора; итог — всего и по каждому датасету, разбор по слоям — на нём же (он не дрейфует).
  const FIXED_EVERY = 15;
  async function measureFixed() {
    const probes = [], owner = [], at = g.symbols;
    for (const set of g.fixed) for (const probe of set.probes) { probes.push({typed: E.encode(g, probe.typed, false), next: E.encode(g, probe.next, false)}); owner.push(set.name); }
    const answers = await seeMany(probes.map((probe) => probe.typed), 2, 4);
    const total = {n: 0, right: 0, four: 0, silent: 0}, sets = {};
    answers.forEach((answer, k) => {
      const next = probes[k].next, set = sets[owner[k]] || (sets[owner[k]] = {n: 0, right: 0, four: 0, silent: 0});
      for (const target of [total, set]) {
        target.n++;
        if (!answer.line.length) { target.silent++; continue; }
        if (answer.line[0] === next[0]) target.right++;
        if (answer.line.length === 4 && answer.line.every((s, n) => s === next[n])) target.four++;
      }
    });
    const share = (part) => ({n: part.n, right: 100 * part.right / part.n, four: 100 * part.four / part.n, silent: 100 * part.silent / part.n});
    // с памятью текста (E.recall) — те же запросы
    const recalled = await seeMany(probes.map((probe) => probe.typed), 2, 4, true), ownTotal = {n: 0, right: 0, four: 0, silent: 0}, ownSets = {};
    recalled.forEach((answer, k) => {
      const next = probes[k].next, set = ownSets[owner[k]] || (ownSets[owner[k]] = {n: 0, right: 0, four: 0, silent: 0});
      for (const target of [ownTotal, set]) {
        target.n++;
        if (!answer.line.length) { target.silent++; continue; }
        if (answer.line[0] === next[0]) target.right++;
        if (answer.line.length === 4 && answer.line.every((s, n) => s === next[n])) target.four++;
      }
    });
    let diag;
    try { diag = await diagnose(probes, answers); diag.match = E.matchStats(probes, answers); } catch (error) { diag = {error: String(error)}; }
    g.fixedQuality = Object.assign(share(total), {at, sets: Object.fromEntries(Object.entries(sets).map(([name, part]) => [name, share(part)])), diag,
      recall: Object.assign(share(ownTotal), {sets: Object.fromEntries(Object.entries(ownSets).map(([name, part]) => [name, share(part)]))})});
  }
  // Разбор проверки — для журнала наблюдения за обучением (ответы не меняет). По первому символу ответа: что знает каждый
  // слой (у его узла есть связь не реже двух раз), верен ли его лучший символ, есть ли верный среди трёх лучших; кто
  // ответил и верно ли; «оракул» — верен хоть один слой; «спасение» — ответ неверен или молчит, а какой-то слой верен;
  // два самых широких знающих слоя — согласны или нет и кто прав при несогласии; уверенность ответившего слоя (доля
  // лучшего символа в счётах); место в слове (набранное кончается пробелом — начало слова; следующий — пробел).
  async function diagnose(probes, answers) {
    const L = g.radii.length, space = g.number.get(' ');
    const nodes = probes.map((probe) => E.nodesAt(g, Array.from(probe.typed)));
    const best = probes.map(() => new Int16Array(L).fill(-1)), share = probes.map(() => new Float64Array(L)), rank = probes.map(() => new Int16Array(L).fill(-1));
    for (let j = 0; j < L; j++) {
      const idx = [];
      probes.forEach((probe, k) => { if (nodes[k].length > j) idx.push(k); });
      if (!idx.length) continue;
      const all = await counts(j, idx.map((k) => nodes[k][j]));
      idx.forEach((k, n) => {
        const row = all.subarray(256 * n, 256 * n + 256), want = probes[k].next[0];
        let top = -1, topCount = 0, total = 0;
        for (let s = 0; s < 256; s++) { const c = row[s]; if (c >= 2) { total += c; if (c > topCount) { topCount = c; top = s; } } }
        if (top < 0) return;
        best[k][j] = top; share[k][j] = topCount / total;
        if (row[want] >= 2) { let higher = 0; for (let s = 0; s < 256; s++) if (row[s] > row[want]) higher++; rank[k][j] = higher; }
      });
    }
    const layers = g.radii.map((r) => ({width: 2 * r + 1, known: 0, top1: 0, top3: 0, answered: 0, answeredRight: 0}));
    const diag = {n: probes.length, layers, oracle: 0, rescue: 0, agree: {n: 0, right: 0}, split: {n: 0, wide: 0, narrow: 0},
      place: {wordStart: {n: 0, right: 0}, inWord: {n: 0, right: 0}, nextSpace: {n: 0, right: 0}},
      confidence: [{below: 1 / 3, n: 0, right: 0}, {below: 2 / 3, n: 0, right: 0}, {below: 1.01, n: 0, right: 0}]};
    probes.forEach((probe, k) => {
      const want = probe.next[0], answer = answers[k], right = answer.line.length > 0 && answer.line[0] === want, knowing = [];
      let any = false;
      for (let j = 0; j < L; j++) {
        if (best[k][j] < 0) continue;
        layers[j].known++; knowing.push(j);
        if (best[k][j] === want) { layers[j].top1++; any = true; }
        if (rank[k][j] >= 0 && rank[k][j] < 3) layers[j].top3++;
      }
      if (any) diag.oracle++;
      if (!right && any) diag.rescue++;
      if (answer.layer >= 0) {
        layers[answer.layer].answered++;
        if (right) layers[answer.layer].answeredRight++;
        const bucket = diag.confidence.find((b) => share[k][answer.layer] < b.below);
        bucket.n++; if (right) bucket.right++;
      }
      if (knowing.length >= 2) {
        const wide = best[k][knowing[knowing.length - 1]], narrow = best[k][knowing[knowing.length - 2]];
        if (wide === narrow) { diag.agree.n++; if (wide === want) diag.agree.right++; } else { diag.split.n++; if (wide === want) diag.split.wide++; if (narrow === want) diag.split.narrow++; }
      }
      const place = probe.typed[probe.typed.length - 1] === space ? diag.place.wordStart : diag.place.inWord;
      place.n++; if (right) place.right++;
      if (want === space) { diag.place.nextSpace.n++; if (right) diag.place.nextSpace.right++; }
    });
    return diag;
  }

  function stats(last) {
    const layers = g.radii.map((r, j) => {
      const edges = tableState.get(`${j}:edges`) || {}, nodes = tableState.get(`${j}:nodes`) || {};
      return {width: 2 * r + 1, nodes: nodes.used || 0, edges: edges.kept || 0, table: edges.used || 0, threshold: edges.threshold || 1,
        prunes: edges.prunes || 0, forgotten: edges.forgotten || 0, newEdges: last ? last.newEdges[j] : 0, newNodes: last ? last.newNodes[j] : 0,
        hit: last && last.places[j] ? 100 * last.hits[j] / last.places[j] : null};
    });
    const edges = layers.reduce((sum, layer) => sum + layer.edges, 0);
    let tableBytes = 0;
    for (const t of tableState.values()) tableBytes += t.bytes || 0;
    return {symbols: g.symbols, trained: g.trained, held: g.held, chunks: g.chunks, alphabet: g.alphabet.length, other: g.other,
      busy: g.busy, speed: g.busy ? g.trained / (g.busy / 1000) : 0, bytes: edges * 10, tableBytes, probes: g.probes.length, quality: g.quality, fixed: g.fixedQuality || null, layers,
      workers: subs.length};
  }

  self.onmessage = async (event) => {
    const message = event.data;
    try {
      if (message.type === 'init') {
        subSource = message.subSource;
        g = E.create(message.options, []);
        g.owned = null;
        await spawn(message.options, message.workers || 4, false);
        self.postMessage({type: 'ready', id: message.id, stats: stats(null)});
      } else if (message.type === 'chunk') {
        const started = E.now();
        let decoder = decoders.get(message.source);
        if (!decoder && message.text === undefined) { decoder = new TextDecoder('utf-8'); decoders.set(message.source, decoder); }
        if (message.last) decoders.delete(message.source);
        // Кусок — байты файла или ссылки (раскодируются здесь, с переносом неполной буквы в следующий кусок) или готовый
        // текст (строки датасета).
        const text = message.text !== undefined ? message.text : decoder.decode(new Uint8Array(message.buffer), {stream: !message.last});
        const last = await feed(encode(text, true), message.last, message.source);
        g.busy += E.now() - Math.max(started, g.lastEnd || 0);  // куски перекрываются — время не считается дважды
        g.lastEnd = E.now();
        g.sinceQuality++;
        if (g.probes.length && (g.sinceQuality >= g.options.measureEvery || message.last)) { await measure(); g.sinceQuality = 0; }
        g.sinceFixed = (g.sinceFixed || 0) + 1;
        if (g.fixed && (g.sinceFixed >= FIXED_EVERY || message.last)) { g.sinceFixed = 0; await measureFixed(); }
        self.postMessage({type: 'progress', id: message.id, stats: stats(last)});
      } else if (message.type === 'testset') {
        // Постоянный проверочный набор: тексты → запросы; если в графе уже что-то есть — сразу замер.
        g.fixed = E.fixedProbes(message.texts, clean, split, message.per || 300);
        if (g.trained) await measureFixed();
        self.postMessage({type: 'testset', id: message.id, sets: g.fixed.map((set) => ({name: set.name, n: set.probes.length})), stats: stats(null)});
      } else if (message.type === 'word') {
        self.postMessage({type: 'word', id: message.id, result: await wordGraph(message)});
      } else if (message.type === 'see') {
        const [answer] = await seeMany([encode(message.text, false)], 2, 24, Boolean(message.recall));
        self.postMessage({type: 'seen', id: message.id, line: answer.line.map((s) => (s === E.OTHER ? '¤' : g.alphabet[s])).join(''), known: answer.known,
          width: answer.layer >= 0 ? 2 * g.radii[answer.layer] + 1 : 0, recalled: answer.recalled});
      } else if (message.type === 'save') {
        if (message.sources) g.sources = message.sources;  // что прочитано — знает страница
        if (message.chars) g.charsRead = message.chars;
        await chain;  // куски, ушедшие дочерним, — доучены
        const replies = await Promise.all(subs.map((_, n) => ask(n, {type: 'dump', minCount: 2})));
        const tables = g.radii.map(() => ({}));
        for (const reply of replies) for (const part of reply.parts) tables[part.j][part.kind] = part;
        for (const layer of tables) for (const kind of ['edges', 'nodes']) if (!layer[kind]) layer[kind] = E.emptyPart();  // узлов нет — пустая часть
        const buffer = E.saveParts(E.meta(g), tables);
        self.postMessage({type: 'saved', id: message.id, buffer}, [buffer]);
      } else if (message.type === 'saveBegin') {
        // Сохранение частями (сервис графа: файл больше 4 ГБ одним куском не собрать): заголовок и размеры частей,
        // затем таблицы по одной (dumpTable). Пока сохраняется, сервис не льёт куски — размеры не меняются.
        if (message.sources) g.sources = message.sources;
        if (message.chars) g.charsRead = message.chars;
        await chain;
        const replies = await Promise.all(subs.map((_, n) => ask(n, {type: 'kept', minCount: 2})));
        self.postMessage({type: 'saveBegun', id: message.id, head: E.meta(g), parts: replies.flatMap((reply) => reply.parts)});
      } else if (message.type === 'dumpTable') {
        await chain;
        const reply = await ask(owner[message.j][message.kind], {type: 'dumpOne', j: message.j, kind: message.kind, minCount: 2});
        self.postMessage({type: 'table', id: message.id, keys: reply.keys, counts: reply.counts}, [reply.keys.buffer, reply.counts.buffer]);
      } else if (message.type === 'load') {
        subSource = message.subSource;
        // Файл целиком (страница) или заголовок и чтение частей по одной (сервис: файл больше 4 ГБ).
        const {header, tables} = message.buffer ? E.readFile(message.buffer) : {header: message.header, tables: null};
        g = E.create(header.options, []);
        g.owned = null;
        g.options = Object.assign({}, header.options, message.options || {});  // проверка и забывание — как на странице
        g.alphabet = header.alphabet;
        g.number = new Map(header.alphabet.map((s, n) => [s, n]));
        Object.assign(g, {other: header.other, symbols: header.symbols, trained: header.trained, held: header.held, chunks: header.chunks, busy: header.busy,
          sources: header.sources || {}, charsRead: header.charsRead || {}});
        const groups = await spawn(g.options, message.workers || 4, true);
        if (tables) {
          await Promise.all(groups.map((ids, n) => {
            const parts = ids.map((id) => { const j = Math.floor(id / 2), kind = id % 2 ? 'nodes' : 'edges', part = tables[j][kind]; return {j, kind, info: part.info, keys: part.keys.slice(), counts: part.counts.slice()}; });
            return ask(n, {type: 'restore', parts}, parts.flatMap((part) => [part.keys.buffer, part.counts.buffer])).then(remember);
          }));
        } else {
          // по одному потоку: в памяти разом — части одного потока, а не всего файла
          for (const [n, ids] of groups.entries()) {
            const parts = ids.map((id) => { const j = Math.floor(id / 2), kind = id % 2 ? 'nodes' : 'edges', part = message.readPart(j, kind); return {j, kind, info: part.info, keys: part.keys, counts: part.counts}; });
            remember(await ask(n, {type: 'restore', parts}, parts.flatMap((part) => [part.keys.buffer, part.counts.buffer])));
          }
        }
        self.postMessage({type: 'loaded', id: message.id, options: g.options, sources: g.sources, chars: g.charsRead, stats: stats(null)});
      }
    } catch (error) {
      self.postMessage({type: 'failed', id: message.id, error: String(error && error.stack ? error.stack : error)});
    }
  };
}

// В Node: graphEngine — сборке (tools/text/graph_build.js); graphWorkerMain и graphSubMain — сервису графа
// (tools/text/graph_service.js: тот же координатор, что у страницы, с переходниками вместо браузерных Worker и Blob).
if (typeof module !== 'undefined' && module.exports) module.exports = {graphEngine, graphWorkerMain, graphSubMain};
