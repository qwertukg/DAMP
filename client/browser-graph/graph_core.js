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
  // Развилки узлов мест (иерархия, уровень 3; автор 2026-12-06: «сначала будет склеиваться, потом ветвиться, потом
  // склеиваться в других местах — и так будет расти иерархия»; «на новом графе можно склеивать во время обучения — там же
  // можно расклеить всегда и в том месте создать ветвление»). У узла — главное продолжение (буква), его счёт и счёт всех
  // продолжений; развилка — главное продолжение меньше 0.9 всех (сильная связь — как в замере цепочек); продолжения снова
  // сошлись в одно — узел снова склейка. При заполнении забывает редкие узлы, как CountTable.
  // В обе стороны (автор: «разве тут в обе стороны не лучше будет?»): узел помнит и главного предшественника — узел места
  // буквой раньше; слияние — разные прошлые сходятся в этот узел (главный предшественник меньше 0.9) — кусок начинается
  // здесь: так общие части разных слов («ный» у «прекрасный» и «ужасный») становятся своими кусками.
  // Записи узлов — подряд по 8 чисел на место (ключ — две половины, всего, главное продолжение и его счёт, всего назад,
  // главный предшественник и его счёт): одно место — одно обращение к памяти, а не семь массивов (замер 2026-12-06:
  // у «сторон» три такие таблицы на слой). wide — продолжение не буква, а узел (отпечаток 32 бита; «стороны»).
  class ForkTable {
    constructor(bits, fill = 0.6, wide = false) {
      this.bits = bits; this.capacity = 1 << bits; this.mask = this.capacity - 1; this.wide = wide;
      this.data = new Uint32Array(this.capacity * 8);
      this.used = 0; this.limit = Math.floor(this.capacity * fill); this.threshold = 1; this.prunes = 0; this.forgotten = 0;
    }
    // узел key прошёл в букву next, пришёл из узла prev (отпечаток; −1 — не известно): 1 — развилка вперёд, 2 — слияние назад
    see(key, hash, next, prev) {
      const d = this.data, mask = this.mask, lo = key >>> 0, hi = Math.floor(key / 4294967296);
      let i = hash & mask, b = i << 3;
      while ((d[b] !== 0 || d[b + 1] !== 0) && (d[b] !== lo || d[b + 1] !== hi)) { i = (i + 1) & mask; b = i << 3; }
      if (d[b] === 0 && d[b + 1] === 0) {
        d[b] = lo; d[b + 1] = hi; this.used++; d[b + 2] = 1; d[b + 3] = next; d[b + 4] = 1;
        if (prev >= 0) { d[b + 5] = 1; d[b + 6] = prev; d[b + 7] = 1; }
        if (this.used > this.limit) this.prune();
        return 0;
      }
      const total = ++d[b + 2];
      if (d[b + 3] === next) d[b + 4]++;
      else if (d[b + 4] * 2 < total) { d[b + 3] = next; d[b + 4] = 1; }  // главное продолжение сменилось
      let flags = d[b + 4] < 0.9 * total ? 1 : 0;
      if (prev >= 0) {
        const back = ++d[b + 5];
        if (d[b + 7] === 0 || d[b + 6] === prev) { d[b + 6] = prev; d[b + 7]++; }
        else if (d[b + 7] * 2 < back) { d[b + 6] = prev; d[b + 7] = 1; }  // главный предшественник сменился
        if (d[b + 7] < 0.9 * back) flags |= 2;
      }
      return flags;
    }
    prune() {
      this.prunes++;
      const CAP = 4096, histogram = new Float64Array(CAP + 1), target = this.limit * 0.8, d = this.data, capacity = this.capacity;
      for (let i = 0; i < capacity; i++) { const b = i << 3; if (d[b] !== 0 || d[b + 1] !== 0) histogram[Math.min(CAP, d[b + 2])]++; }
      let above = 0, threshold = CAP + 1;
      for (let t = CAP; t >= 2; t--) { if (above + histogram[t] > target) break; above += histogram[t]; threshold = t; }
      this.threshold = Math.max(2, threshold);
      // оставшиеся — по порядку мест и обратно в том же порядке (таблица та же, что прежде)
      let n = 0;
      for (let i = 0; i < capacity; i++) { const b = i << 3; if ((d[b] !== 0 || d[b + 1] !== 0) && d[b + 2] >= this.threshold) n++; }
      const kept = new Uint32Array(n * 8);
      for (let i = 0, k = 0; i < capacity; i++) {
        const b = i << 3;
        if ((d[b] === 0 && d[b + 1] === 0) || d[b + 2] < this.threshold) continue;
        kept.set(d.subarray(b, b + 8), k << 3);
        k++;
      }
      this.forgotten += this.used - n;
      d.fill(0);
      this.used = 0;
      for (let k = 0; k < n; k++) {
        const from = k << 3, key = kept[from + 1] * 4294967296 + kept[from];
        let i = Math.floor(key / 2097152) & this.mask;
        while (d[i << 3] !== 0 || d[(i << 3) + 1] !== 0) i = (i + 1) & this.mask;
        d.set(kept.subarray(from, from + 8), i << 3);
        this.used++;
      }
    }
    get bytes() { return this.data.byteLength; }
  }
  // Иерархия — у кодировщика «детекторы», у слоёв от ширины 5 (отвечающих), если не выключена (options.hierarchy === false).
  // У кодировщика «стороны» — у каждого слоя-цепочки (ширины от 2).
  const hierarchyOn = (options, r) => options.hierarchy !== false && ((options.coder === 'detectors' && r >= 2) || options.coder === 'sides');
  // Принудительной резки нет (автор: «убери принудительную резку» — длинный кусок нового текста расклеится сам, когда у его
  // узлов появятся другие продолжения): отпечаток куска — по всем буквам, для показа помнятся первые UNIT_MAX букв.
  const UNIT_MAX = 48;
  const UNIT_EXAMPLES = 20000;  // сколько кусков слоя помнить буквами (для показа)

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
  // У кодировщика «детекторы» узел слоя 1 — буква и её левая соседка (а не одна буква): его таблица — как у слоя 3
  // (замер 2026-12-06 на 2ch: таблица 2^16 переполнялась и забывала постоянно, порог 42; автор: «сделать сейчас»).
  const edgeBits = (r, scale, coder) => (r === 0 && coder !== 'detectors' ? 16 : r <= 1 ? 20 + scale : 22 + scale);
  const nodeBits = (r, scale, coder) => (r === 0 && coder !== 'detectors' ? 12 : r <= 1 ? 19 + scale : 21 + scale);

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
  // Слои графа по ширинам настройки. Окна и «детекторы» — радиусы r (ширина 2r + 1: чётные ширины — до нечётной). «Стороны»
  // (автор 2026-12-06: «слои располагай как надо») — ширины как есть: r = (w − 1) / 2, у чётных дробный (ширина 2r + 1 = w
  // везде, где она считается); слой ширины 1 — только основание вложения, своей цепочки у него нет (автор: «первый слой
  // убери, если он не нужен вообще»: при ширине 1 окна R(p) и L(p + 1) — одна и та же пара букв).
  function sidesWidths(options) {
    const all = [...new Set(options.widths.map(Number).filter((w) => w >= 1))].sort((a, b) => a - b);
    return {all, skip: all.filter((w) => w < 2).length};
  }
  function layerRadii(options) {
    if (options.coder === 'sides') { const {all, skip} = sidesWidths(options); return all.slice(skip).map((w) => (w - 1) / 2); }
    return [...new Set(options.widths.map((w) => Math.floor(w / 2)))].sort((a, b) => a - b);
  }

  // Цена таблиц слоя для раздачи по потокам (самая дорогая — потоку, у которого пока меньше всего). «Стороны» — по замеру
  // 2026-12-06 (мкс на букву у потока одного слоя, сверх общего счёта узлов): узкий слой дороже всех — куски там по
  // букве, и на этажи иерархии идёт по два куска на букву (ширина 2 — 4.3, 3 — 3.0, 7 — 1.8, 13 — 1.3, 512 — 1.7).
  function layerCost(options, radii, id) {
    const j = Math.floor(id / 2), r = radii[j];
    if (options.coder === 'sides') return id % 2 ? 0.5 : 1.2 + 3 / Math.max(1, 2 * r);
    return (r === 0 ? 0.2 : r === 1 ? 0.6 : 1 + (id % 2 ? 0 : 0.3)) + 0.15 * j;
  }

  function create(options, owned = null) {
    const radii = layerRadii(options);
    const scale = options.tables;
    const random = seeded(20261206), table = () => Uint32Array.from({length: 256}, () => random());
    const mine = (id) => !owned || owned.includes(id);
    const g = {
      options, radii, rmax: radii[radii.length - 1], owned,
      edges: radii.map((r, j) => (mine(2 * j) ? edgeTable(options, r, edgeBits(r, scale, options.coder)) : null)),
      sieve: radii.map((r, j) => (mine(2 * j) ? sieveFor(options, r) : null)),
      nodes: radii.map((r, j) => (mine(2 * j + 1) && hasNodes(options) ? new CountTable(nodeBits(r, scale, options.coder)) : null)),
      leftA: table(), leftB: table(), rightA: table(), rightB: table(), selfA: table(), selfB: table(),
      number: new Map(), alphabet: [], other: 0,
      symbols: 0, trained: 0, held: 0, chunks: 0, busy: 0,
      tail: new Uint8Array(0), source: null, decoder: null,
      probes: [], probeRandom: seeded(777), quality: null, sinceQuality: 0,
    };
    // Кодировщик «детекторы» (options.coder === 'detectors'; data/text/graph/experiment-windows.md, План V4): у буквы на
    // каждом слое три детектора; буква окна приходит в узел со своего самого узкого слоя — код пары «буква, слой входа»:
    // левый детектор (detL) и известная у курсора часть центрального (detM). Без настройки — прежние окна, бит в бит.
    // Слои вложения: границы левого детектора (окно [p − boundL, p]) и левой половины центрального ([p − boundM, p]); у
    // «сторон» к ним — слой ширины 1 (основание, skip) впереди слоёв-цепочек.
    if (options.coder === 'sides') {
      const {all, skip} = sidesWidths(options);
      Object.assign(g, {boundL: all, boundM: all.map((w) => Math.floor(w / 2)), skip});
    } else Object.assign(g, {boundL: radii.map((r) => 2 * r + 1), boundM: radii.slice(), skip: 0});
    if (options.coder === 'detectors' || options.coder === 'sides') {
      const sides = options.coder === 'sides';
      const n = 256 * g.boundL.length, more = () => Uint32Array.from({length: n}, () => random());
      Object.assign(g, {detLA: more(), detLB: more(), detMA: more(), detMB: more()});
      if (sides) Object.assign(g, {detRA: more(), detRB: more()});
      // иерархия (уровень 3): развилки узлов мест и куски — у того потока, что ведёт связи слоя; у «сторон» — связи узлов
      // L, M, R через буквы (forks — буква p − 1 → R(p), forkL — L(p) → буква p + 1, forkM — L(p) → M(p) → R(p))
      const hier = (r, j) => mine(2 * j) && hierarchyOn(options, r);
      g.forks = radii.map((r, j) => (hier(r, j) ? new ForkTable(17 + Math.min(5, scale || 0), options.fill) : null));
      if (sides) {
        g.forkL = radii.map((r, j) => (hier(r, j) ? new ForkTable(17 + Math.min(5, scale || 0), options.fill) : null));
        g.forkM = radii.map((r, j) => (hier(r, j) ? new ForkTable(17 + Math.min(5, scale || 0), options.fill, true) : null));
      }
      g.units = radii.map((r, j) => (hier(r, j) ? new CountTable(17 + Math.min(5, scale || 0), options.fill) : null));
      g.unitExamples = radii.map(() => new Map());
      g.unitStats = radii.map(() => ({closed: 0, letters: 0}));
      g.unitState = null;
      // этап 2 иерархии («стороны»): этажи над кусками — у каждого слоя свои (floorsOf)
      const floors = sides ? floorsOf(options) : 0;
      if (floors) {
        const bits = 15 + Math.min(4, scale || 0), each = (j, make) => (hier(radii[j], j) ? Array.from({length: floors}, make) : null);
        g.floorFwd = radii.map((r, j) => each(j, () => new ForkTable(bits, options.fill, true)));
        g.floorBwd = radii.map((r, j) => each(j, () => new ForkTable(bits, options.fill, true)));
        g.floorUnits = radii.map((r, j) => each(j, () => new CountTable(bits, options.fill)));
        g.floorExamples = radii.map((r, j) => each(j, () => new Map()));
        g.floorStats = radii.map((r, j) => each(j, () => ({closed: 0, letters: 0, parts: 0, tokens: 0})));
      }
    }
    return g;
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
  // Кодировщик «детекторы»: узлы слоёв у буквы p текста X (автор 2026-12-06: «левый и другие узлы делай по слоям, от
  // широкого и уже»). Левый детектор слоя j — окно [p − w, p] (w = 2r + 1, соседнее окно плюс сама буква), центральный —
  // [p − r, p + r]; у курсора правее p ничего нет, поэтому в узел идут левый детектор и левая половина центрального.
  // Буква окна приходит со своего самого узкого слоя (повтор — один раз); узел слоя j — все буквы, вошедшие на слоях 0 … j
  // (узкие — чувствительность к малым изменениям, широкие — дальний порядок). Слой — только с полным левым окном.
  // Уровни графа (автор 2026-12-06): 0 — по узлу на букву, его связь с узлом кода имеет силу — на скольких слоях буква вошла
  // в окно (автор: «вместо узла буквы на каждый слой — сила связи»); здесь это код пары «буква, слой входа» (detL / detM), то
  // же самое по смыслу; 1 — узлы кода по слоям (узкий вложен в широкий); 2 — узел графа на букве, у него связи на следующую
  // букву со счётом.
  function detectorState(g) {
    if (g.det) return g.det;
    const bL = g.boundL, bM = g.boundM, L = bL.length, far = bL[L - 1], farM = bM[L - 1];
    const enterL = new Int8Array(far + 1).fill(-1), enterM = new Int8Array(farM + 1).fill(-1);
    for (let d = 0; d <= far; d++) for (let j = 0; j < L; j++) if (bL[j] >= d) { enterL[d] = j; break; }
    for (let d = 0; d <= farM; d++) for (let j = 0; j < L; j++) if (bM[j] >= d) { enterM[d] = j; break; }
    g.det = {enterL, enterM, far, farM, seenL: new Uint32Array(256), seenM: new Uint32Array(256), stamp: 0,
      addLA: new Uint32Array(L), addLB: new Uint32Array(L), addMA: new Uint32Array(L), addMB: new Uint32Array(L)};
    return g.det;
  }
  // Узлы слоёв 0 … layers − 1 у буквы p: (a, b) в outA / outB; возвращает, сколько слоёв посчитано.
  // У «сторон» это узел угадывания G — то, что у курсора известно: левый детектор и левая половина центрального; слои
  // вложения k, слой-цепочка j = k − skip.
  function detectorNodes(g, X, p, layers, outA, outB) {
    const det = detectorState(g), {enterL, enterM, far, farM, seenL, seenM, addLA, addLB, addMA, addMB} = det, L = g.boundL.length, skip = g.skip;
    det.stamp = (det.stamp + 1) >>> 0;
    if (det.stamp === 0) { seenL.fill(0); seenM.fill(0); det.stamp = 1; }
    const stamp = det.stamp;
    addLA.fill(0); addLB.fill(0); addMA.fill(0); addMB.fill(0);
    for (let d = 0; d <= far && p - d >= 0; d++) {
      const s = X[p - d];
      if (seenL[s] !== stamp) { seenL[s] = stamp; const j = enterL[d]; addLA[j] ^= g.detLA[s * L + j]; addLB[j] ^= g.detLB[s * L + j]; }
    }
    for (let d = 0; d <= farM && p - d >= 0; d++) {
      const s = X[p - d];
      if (seenM[s] !== stamp) { seenM[s] = stamp; const j = enterM[d]; addMA[j] ^= g.detMA[s * L + j]; addMB[j] ^= g.detMB[s * L + j]; }
    }
    const sides = g.options.coder === 'sides';
    let a = 0x9e3779b9, b = 0x85ebca6b, la = 0, lb = 0, ma = 0, mb = 0, n = 0;
    for (let k = 0; k < skip + layers && k < L; k++) {
      if (p < g.boundL[k]) break;
      la ^= addLA[k]; lb ^= addLB[k]; ma ^= addMA[k]; mb ^= addMB[k];
      if (sides) { a = sideHash(la ^ ma, k, 0x27d4eb2d); b = sideHash(lb ^ mb, k, 0x165667b1); } else {
        a = fmix(a ^ fmix(((la ^ ma) + Math.imul(k + 1, 0x27d4eb2d)) >>> 0));
        b = fmix((b + fmix((lb ^ mb) ^ Math.imul(k, 0x165667b1))) >>> 0);
      }
      if (k >= skip) { outA[k - skip] = a; outB[k - skip] = b; n++; }
    }
    return n;
  }
  // Кусок слоя (уровень 3): отпечаток букв по порядку (две полосы) и сами буквы (для показа).
  const freshUnit = () => ({a: 0x811c9dc5, b: 0x01000193, length: 0, letters: new Uint8Array(UNIT_MAX), prev: -1});  // prev — узел места буквой раньше
  // Кусок кончился: его сила +1 (таблица кусков слоя), буквы частых — в примеры; растёт новый.
  function closeUnit(g, j, unit) {
    let key = unit.a * 2097152 + (unit.b & 0x1fffff);
    if (key === 0) key = 1;
    const table = g.units[j], examples = g.unitExamples[j], stats = g.unitStats[j];
    table.add(key, unit.a);
    stats.closed++; stats.letters += unit.length;
    if (!examples.has(key) && table.get(key, unit.a) >= 2) {
      if (examples.size >= UNIT_EXAMPLES && stats.closed - (stats.cleaned || 0) > 1e6) {  // место — частым (не чаще раза на миллион кусков)
        stats.cleaned = stats.closed;
        for (const [k, ex] of examples) if (table.get(k, ex.hash) < 3) examples.delete(k);
      }
      if (examples.size < UNIT_EXAMPLES) examples.set(key, {hash: unit.a, letters: unit.letters.slice(0, Math.min(unit.length, UNIT_MAX)), length: unit.length});
    }
    unit.a = 0x811c9dc5; unit.b = 0x01000193; unit.length = 0;  // буфер букв — тот же
  }
  // Этап 2 иерархии (автор 2026-12-06: «2 этап делай»; дальний порядок — связями между кусками, а не широкими окнами;
  // «объединение символов в кусок тоже происходит по местам: левое верхнее с левым верхним и т. д.»). Кусок слоя — узел
  // со своими местами: его левый узел — левые узлы его букв этого слоя по порядку (прошлое перед куском и сам кусок),
  // правый — их правые узлы (кусок и будущее после него). Куски связываются, как буквы: левый узел куска u → следующий
  // кусок v (что прошлое берёт из опыта как следующий кусок), прошлый кусок u → правый узел v (что было перед этим
  // будущим), со счётом. Где опыт однозначен — куски склеиваются в составной (этаж 1; его места — места частей по
  // порядку), из составных так же — этаж 2, и так до floorsOf этажей. Граница между u и v — у левого узла u разные
  // следующие (развилка) или в правый узел v приходят разные прошлые (слияние; главный — реже 90 %). Уровень составного:
  // наибольший у частей (не ниже 3), +1, если в нём не меньше 2 частей уровня 3 и выше; из одной части — это та же часть
  // (идёт этажом выше как есть). Кусок из одной буквы — уровень 0, из нескольких — 3.
  const floorsOf = (options) => (options.coder === 'sides' && options.hierarchy !== false ? (options.floors ?? 4) : 0);
  const FLOOR_EXAMPLES = 5000;  // составных на этаж слоя помнится буквами (для показа)
  const PART_MAX = 16;  // границ частей в составном — для показа
  const PLACE = [0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c];  // начала мест: левый (две полосы), правый (две полосы)
  // место куска: узлы частей по порядку
  const joinPlace = (h, part, k) => fmix((h ^ part) + Math.imul(k + 1, 0x27d4eb2d));
  const freshComposite = () => ({a: 0x811c9dc5, b: 0x01000193, la: PLACE[0], lb: PLACE[1], ra: PLACE[2], rb: PLACE[3], parts: 0, length: 0, levelMax: 0,
    strong: 0, first: null, letters: new Uint8Array(UNIT_MAX), shown: 0, bounds: new Uint8Array(PART_MAX), prevHash: -1, prevLA: 0, prevLB: 0});
  // кусок (или составное этажа ниже) пришёл на этаж f слоя j: token = {key, hash, level, la, lb, ra, rb}, буквы — для показа
  function feedFloor(g, st, j, f, token, letters, shown, length) {
    const comp = st.floors[j][f];
    if (comp.prevHash >= 0) {
      // левый узел прошлого куска → этот кусок; прошлый кусок → правый узел этого
      const fork = g.floorFwd[j][f].see(nodeKey(comp.prevLA, comp.prevLB), comp.prevLA, token.hash, -1) & 1;
      const join = g.floorBwd[j][f].see(nodeKey(token.ra, token.rb), token.ra, comp.prevHash, -1) & 1;
      if ((fork || join) && comp.parts) closeComposite(g, st, j, f, comp);
    }
    comp.prevHash = token.hash; comp.prevLA = token.la; comp.prevLB = token.lb;
    if (comp.parts === 0) comp.first = token;
    if (comp.parts < PART_MAX) comp.bounds[comp.parts] = comp.shown;
    const k = comp.parts;
    comp.a = joinPlace(comp.a, token.hash, k); comp.b = fmix((comp.b + Math.imul((token.key % 2097152) + 1, 0x9e3779b1)) ^ k);
    comp.la = joinPlace(comp.la, token.la, k); comp.lb = joinPlace(comp.lb, token.lb, k);
    comp.ra = joinPlace(comp.ra, token.ra, k); comp.rb = joinPlace(comp.rb, token.rb, k);
    comp.parts++; comp.length += length;
    if (token.level > comp.levelMax) comp.levelMax = token.level;
    if (token.level >= 3) comp.strong++;
    for (let i = 0; i < shown && comp.shown < UNIT_MAX; i++) comp.letters[comp.shown++] = letters[i];
  }
  function closeComposite(g, st, j, f, comp) {
    const single = comp.parts === 1, stats = g.floorStats[j][f];
    let token = comp.first;
    stats.tokens++;
    if (!single) {
      const level = Math.max(3, comp.levelMax) + (comp.strong >= 2 ? 1 : 0);
      let key = comp.a * 2097152 + (comp.b & 0x1fffff);
      if (key === 0) key = 1;
      token = {key, hash: comp.a, level, la: comp.la, lb: comp.lb, ra: comp.ra, rb: comp.rb};
      const table = g.floorUnits[j][f], examples = g.floorExamples[j][f];
      table.add(key, comp.a);
      stats.closed++; stats.letters += comp.length; stats.parts += comp.parts;
      if (!examples.has(key) && table.get(key, comp.a) >= 2) {
        if (examples.size >= FLOOR_EXAMPLES && stats.closed - (stats.cleaned || 0) > 1e6) {
          stats.cleaned = stats.closed;
          for (const [k, ex] of examples) if (table.get(k, ex.hash) < 3) examples.delete(k);
        }
        if (examples.size < FLOOR_EXAMPLES) {
          examples.set(key, {hash: comp.a, letters: comp.letters.slice(0, comp.shown), length: comp.length, level, bounds: comp.bounds.slice(0, Math.min(comp.parts, PART_MAX))});
        }
      }
    }
    if (f + 1 < g.floorFwd[j].length) feedFloor(g, st, j, f + 1, token, comp.letters, comp.shown, comp.length);
    comp.a = 0x811c9dc5; comp.b = 0x01000193; comp.la = PLACE[0]; comp.lb = PLACE[1]; comp.ra = PLACE[2]; comp.rb = PLACE[3];
    comp.parts = 0; comp.length = 0; comp.levelMax = 0; comp.strong = 0; comp.shown = 0; comp.first = null;
  }
  // Кусок из одной буквы на этажи не идёт (автор 2026-12-07: «удешеви этажи»; на узких слоях куски почти все по букве,
  // и этажи отнимали половину времени потока): он — граница этажей; составные всех этажей перед ним закрываются, связь
  // через него не пишется (текст составного — сплошной). options.floorSingles — как раньше (одиночные — на этажи).
  function breakFloors(g, st, j) {
    const floors = st.floors[j];
    for (let f = 0; f < floors.length; f++) {
      if (floors[f].parts) closeComposite(g, st, j, f, floors[f]);
      floors[f].prevHash = -1;
    }
  }
  // кусок слоя кончился: «стороны» — сначала на этаж 1 (буквы куска ещё в буфере), потом в таблицу кусков
  function closePiece(g, st, j, unit) {
    if (g.floorFwd && g.floorFwd[j] && unit.length < 2 && !g.options.floorSingles) {
      breakFloors(g, st, j);
      unit.la = PLACE[0]; unit.lb = PLACE[1]; unit.ra = PLACE[2]; unit.rb = PLACE[3];
    } else if (g.floorFwd && g.floorFwd[j]) {
      let key = unit.a * 2097152 + (unit.b & 0x1fffff);
      if (key === 0) key = 1;
      const token = {key, hash: unit.a, level: unit.length >= 2 ? 3 : 0, la: unit.la, lb: unit.lb, ra: unit.ra, rb: unit.rb};
      feedFloor(g, st, j, 0, token, unit.letters, Math.min(unit.length, UNIT_MAX), unit.length);
      unit.la = PLACE[0]; unit.lb = PLACE[1]; unit.ra = PLACE[2]; unit.rb = PLACE[3];
    }
    closeUnit(g, j, unit);
  }

  // Сводка иерархии своих слоёв (для статистики) и самые сильные куски (для показа).
  function hierarchyStats(g) {
    if (!g.forks) return [];
    const more = (j) => (g.forkL && g.forkL[j] ? g.forkL[j].bytes : 0) + (g.forkM && g.forkM[j] ? g.forkM[j].bytes : 0) +  // «стороны»: узлы L и M
      (g.floorFwd && g.floorFwd[j] ? g.floorFwd[j].concat(g.floorBwd[j], g.floorUnits[j]).reduce((sum, t) => sum + t.bytes, 0) : 0);  // и этажи
    return g.forks.map((forks, j) => (forks ? {j, closed: g.unitStats[j].closed, letters: g.unitStats[j].letters, units: g.units[j].used, forkNodes: forks.used,
      bytes: forks.bytes + g.units[j].bytes + more(j),
      floors: g.floorStats && g.floorStats[j] ? g.floorStats[j].map((x, f) => Object.assign({f, kinds: g.floorUnits[j][f].used}, x)) : null} : null)).filter(Boolean);
  }
  function topUnits(g, top = 15) {
    if (!g.forks) return [];
    return g.forks.map((forks, j) => {
      if (!forks) return null;
      const list = [];
      for (const [key, ex] of g.unitExamples[j]) { const count = g.units[j].get(key, ex.hash); if (count >= 2) list.push({letters: Array.from(ex.letters), length: ex.length, count}); }
      list.sort((x, y) => y.count - x.count);
      // этажи: сильнейшие составные и высшие по уровню
      const floors = g.floorExamples && g.floorExamples[j] ? g.floorExamples[j].map((examples, f) => {
        const all = [];
        for (const [key, ex] of examples) {
          const count = g.floorUnits[j][f].get(key, ex.hash);
          if (count >= 2) all.push({letters: Array.from(ex.letters), length: ex.length, count, level: ex.level, bounds: Array.from(ex.bounds)});
        }
        all.sort((x, y) => y.count - x.count);
        const high = all.slice().sort((x, y) => y.level - x.level || y.count - x.count);
        return {f, top: all.slice(0, top), high: high.slice(0, top)};
      }) : null;
      // сильнейшие вообще (одиночные буквы — самые частые) и сильнейшие от 3 букв (в них видна иерархия)
      return {j, top: list.slice(0, top), long: list.filter((u) => u.length >= 3).slice(0, top), floors};
    }).filter(Boolean);
  }

  // Уровни абстракции кусков (автор 2026-12-06: «хочу видеть появление новых уровней иерархии — когда из 2 разных
  // склеенных появится 1 новый склеенный, более высокий уровень абстракции»; «и уменьшаться они тоже могут при
  // разрезании»). По сильнейшим кускам слоёв (layers: [{width, top: [{text, count}]}], слои от узкого к широкому): кусок
  // из букв — уровень 3 (одна буква — 0); кусок более широкого слоя, совпавший с куском слоя поуже, — того же уровня;
  // иначе он делится на куски слоя поуже (меньше всего частей): уровень — наибольший у частей (не ниже 3), и +1, если в
  // нём не меньше 2 частей уровня 3 и выше (из двух склеенных — новый склеенный). Кусок разрезали — уровень падает.
  function hierarchyLevels(layers) {
    const sorted = layers.slice().sort((x, y) => x.width - y.width), unique = new Map();
    const perLayer = [];
    let below = null;
    for (const layer of sorted) {
      const here = new Map(), counts = {};
      for (const unit of layer.top) {
        const text = unit.text, letters = Array.from(text);
        let level = 3, parts = null;
        if (text.endsWith('…')) level = 3;  // длиннее показа — частей не видно
        else if (letters.length < 2) level = 0;
        else if (below && below.has(text)) ({level, parts} = below.get(text));  // тот же кусок, что у слоя поуже
        else if (below) {
          // разбиение на куски слоя поуже с наименьшим числом частей
          const n = letters.length, best = new Array(n + 1).fill(Infinity), from = new Array(n + 1).fill(-1);
          best[0] = 0;
          for (let end = 1; end <= n; end++) for (let start = Math.max(0, end - 48); start < end; start++) {
            if (best[start] + 1 >= best[end]) continue;
            if (below.has(letters.slice(start, end).join(''))) { best[end] = best[start] + 1; from[end] = start; }
          }
          if (best[n] < Infinity && best[n] >= 2) {
            parts = [];
            for (let end = n; end > 0; end = from[end]) parts.unshift(letters.slice(from[end], end).join(''));
            const levels = parts.map((part) => below.get(part).level), strong = levels.filter((l) => l >= 3).length;
            level = Math.max(3, ...levels) + (strong >= 2 ? 1 : 0);
          }
        }
        here.set(text, {level, count: unit.count, parts});
        if (level >= 3) {
          counts[level] = (counts[level] || 0) + 1;
          const old = unique.get(text);
          if (!old || old.level < level || (old.level === level && old.count < unit.count)) unique.set(text, {text, level, count: unit.count, width: layer.width, parts});
        }
      }
      perLayer.push({width: layer.width, levels: counts});
      below = here;
    }
    // этап 2: составные этажей — уровень посчитан при склейке (наибольший у частей, +1 из двух склеенных)
    for (const layer of sorted) for (const floor of layer.floors || []) for (const unit of (floor.top || []).concat(floor.high || [])) {
      if (!(unit.level >= 3)) continue;
      const old = unique.get(unit.text);
      if (!old || old.level < unit.level || (old.level === unit.level && old.count < unit.count)) {
        unique.set(unit.text, {text: unit.text, level: unit.level, count: unit.count, width: layer.width, floor: floor.floor, parts: unit.parts});
      }
    }
    const levels = {};
    let maxLevel = 0;
    for (const unit of unique.values()) { levels[unit.level] = (levels[unit.level] || 0) + 1; maxLevel = Math.max(maxLevel, unit.level); }
    const examples = [...unique.values()].filter((u) => u.level >= 4).sort((x, y) => y.level - x.level || y.count - x.count);
    return {levels, maxLevel, perLayer, examples};
  }

  // Узлы слоёв подряд по тексту — сдвигом окна, а не пересчётом (автор 2026-12-06: слои до 513 — «сначала ускорить»): у
  // буквы — где она была в последний раз и в каком слое она сейчас (слой входа левого детектора и левой половины
  // центрального). Шаг на букву: буквы, вышедшие за границу своего слоя (по одной на слой — та, что стояла ровно на
  // границе и с тех пор не встречалась), переходят в следующий слой или уходят из окна; новая буква — в слой 0. Узлы — те
  // же, что у detectorNodes, бит в бит.
  function detectorStream(g, X) {
    const L = g.radii.length, bL = g.radii.map((r) => 2 * r + 1), bM = g.radii.slice();
    const last = new Float64Array(256).fill(-Infinity), inL = new Int8Array(256).fill(-1), inM = new Int8Array(256).fill(-1);
    const LA = new Uint32Array(L), LB = new Uint32Array(L), MA = new Uint32Array(L), MB = new Uint32Array(L);
    const {detLA, detLB, detMA, detMB} = g;
    const moveL = (s, to) => {
      const from = inL[s];
      if (from >= 0) { LA[from] ^= detLA[s * L + from]; LB[from] ^= detLB[s * L + from]; }
      if (to >= 0 && to < L) { LA[to] ^= detLA[s * L + to]; LB[to] ^= detLB[s * L + to]; inL[s] = to; } else inL[s] = -1;
    };
    const moveM = (s, to) => {
      const from = inM[s];
      if (from >= 0) { MA[from] ^= detMA[s * L + from]; MB[from] ^= detMB[s * L + from]; }
      if (to >= 0 && to < L) { MA[to] ^= detMA[s * L + to]; MB[to] ^= detMB[s * L + to]; inM[s] = to; } else inM[s] = -1;
    };
    // шаг к букве p (по порядку с 0); outA / outB — узлы слоёв, возвращает их число
    return (p, layers, outA, outB) => {
      for (let j = 0; j < L; j++) {  // вышли за границу слоя j: стояли на расстоянии bL[j] (bM[j]), теперь дальше
        let at = p - bL[j] - 1;
        if (at >= 0 && last[X[at]] === at) moveL(X[at], j + 1);
        at = p - bM[j] - 1;
        if (at >= 0 && last[X[at]] === at) moveM(X[at], j + 1);
      }
      const s = X[p];
      moveL(s, 0); moveM(s, 0); last[s] = p;
      let a = 0x9e3779b9, b = 0x85ebca6b, la = 0, lb = 0, ma = 0, mb = 0, n = 0;
      for (let j = 0; j < layers; j++) {
        if (p < bL[j]) break;
        la ^= LA[j]; lb ^= LB[j]; ma ^= MA[j]; mb ^= MB[j];
        a = fmix(a ^ fmix(((la ^ ma) + Math.imul(j + 1, 0x27d4eb2d)) >>> 0));
        b = fmix((b + fmix((lb ^ mb) ^ Math.imul(j, 0x165667b1))) >>> 0);
        outA[j] = a; outB[j] = b; n++;
      }
      return n;
    };
  }

  // Обучение с кодировщиком «детекторы»: узлы — detectorNodes, связи и таблицы — как у train.
  function trainDetectors(g, symbols) {
    const text = new Uint8Array(g.tail.length + symbols.length);
    text.set(g.tail); text.set(symbols, g.tail.length);
    const {edges, nodes, radii} = g;
    const L = g.owned ? (g.owned.length ? Math.floor(Math.max(...g.owned) / 2) + 1 : 0) : radii.length, from = Math.max(0, g.tail.length - 1);
    const hits = new Float64Array(radii.length), places = new Float64Array(radii.length), newEdges = new Float64Array(radii.length), newNodes = new Float64Array(radii.length);
    const outA = new Uint32Array(radii.length), outB = new Uint32Array(radii.length);
    // иерархия: у каждого слоя — кусок, который сейчас растёт (у источника свой; новый источник — куски заново)
    const forks = g.forks || [], hier = forks.some(Boolean);
    if (hier && (!g.unitState || g.tail.length === 0)) g.unitState = radii.map(() => freshUnit());
    // узлы — сдвигом окна от начала куска (хвост прошлого — не длиннее самого широкого окна); g.options.slowDetectors —
    // пересчёт на каждой букве (для сверки)
    const step = g.options.slowDetectors ? null : detectorStream(g, text);
    if (step) for (let p = 0; p < from; p++) step(p, 0, outA, outB);
    for (let p = from; p + 1 < text.length; p++) {
      const next = text[p + 1], n = step ? step(p, L, outA, outB) : detectorNodes(g, text, p, L, outA, outB);
      if (hier) {
        // буква p — в растущий кусок; узел места — развилка (или кусок слишком длинный) — кусок кончается здесь
        // в обе стороны: слияние назад (разные прошлые сошлись в этот узел) — кусок кончается перед буквой p, развилка
        // вперёд — после неё
        const letter = text[p];
        for (let j = 0; j < L; j++) {
          if (!forks[j]) continue;
          const unit = g.unitState[j];
          let flags = 0;
          if (j < n) {
            let key = outA[j] * 2097152 + (outB[j] & 0x1fffff);
            if (key === 0) key = 1;
            flags = forks[j].see(key, outA[j], next, unit.prev);
            unit.prev = outA[j];
          } else unit.prev = -1;
          if ((flags & 2) && unit.length) closeUnit(g, j, unit);
          unit.a = fmix((unit.a ^ letter) + Math.imul(unit.length + 1, 0x27d4eb2d));
          unit.b = fmix((unit.b + Math.imul(letter + 1, 0x9e3779b1)) ^ unit.length);
          if (unit.length < UNIT_MAX) unit.letters[unit.length] = letter;  // для показа — первые UNIT_MAX букв
          unit.length++;
          if (flags & 1) closeUnit(g, j, unit);
        }
      }
      for (let j = 0; j < n; j++) {
        const a = outA[j], b = outB[j];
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
            if (!edges[j].bump(key, ea)) {
              const slot = (ea ^ Math.imul(eb, 0x9e3779b1)) & (sieve.length - 1), mark = (eb >>> 16) | 1;
              if (sieve[slot] === mark) { edges[j].insert(key, ea, 2); sieve[slot] = 0; newEdges[j]++; } else sieve[slot] = mark;
            }
          } else newEdges[j] += edges[j].add(key, ea);
        }
      }
    }
    g.tail = text.slice(Math.max(0, text.length - 2 * g.rmax - 2));  // левому окну самого широкого слоя нужно 2r + 2 буквы
    g.trained += symbols.length;
    return {hits, places, newEdges, newNodes};
  }

  // Кодировщик «стороны» (автор 2026-12-06: «не сводить уровень 0 в уровень 1 … вместо одного узла-кода символа у нас
  // всегда 3 × кол-во слоёв»; «левый текущего связывается с правым предыдущего, правый текущего — с левым следующего»;
  // «связь внутри буквы обеспечивается средними детекторами»). У буквы p на каждом слое ширины w три узла: левый L —
  // окно [p − w, p], центральный M — [p − a, p + b] (a = ⌊w / 2⌋, b = w − 1 − a: у чётных центр сдвинут влево), правый
  // R — [p, p + w]. Буква окна приходит со своего самого узкого слоя (повтор — один раз), узкий слой вложен в широкий.
  // Цепочка слоя: … → L(p) → M(p) → R(p) → L(p + 1) → … Узла места (уровень 2) нет. Угадывание у курсора: известны L и
  // левая половина M — узел G (как у «детекторов») со связью на следующую букву.
  // Узлы подряд по тексту X — сдвигом окон: у буквы — её слой в каждом окне; левые окна — по прошлому месту буквы,
  // правые — по следующему (nxt / prv — следующее и прошлое место той же буквы в X). step(p, layers, out) — с p = 0 по
  // порядку; out — {gA, gB, lA, lB, mA, mB, rA, rB} по слоям-цепочкам; возвращает число слоёв с полным левым окном.
  function sidesStream(g, X) {
    const W = g.boundL, K = W.length, skip = g.skip, aM = g.boundM, bMR = W.map((w, k) => w - 1 - aM[k]), len = X.length;
    const Wmax = W[K - 1], bMRmax = Math.max(0, ...bMR);
    const nxt = new Int32Array(len), prv = new Int32Array(len), at = new Int32Array(256).fill(-1);
    for (let q = 0; q < len; q++) { prv[q] = at[X[q]]; at[X[q]] = q; }
    at.fill(0x7fffffff);
    for (let q = len - 1; q >= 0; q--) { nxt[q] = at[X[q]]; at[X[q]] = q; }
    const enterR = new Int8Array(Wmax + 1).fill(-1), enterMR = new Int8Array(bMRmax + 1).fill(-1);
    for (let d = 0; d <= Wmax; d++) for (let k = 0; k < K; k++) if (W[k] >= d) { enterR[d] = k; break; }
    for (let d = 1; d <= bMRmax; d++) for (let k = 0; k < K; k++) if (bMR[k] >= d) { enterMR[d] = k; break; }
    const boundsR = [...new Set(W)].sort((x, y) => x - y), boundsMR = [...new Set(bMR)].filter((b) => b >= 1).sort((x, y) => x - y);
    const last = new Float64Array(256).fill(-Infinity);
    const inL = new Int8Array(256).fill(-1), inML = new Int8Array(256).fill(-1), inMR = new Int8Array(256).fill(-1), inM = new Int8Array(256).fill(-1), inR = new Int8Array(256).fill(-1);
    const LA = new Uint32Array(K), LB = new Uint32Array(K), MLA = new Uint32Array(K), MLB = new Uint32Array(K);
    const MA = new Uint32Array(K), MB = new Uint32Array(K), RA = new Uint32Array(K), RB = new Uint32Array(K);
    const {detLA, detLB, detMA, detMB, detRA, detRB} = g;
    // буква s переходит в слой to (−1 — вне окна) у своей стороны; код слоя — XOR кодов пар «буква, слой»
    const setL = (s, to) => {
      const from = inL[s];
      if (from === to) return;
      if (from >= 0) { LA[from] ^= detLA[s * K + from]; LB[from] ^= detLB[s * K + from]; }
      if (to >= 0) { LA[to] ^= detLA[s * K + to]; LB[to] ^= detLB[s * K + to]; }
      inL[s] = to;
    };
    const setR = (s, to) => {
      const from = inR[s];
      if (from === to) return;
      if (from >= 0) { RA[from] ^= detRA[s * K + from]; RB[from] ^= detRB[s * K + from]; }
      if (to >= 0) { RA[to] ^= detRA[s * K + to]; RB[to] ^= detRB[s * K + to]; }
      inR[s] = to;
    };
    // центральный: слой буквы — самый узкий из слоёв её левой и правой половин
    const fixM = (s) => {
      const a = inML[s], b = inMR[s], to = a < 0 ? b : b < 0 ? a : Math.min(a, b), from = inM[s];
      if (from === to) return;
      if (from >= 0) { MA[from] ^= detMA[s * K + from]; MB[from] ^= detMB[s * K + from]; }
      if (to >= 0) { MA[to] ^= detMA[s * K + to]; MB[to] ^= detMB[s * K + to]; }
      inM[s] = to;
    };
    const setML = (s, to) => {
      const from = inML[s];
      if (from === to) return;
      if (from >= 0) { MLA[from] ^= detMA[s * K + from]; MLB[from] ^= detMB[s * K + from]; }
      if (to >= 0) { MLA[to] ^= detMA[s * K + to]; MLB[to] ^= detMB[s * K + to]; }
      inML[s] = to;
      fixM(s);
    };
    const setMR = (s, to) => { if (inMR[s] !== to) { inMR[s] = to; fixM(s); } };
    let started = false;
    return (p, layers, out, want = null) => {
      if (!started) {
        // начало текста (p = 0): в правых окнах — первые места букв
        started = true;
        for (let q = 0; q <= Wmax && q < len; q++) if (prv[q] < 0) setR(X[q], enterR[q]);
        for (let q = 1; q <= bMRmax && q < len; q++) if (prv[q] <= 0) setMR(X[q], enterMR[q]);
      } else {
        // правые окна: буква p − 1 ушла из правого окна на своё следующее место; буквы на границах слоёв подошли ближе
        const gone = X[p - 1], d = nxt[p - 1] - p;
        setR(gone, d <= Wmax ? enterR[d] : -1);
        for (let i = 0; i < boundsR.length; i++) { const q = p + boundsR[i]; if (q < len && prv[q] < p) setR(X[q], enterR[boundsR[i]]); }
        const here = X[p], e = nxt[p] - p;
        setMR(here, e <= bMRmax ? enterMR[e] : -1);
        for (let i = 0; i < boundsMR.length; i++) { const q = p + boundsMR[i]; if (q < len && prv[q] <= p) setMR(X[q], enterMR[boundsMR[i]]); }
      }
      // левые окна: вышли за границу слоя k (стояли на расстоянии W[k] / aM[k], теперь дальше)
      for (let k = 0; k < K; k++) {
        let q = p - W[k] - 1;
        if (q >= 0 && last[X[q]] === q) setL(X[q], k + 1 < K ? k + 1 : -1);
        q = p - aM[k] - 1;
        if (q >= 0 && last[X[q]] === q) setML(X[q], k + 1 < K ? k + 1 : -1);
      }
      const s = X[p];
      setL(s, 0); setML(s, 0); last[s] = p;
      // вложение: узел слоя k — все буквы, вошедшие на слоях 0 … k (код слоя k — XOR кодов пар «буква, слой входа» по
      // слоям 0 … k, он уже различает вложенные окна); отпечаток — только у нужных слоёв (want[j]; null — у всех)
      let la = 0, lb = 0, mla = 0, mlb = 0, ma = 0, mb = 0, ra = 0, rb = 0, n = 0;
      for (let k = 0; k < skip + layers && k < K; k++) {
        if (p < W[k]) break;
        la ^= LA[k]; lb ^= LB[k]; mla ^= MLA[k]; mlb ^= MLB[k]; ma ^= MA[k]; mb ^= MB[k]; ra ^= RA[k]; rb ^= RB[k];
        if (k < skip) continue;
        const j = k - skip;
        n++;
        if (want && !want[j]) continue;
        out.gA[j] = sideHash(la ^ mla, k, 0x27d4eb2d); out.gB[j] = sideHash(lb ^ mlb, k, 0x165667b1);
        out.lA[j] = sideHash(la, k, 0x2545f491); out.lB[j] = sideHash(lb, k, 0x6c8e9cf5);
        out.mA[j] = sideHash(ma, k, 0x5bd1e995); out.mB[j] = sideHash(mb, k, 0x7feb352d);
        out.rA[j] = sideHash(ra, k, 0x846ca68b); out.rB[j] = sideHash(rb, k, 0x1b873593);
      }
      return n;
    };
  }
  // отпечаток узла «сторон»: код вложенного окна, слой и сторона (соль)
  const sideHash = (code, k, salt) => fmix((code + Math.imul(k + 1, salt)) >>> 0);
  const sidesOut = (L) => ({gA: new Uint32Array(L), gB: new Uint32Array(L), lA: new Uint32Array(L), lB: new Uint32Array(L),
    mA: new Uint32Array(L), mB: new Uint32Array(L), rA: new Uint32Array(L), rB: new Uint32Array(L)});
  const nodeKey = (a, b) => { const key = a * 2097152 + (b & 0x1fffff); return key === 0 ? 1 : key; };
  // Состояние источника: сколько букв в конце хвоста ещё не пройдено (правому окну нужно w букв вперёд) и растущие куски.
  const sidesState = (g) => ({pending: 0, units: g.radii.map(() => Object.assign(freshUnit(), {la: PLACE[0], lb: PLACE[1], ra: PLACE[2], rb: PLACE[3]})),
    floors: g.floorFwd ? g.radii.map((r, j) => (g.floorFwd[j] ? g.floorFwd[j].map(() => freshComposite()) : null)) : null});

  // Обучение «сторон»: связь угадывания G(p) → буква p + 1 (таблица связей слоя, как у «детекторов»). Цепочка слоя идёт
  // через уровень 0 (автор 2026-12-06: окна R(p − 1) и L(p) пересекаются только в буквах — «надо приходить к 0 уровню
  // через предыдущие узлы первого уровня, чтобы брать из памяти и соответственно редуцировать до новых иерархий»):
  // … → R(p − 1) → буква p → L(p) → M(p) → R(p) → буква p + 1 → … Со счётом (ForkTable — главное продолжение и главный
  // предшественник узла): L(p) → буква p + 1 — что прошлое берёт из памяти как следующую букву; буква p − 1 → R(p) —
  // какая буква была перед этим будущим; L(p) → M(p) → R(p) — внутри буквы. Граница куска перед буквой p — где память
  // неоднозначна: у L(p − 1) разные следующие буквы (развилка) или в R(p) приходят разные прошлые (слияние); где
  // однозначна — цепочка схлопывается в кусок (уровень 3). Буква проходится, когда её правое окно полно; последние w
  // букв куска ждут следующего куска того же источника.
  function trainSides(g, symbols) {
    const text = new Uint8Array(g.tail.length + symbols.length);
    text.set(g.tail); text.set(symbols, g.tail.length);
    const {edges, nodes, radii} = g, Wmax = g.boundL[g.boundL.length - 1];
    const L = g.owned ? (g.owned.length ? Math.floor(Math.max(...g.owned) / 2) + 1 : 0) : radii.length;
    const hits = new Float64Array(radii.length), places = new Float64Array(radii.length), newEdges = new Float64Array(radii.length), newNodes = new Float64Array(radii.length);
    if (!g.unitState || g.tail.length === 0) g.unitState = sidesState(g);
    const st = g.unitState, from = Math.max(0, g.tail.length - st.pending), end = text.length - Wmax;
    const forks = g.forks || [], forkL = g.forkL || [], forkM = g.forkM || [], hier = forks.some(Boolean);
    const out = sidesOut(radii.length), step = sidesStream(g, text), want = Uint8Array.from(radii, (r, j) => (edges[j] || nodes[j] || forks[j] ? 1 : 0));
    for (let p = 0; p < from; p++) step(p, 0, out);
    for (let p = from; p < end; p++) {
      const next = text[p + 1], n = step(p, L, out, want);
      if (hier) {
        const letter = text[p], before = p > 0 ? text[p - 1] : -1;
        for (let j = 0; j < L; j++) {
          if (!forks[j]) continue;
          const unit = st.units[j];
          let flagsL = 0, flagsR = 0;
          if (j < n) {
            const la = out.lA[j], ma = out.mA[j], ra = out.rA[j];
            // буква p − 1 → R(p): из памяти — какая буква была перед этим будущим; разные — слияние (кусок начинается перед p)
            flagsR = forks[j].see(nodeKey(ra, out.rB[j]), ra, next, before);
            // внутри буквы: L(p) → M(p) → R(p)
            forkM[j].see(nodeKey(ma, out.mB[j]), ma, ra, la);
            // L(p) → буква p + 1: из памяти — какая буква дальше; разные — развилка (кусок кончается после p)
            flagsL = forkL[j].see(nodeKey(la, out.lB[j]), la, next, letter);
          }
          if ((flagsR & 2) && unit.length) closePiece(g, st, j, unit);
          if (st.floors && j < n) {  // места куска: узлы его букв этого слоя по порядку
            unit.la = joinPlace(unit.la, out.lA[j], unit.length); unit.lb = joinPlace(unit.lb, out.lB[j], unit.length);
            unit.ra = joinPlace(unit.ra, out.rA[j], unit.length); unit.rb = joinPlace(unit.rb, out.rB[j], unit.length);
          }
          unit.a = fmix((unit.a ^ letter) + Math.imul(unit.length + 1, 0x27d4eb2d));
          unit.b = fmix((unit.b + Math.imul(letter + 1, 0x9e3779b1)) ^ unit.length);
          if (unit.length < UNIT_MAX) unit.letters[unit.length] = letter;
          unit.length++;
          if (flagsL & 1) closePiece(g, st, j, unit);
        }
      }
      for (let j = 0; j < n; j++) {
        if (!want[j]) continue;
        const a = out.gA[j], b = out.gB[j];
        if (nodes[j]) {
          const freshNode = nodes[j].add(nodeKey(a, b), a);
          newNodes[j] += freshNode; hits[j] += 1 - freshNode; places[j]++;
        }
        if (edges[j]) {
          const ea = fmix(a ^ fmix(next + 4096 + (j << 9))), eb = fmix((b + Math.imul(next + 1, 0x9e3779b1)) >>> 0);
          const key = nodeKey(ea, eb), sieve = g.sieve[j];
          if (sieve) {
            if (!edges[j].bump(key, ea)) {
              const slot = (ea ^ Math.imul(eb, 0x9e3779b1)) & (sieve.length - 1), mark = (eb >>> 16) | 1;
              if (sieve[slot] === mark) { edges[j].insert(key, ea, 2); sieve[slot] = 0; newEdges[j]++; } else sieve[slot] = mark;
            }
          } else newEdges[j] += edges[j].add(key, ea);
        }
      }
    }
    // хвост: непройденные буквы и левое окно перед ними
    const first = Math.max(from, end);
    g.tail = text.slice(Math.max(0, Math.min(first - Wmax - 1, text.length - 2 * Wmax - 1)));
    st.pending = text.length - first;
    g.trained += symbols.length;
    return {hits, places, newEdges, newNodes};
  }

  function train(g, symbols) {
    if (g.options.coder === 'sides') return trainSides(g, symbols);
    if (g.options.coder === 'detectors') return trainDetectors(g, symbols);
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
    if (g.options.coder === 'detectors' || g.options.coder === 'sides') {  // у «сторон» — узлы угадывания G
      const outA = new Uint32Array(g.radii.length), outB = new Uint32Array(g.radii.length);
      const n = detectorNodes(g, t, t.length - 1, g.radii.length, outA, outB), list = [];
      for (let j = 0; j < n; j++) list.push([outA[j], outB[j]]);
      return list;
    }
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

  return {OTHER, now, seeded, layerRadii, layerCost, sidesStream, sidesOut, CountTable, PackedTable, ForkTable, restoreTable, emptyPart, hasNodes, sieveFor, create, encode, train, feed, sample, fixedProbes, documentMatch, matchStats, recall, RECALL_BACK, nodesAt, see, needKnown, measure, stats, save, load, loadParts, codeClean, meta, saveParts, readFile, MAGIC, edgeCounts, tableStats, edgeBits, nodeBits, hierarchyStats, topUnits, hierarchyLevels};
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
  // Копия на диске (автор 2026-12-07 после аварийной перезагрузки: «сделай чтобы писался сразу на диск»; сервис графа,
  // --autosave): поток пишет каждую свою таблицу как есть — связи, узлы, развилки и куски иерархии, этажи — прямо из
  // памяти, без копий; при подъёме (--resume) читает их обратно в такие же таблицы: граф продолжается с того же места
  // бит в бит (кроме сита — оно пустое, и хвостов окон источников — окна начинаются заново). Только в Node.
  function allTables() {
    const list = [], push = (name, table) => { if (table) list.push([name, table]); };
    g.radii.forEach((r, j) => {
      push(`edges-${j}`, g.edges[j]); push(`nodes-${j}`, g.nodes[j]);
      if (g.forks) { push(`forks-${j}`, g.forks[j]); push(`units-${j}`, g.units[j]); }
      if (g.forkL) { push(`forkL-${j}`, g.forkL[j]); push(`forkM-${j}`, g.forkM[j]); }
      if (g.floorFwd && g.floorFwd[j]) g.floorFwd[j].forEach((t, f) => { push(`floorFwd-${j}-${f}`, t); push(`floorBwd-${j}-${f}`, g.floorBwd[j][f]); push(`floorUnits-${j}-${f}`, g.floorUnits[j][f]); });
    });
    return list;
  }
  const arraysOf = (table) => (table instanceof E.ForkTable ? {data: table.data} : table instanceof E.PackedTable ? {hi: table.hi, lo: table.lo, counts: table.counts} : {keys: table.keys, counts: table.counts});
  const GB = 1 << 30;
  function writeArray(fs, file, array) {
    const bytes = new Uint8Array(array.buffer, array.byteOffset, array.byteLength), fd = fs.openSync(file, 'w');
    try { for (let at = 0; at < bytes.length;) at += fs.writeSync(fd, bytes, at, Math.min(GB, bytes.length - at)); } finally { fs.closeSync(fd); }
  }
  function readArray(fs, file, array) {
    const bytes = new Uint8Array(array.buffer, array.byteOffset, array.byteLength), fd = fs.openSync(file, 'r');
    try {
      for (let at = 0; at < bytes.length;) {
        const n = fs.readSync(fd, bytes, at, Math.min(GB, bytes.length - at), at);
        if (n <= 0) throw new Error(`файл короче таблицы: ${file}`);
        at += n;
      }
    } finally { fs.closeSync(fd); }
  }
  const examplesOut = (map) => [...map].map(([key, ex]) => [key, ex.hash, ex.length, ex.level === undefined ? -1 : ex.level, Array.from(ex.letters), ex.bounds ? Array.from(ex.bounds) : null]);
  const examplesIn = (list) => new Map(list.map(([key, hash, length, level, letters, bounds]) => [key, Object.assign({hash, length, letters: Uint8Array.from(letters)},
    level >= 0 ? {level} : {}, bounds ? {bounds: Uint8Array.from(bounds)} : {})]));
  function snapshotWrite(dir) {
    const fs = require('fs'), path = require('path'), tablesMeta = [];
    for (const [name, table] of allTables()) {
      const arrays = arraysOf(table);
      for (const [part, array] of Object.entries(arrays)) writeArray(fs, path.join(dir, `${name}-${part}.bin`), array);
      tablesMeta.push({name, cls: table instanceof E.ForkTable ? 'fork' : table instanceof E.PackedTable ? 'packed' : 'count', bits: table.bits, wide: Boolean(table.wide),
        used: table.used, limit: table.limit, threshold: table.threshold, prunes: table.prunes, forgotten: table.forgotten, parts: Object.keys(arrays)});
    }
    const hier = g.forks ? {unitStats: g.unitStats, unitExamples: g.unitExamples.map(examplesOut),
      floorStats: g.floorStats || null, floorExamples: g.floorExamples ? g.floorExamples.map((floors) => (floors ? floors.map(examplesOut) : null)) : null} : null;
    return {owned: g.owned, tables: tablesMeta, hier};
  }
  function snapshotRead(dir, meta) {
    const fs = require('fs'), path = require('path');
    for (const t of meta.tables) {
      const table = t.cls === 'fork' ? new E.ForkTable(t.bits, g.options.fill, t.wide) : t.cls === 'packed' ? new E.PackedTable(t.bits, g.options.fill) : new E.CountTable(t.bits, g.options.fill);
      const arrays = arraysOf(table);
      for (const part of t.parts) readArray(fs, path.join(dir, `${t.name}-${part}.bin`), arrays[part]);
      Object.assign(table, {used: t.used, limit: t.limit, threshold: t.threshold, prunes: t.prunes, forgotten: t.forgotten});
      const [kind, j, f] = t.name.split('-'), layer = Number(j);
      if (f !== undefined) { if (!g[kind][layer]) g[kind][layer] = []; g[kind][layer][Number(f)] = table; } else g[kind][layer] = table;
      if (kind === 'edges') g.sieve[layer] = E.sieveFor(g.options, g.radii[layer]);  // сито — пустое
    }
    if (meta.hier) {
      g.unitStats = meta.hier.unitStats; g.unitExamples = meta.hier.unitExamples.map(examplesIn);
      if (meta.hier.floorStats) g.floorStats = meta.hier.floorStats;
      if (meta.hier.floorExamples) g.floorExamples = meta.hier.floorExamples.map((floors) => (floors ? floors.map(examplesIn) : null));
    }
    tails.clear();  // окна источников — заново
  }
  self.onmessage = (event) => {
    const message = event.data;
    try {
      if (message.type === 'snapshotWrite') {
        self.postMessage({type: 'snapshotWritten', id: message.id, meta: snapshotWrite(message.dir)});
      } else if (message.type === 'snapshotRead') {
        snapshotRead(message.dir, message.meta);
        self.postMessage({type: 'ok', id: message.id, tables: tables(), hier: E.hierarchyStats(g)});
      } else if (message.type === 'init') {
        // empty — таблицы придут из файла графа (restore): пустые заранее не выделяются
        g = E.create(message.options, message.empty ? [] : message.owned);
        g.owned = message.owned;
        self.postMessage({type: 'ok', id: message.id, tables: message.empty ? [] : tables()});
      } else if (message.type === 'train') {
        // хвост окон и растущие куски иерархии — у каждого источника свои
        const saved = message.reset ? null : tails.get(message.source);
        g.tail = saved ? saved.tail : new Uint8Array(0);
        g.unitState = saved ? saved.units : null;
        const result = E.train(g, new Uint8Array(message.buffer));
        tails.set(message.source, {tail: g.tail, units: g.unitState});
        self.postMessage({type: 'trained', id: message.id, hits: result.hits, places: result.places, newEdges: result.newEdges, newNodes: result.newNodes, tables: tables(),
          hier: E.hierarchyStats(g)});
      } else if (message.type === 'hier') {
        self.postMessage({type: 'hier', id: message.id, layers: E.topUnits(g, message.top || 15), stats: E.hierarchyStats(g)});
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
  let hierState = new Map();  // слой → сводка иерархии (куски, развилки) из ответов дочерних
  let groupsNow = null;  // какие таблицы у какого потока (для копии на диске)
  const waiting = new Map();
  let asked = 0;
  const encode = (text, grow) => E.encode(g, split(clean(text)), grow);
  const ask = (n, message, transfer) => new Promise((resolve, reject) => {
    const id = ++asked;
    waiting.set(id, {resolve, reject});
    subs[n].postMessage(Object.assign({id}, message), transfer || []);
  });
  const remember = (reply) => {
    for (const t of reply.tables || []) tableState.set(`${t.j}:${t.kind}`, t);
    for (const h of reply.hier || []) hierState.set(h.j, h);
    return reply;
  };

  // Дочерние потоки: таблицы по ним жадно по цене (размер таблицы и цепочка слоёв поуже).
  async function spawn(options, count, empty) {
    for (const sub of subs) sub.terminate();
    subs = []; tableState = new Map(); hierState = new Map(); chain = Promise.resolve(); resetNext = new Map(); decoders = new Map();
    const radii = E.layerRadii(options), L = radii.length;
    count = Math.max(1, Math.min(E.hasNodes(options) ? 2 * L : L, count));  // потоков не больше, чем таблиц
    const cost = (id) => E.layerCost(options, radii, id);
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
    groupsNow = groups;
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
      // все слои — сразу (автор 2026-12-07: «делай»): по одному слой ждал, пока его поток доучит текущий кусок, — замер
      // отложенного шёл 36–48 с и останавливал заливку; ответ тот же — самый широкий слой со связью не реже minCount
      const layersAsked = [];
      for (let j = g.radii.length - 1; j >= 0; j--) {
        const need = [];
        active.forEach((s, k) => { if (nodes[k].length > j) need.push(k); });
        if (need.length) layersAsked.push({j, need, all: counts(j, need.map((k) => nodes[k][j]))});
      }
      for (const layer of layersAsked) layer.all = await layer.all;
      for (const {j, need, all} of layersAsked) {  // от широкого к узкому
        need.forEach((k, n) => {
          if (chosen[k] >= 0) return;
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
    // сколько букв накрывает окно слоя j у курсора (от узкого к широкому)
    const spans = g.radii.map((r) => (g.options.coder === 'detectors' || g.options.coder === 'sides' ? 2 * r + 2 : 2 * r + 1));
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
      // окно должно накрыть x: контекст — самое широкое окно слоя, что помещается в S (от x); оно короче S — связь
      // «окно → следующая буква S», равно S — все продолжения S. Сколько букв накрывает окно слоя у курсора: у окон —
      // 2r + 1 (длина S нечётная — всё S, иначе S без последней, как прежде), у «детекторов» и «сторон» — 2r + 2 (левый
      // детектор [p − w, p]; автор 2026-12-07: «почини левую сторону» — у «сторон» нет связей слоя ширины 1)
      const span = (L) => { let m = 0; for (const width of spans) if (width <= L) m = width; return m; };
      // у «детекторов» и «сторон» окно — набор букв: x, которая уже есть в окне ближе к слову, узел не меняет — опыт о ней
      // молчит (иначе у «том» слева «т», «о», «м» с одним и тем же счётом); такие x не показываются
      const setCoded = g.options.coder === 'detectors' || g.options.coder === 'sides';
      const probes = probe.filter((q) => span(q.S.length) > 0 && !(setCoded && q.S.slice(1, span(q.S.length)).includes(q.s)));
      const got = await nextMany(probes.map((q) => q.S.slice(0, span(q.S.length))), true), groups = new Map();
      probes.forEach((q, i) => {
        const m = span(q.S.length), {c, w} = got[i], n = m < q.S.length ? c[q.S[m]] : c.reduce((x, v) => x + (v >= MIN ? v : 0), 0);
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
      // порядок: связи вперёд из окон двух самых узких слоёв, что начинаются на x («x → сосед» и «x сосед → следующий» у
      // окон 1 и 3; у «сторон» — окна слоёв 3 и 5: 4 и 6 букв)
      const ctxs = [], owner = [];
      cands.forEach((q, i) => { for (const m of spans.slice(0, 2)) if (m < q.S.length) { ctxs.push(q.S.slice(0, m)); owner.push([i, q.S[m]]); } });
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
    // все слои — сразу (как в seeMany)
    const asked = [];
    for (let j = 0; j < L; j++) {
      const idx = [];
      probes.forEach((probe, k) => { if (nodes[k].length > j) idx.push(k); });
      if (idx.length) asked.push({j, idx, all: counts(j, idx.map((k) => nodes[k][j]))});
    }
    for (const {j, idx, all: pending} of asked) {
      const all = await pending;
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
      const hier = hierState.get(j);
      return {width: 2 * r + 1, nodes: nodes.used || 0, edges: edges.kept || 0, table: edges.used || 0, threshold: edges.threshold || 1,
        prunes: edges.prunes || 0, forgotten: edges.forgotten || 0, newEdges: last ? last.newEdges[j] : 0, newNodes: last ? last.newNodes[j] : 0,
        hit: last && last.places[j] ? 100 * last.hits[j] / last.places[j] : null,
        // иерархия (уровень 3): сколько кусков прошло, средняя длина, разных кусков в таблице, узлов с известным продолжением
        units: hier ? {closed: hier.closed, length: hier.closed ? hier.letters / hier.closed : 0, kinds: hier.units, forkNodes: hier.forkNodes} : null};
    });
    const edges = layers.reduce((sum, layer) => sum + layer.edges, 0);
    let tableBytes = 0;
    for (const t of tableState.values()) tableBytes += t.bytes || 0;
    for (const h of hierState.values()) tableBytes += h.bytes || 0;
    return {symbols: g.symbols, trained: g.trained, held: g.held, chunks: g.chunks, alphabet: g.alphabet.length, other: g.other,
      busy: g.busy, speed: g.busy ? g.trained / (g.busy / 1000) : 0, bytes: edges * 10, tableBytes, probes: g.probes.length, quality: g.quality, fixed: g.fixedQuality || null, layers,
      workers: subs.length};
  }

  self.onmessage = async (event) => {
    const message = event.data;
    try {
      if (message.type === 'init') {
        subSource = message.subSource;
        // Новый граф — с кодировщиком «стороны» по умолчанию (автор 2026-12-06); «детекторы» — coder: 'detectors', прежние
        // окна — coder: 'windows'. Загруженный граф (load) — с тем кодировщиком, что в его файле (нет поля — прежние окна).
        const options = message.options.coder ? message.options : Object.assign({}, message.options, {coder: 'sides'});
        g = E.create(options, []);
        g.owned = null;
        await spawn(options, message.workers || 4, false);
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
      } else if (message.type === 'hier') {
        // иерархия (уровень 3): по слоям — сколько кусков, средняя длина и самые сильные куски буквами
        const replies = await Promise.all(subs.map((_, n) => ask(n, {type: 'hier', top: message.top || 15})));
        const letter = (s) => (s === E.OTHER ? '¤' : g.alphabet[s]);
        const layers = [];
        for (const reply of replies) for (const layer of reply.layers) {
          const h = (reply.stats || []).find((x) => x.j === layer.j) || {};
          const text = (u) => u.letters.map(letter).join('') + (u.length > u.letters.length ? '…' : '');
          // составное этажа: текст, уровень и части (по границам частей)
          const composite = (u) => ({text: text(u), count: u.count, level: u.level,
            parts: u.bounds.map((at, k) => u.letters.slice(at, k + 1 < u.bounds.length ? u.bounds[k + 1] : u.letters.length).map(letter).join(''))});
          layers.push({width: 2 * g.radii[layer.j] + 1, closed: h.closed || 0, length: h.closed ? h.letters / h.closed : 0, kinds: h.units || 0, forkNodes: h.forkNodes || 0,
            top: layer.top.map((u) => ({text: text(u), count: u.count})),
            long: (layer.long || []).map((u) => ({text: text(u), count: u.count})),
            floors: layer.floors ? layer.floors.map((fl) => {
              const st = (h.floors || [])[fl.f] || {};
              return {floor: fl.f + 1, closed: st.closed || 0, length: st.closed ? st.letters / st.closed : 0, parts: st.closed ? st.parts / st.closed : 0,
                tokens: st.tokens || 0, kinds: st.kinds || 0, top: fl.top.map(composite), high: fl.high.map(composite)};
            }) : null});
        }
        layers.sort((x, y) => x.width - y.width);
        self.postMessage({type: 'hier', id: message.id, layers, symbols: g.symbols});
      } else if (message.type === 'snapshot') {
        // копия на диске: куски, ушедшие дочерним, доучены; каждый поток пишет свои таблицы в dir
        if (message.sources) g.sources = message.sources;
        if (message.chars) g.charsRead = message.chars;
        await chain;
        const replies = await Promise.all(subs.map((_, n) => ask(n, {type: 'snapshotWrite', dir: message.dir})));
        const head = Object.assign(E.meta(g), {groups: groupsNow, probes: g.probes, quality: g.quality, fixedQuality: g.fixedQuality || null,
          sinceQuality: g.sinceQuality, sinceFixed: g.sinceFixed || 0});
        self.postMessage({type: 'snapshotted', id: message.id, head, subs: replies.map((reply) => reply.meta), stats: stats(null)});
      } else if (message.type === 'restore') {
        // подъём с копии: та же раздача таблиц по потокам (то же число потоков), каждый читает свои таблицы
        subSource = message.subSource;
        const head = message.head;
        g = E.create(head.options, []);
        g.owned = null;
        g.alphabet = head.alphabet;
        g.number = new Map(head.alphabet.map((s, n) => [s, n]));
        Object.assign(g, {other: head.other, symbols: head.symbols, trained: head.trained, held: head.held, chunks: head.chunks, busy: head.busy,
          sources: head.sources || {}, charsRead: head.charsRead || {}, probes: head.probes || [], quality: head.quality || null, fixedQuality: head.fixedQuality || null,
          sinceQuality: head.sinceQuality || 0, sinceFixed: head.sinceFixed || 0});
        const groups = await spawn(g.options, message.workers || 4, true);
        if (JSON.stringify(groups) !== JSON.stringify(head.groups)) throw new Error('таблицы по потокам разданы не так, как в копии: другое число потоков?');
        await Promise.all(groups.map((ids, n) => ask(n, {type: 'snapshotRead', dir: message.dir, meta: message.subs[n]}).then(remember)));
        self.postMessage({type: 'restored', id: message.id, options: g.options, sources: g.sources, chars: g.charsRead, stats: stats(null)});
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
