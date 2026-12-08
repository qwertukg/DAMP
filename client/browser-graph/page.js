// Страница «граф откликов: рост в реальном времени» (client/browser-graph; автор 2026-12-06: «делай в браузере с
// графиками, сначала в копии» → «перенеси в ветку»). Нормализация текста — общий движок ../browser/engine.js. Текст читается кусками по 1 МБ (файлы с диска или по ссылке) и отдаётся потоку счёта
// (graph_core.js); после каждого куска — плитки, четыре графика и таблица слоёв. Файлы можно добавлять в любой момент:
// граф доливается без пересчёта старого.
(() => {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const CHUNK = 1 << 20;
  const DEFAULT_LINK = 'https://gist.githubusercontent.com/romaklimenko/c95f3a864828f7f034b7a33d1676e420/raw/55f9027799b5b3c67e2f7cb3d6a7154f707ff08a/warandpeace.txt';
  // Цвета слоёв: красный — узкий, фиолетовый — широкий, по радуге (правило проекта); ступени подобраны так, чтобы
  // проходить проверку различимости на тёмном фоне (в том числе при нарушениях цветового зрения).
  const LAYER_COLOURS = ['#c04442', '#b88b00', '#007b2a', '#0092df', '#8854bb'];
  const layerColour = (n, count) => (count === LAYER_COLOURS.length ? LAYER_COLOURS[n] : `hsl(${(count > 1 ? 271 * n / (count - 1) : 0).toFixed(0)},70%,50%)`);
  const QUALITY_COLOURS = ['#0092df', '#8854bb', '#b88b00'];
  const number = (value) => Math.round(value).toLocaleString('ru');
  const compact = (value) => (value >= 1e9 ? `${(value / 1e9).toFixed(value >= 1e10 ? 0 : 1)} млрд` : value >= 1e6 ? `${(value / 1e6).toFixed(value >= 1e7 ? 0 : 1)} млн` : value >= 1e3 ? `${(value / 1e3).toFixed(value >= 1e4 ? 0 : 1)} тыс.` : `${Math.round(value)}`);
  const element = (tag, className, text) => { const e = document.createElement(tag); if (className) e.className = className; if (text !== undefined) e.textContent = text; return e; };

  // ------------------------------------------------------------------ журнал
  // Журнал наблюдения (автор 2026-12-06: «добавь в логи всё, что тебе нужно в реальном времени, чтобы следить за
  // ситуацией и видеть всё, что я вижу и делаю»). Страница, открытая через сервер (tools/text/graph_server.py), шлёт
  // события на /api/log, сервер дописывает их в data/text/graph/log/journal.jsonl: открытие и настройки, нажатия и правки
  // полей, статусы, очередь (добавлен, читается, готово, ошибка, снят), сводка графа (не реже раза в 5 с и после каждой
  // проверки — с разбором по слоям), ответы поля «проверить», «Под завязку», сохранение и загрузка, вкладка на заднем
  // плане, ошибки страницы. Со страницы, открытой с диска, журнала нет.
  const journal = (() => {
    const on = location.protocol.startsWith('http');
    let pending = [], timer = 0;
    const flush = (beacon) => {
      timer = 0;
      if (!pending.length) return;
      const body = JSON.stringify(pending);
      pending = [];
      if (beacon && navigator.sendBeacon) navigator.sendBeacon('/api/log', new Blob([body], {type: 'application/json'}));
      else fetch('/api/log', {method: 'POST', headers: {'Content-Type': 'application/json'}, body}).catch(() => {});
    };
    window.addEventListener('pagehide', () => { if (on) { pending.push({k: 'close', at: Date.now()}); flush(true); } });
    return (kind, data = {}) => {
      if (!on) return;
      pending.push(Object.assign({k: kind, at: Date.now()}, data));
      if (!timer) timer = setTimeout(flush, 1000);
    };
  })();
  journal('open', {url: location.href, cores: navigator.hardwareConcurrency, memoryGB: navigator.deviceMemory, agent: navigator.userAgent,
    visible: document.visibilityState, screen: `${innerWidth}×${innerHeight}`});
  document.addEventListener('visibilitychange', () => journal('visibility', {state: document.visibilityState}));
  window.addEventListener('error', (event) => journal('error', {message: String(event.message), where: `${event.filename}:${event.lineno}`}));
  window.addEventListener('unhandledrejection', (event) => journal('error', {message: String(event.reason && event.reason.stack ? event.reason.stack : event.reason)}));
  // Нажатия и правки полей — всё, что делает автор на странице.
  document.addEventListener('click', (event) => {
    const target = event.target.closest('button, a, summary, label');
    if (target && (target.id || target.textContent.trim())) journal('click', {id: target.id || undefined, text: target.textContent.trim().slice(0, 80)});
  }, true);
  document.addEventListener('change', (event) => {
    const target = event.target;
    if (target.id === 'probe') return;  // поле «проверить» — своим событием
    journal('change', {id: target.id, value: target.type === 'file' ? [...target.files].map((file) => `${file.name} (${file.size} байт)`).join(', ') : target.value});
  }, true);

  // ------------------------------------------------------------------ поток счёта
  // Главный поток счёта (нормализация, проверочное, раздача) и дочерние (таблицы) — из текста ядра; дочерних — по числу
  // ядер минус два (на этом компьютере 10), таблицы связей и узлов делятся между ними.
  const source = DampText.source().replace('self.DampText.serve(self);', '') + `\n${graphEngine.toString()}\n(${graphWorkerMain.toString()})(self);\n`;
  const subSource = `${graphEngine.toString()}\n(${graphSubMain.toString()})(self);\n`;
  const WORKERS = Math.max(1, (navigator.hardwareConcurrency || 4) - 2);
  const worker = new Worker(URL.createObjectURL(new Blob([source], {type: 'text/javascript'})));
  const waiting = new Map();
  let sent = 0;
  const call = (message, transfer = []) => new Promise((resolve, reject) => {
    const id = ++sent;
    waiting.set(id, {resolve, reject});
    worker.postMessage(Object.assign({id}, message), transfer);
  });
  worker.onmessage = (event) => {
    const message = event.data, asked = waiting.get(message.id);
    if (!asked) return;
    waiting.delete(message.id);
    if (message.type === 'failed') asked.reject(new Error(message.error)); else asked.resolve(message);
  };

  // ------------------------------------------------------------------ графики
  // Линейный график на canvas: линии 2 px, сетка в одну линию, точка на конце с кольцом цвета фона, подсказка при
  // наведении (ближайшая точка по x: значения всех рядов). Подписи — цветом текста, цвет ряда — только у линии.
  class LineChart {
    constructor(canvas, series, options = {}) {
      this.canvas = canvas;
      this.tip = canvas.parentElement.querySelector('.tip');
      this.series = series;
      this.options = options;
      this.xs = [];
      this.ys = series.map(() => []);
      this.hover = -1;
      this.pending = false;
      canvas.addEventListener('mousemove', (event) => this.pointer(event));
      canvas.addEventListener('mouseleave', () => { this.hover = -1; this.tip.style.display = 'none'; this.draw(); });
      new ResizeObserver(() => this.draw()).observe(canvas);
    }
    push(x, values) {
      this.xs.push(x);
      values.forEach((value, n) => this.ys[n].push(value));
      if (this.xs.length > 1600) {  // прореживание: каждая вторая точка, последняя остаётся
        const keep = (list) => list.filter((_, k) => k % 2 === 0 || k === list.length - 1);
        this.xs = keep(this.xs); this.ys = this.ys.map(keep);
      }
      this.draw();
    }
    clear() { this.xs = []; this.ys = this.series.map(() => []); this.draw(); }
    draw() {
      if (this.pending) return;
      this.pending = true;
      requestAnimationFrame(() => { this.pending = false; this.render(); });
    }
    frame() {
      const width = this.canvas.clientWidth, height = this.canvas.clientHeight;
      return {width, height, left: 56, right: 18, top: 10, bottom: 24};
    }
    scale() {
      const f = this.frame(), xMax = Math.max(1, this.xs.length ? this.xs[this.xs.length - 1] : 1);
      let yMax = this.options.yMax || 0;
      if (!this.options.yMax) for (const list of this.ys) for (const value of list) if (value !== null && value > yMax) yMax = value;
      const step = niceStep((yMax || 1) / 4);
      yMax = Math.max(step, Math.ceil((yMax || 1) / step) * step);
      const x = (value) => f.left + (f.width - f.left - f.right) * value / xMax;
      const y = (value) => f.top + (f.height - f.top - f.bottom) * (1 - value / yMax);
      return {f, xMax, yMax, step, x, y};
    }
    render() {
      const canvas = this.canvas, ratio = window.devicePixelRatio || 1, {f, xMax, yMax, step, x, y} = this.scale();
      if (canvas.width !== Math.round(f.width * ratio) || canvas.height !== Math.round(f.height * ratio)) { canvas.width = Math.round(f.width * ratio); canvas.height = Math.round(f.height * ratio); }
      const ctx = canvas.getContext('2d');
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
      ctx.clearRect(0, 0, f.width, f.height);
      const style = getComputedStyle(document.documentElement), grid = style.getPropertyValue('--grid').trim(), muted = style.getPropertyValue('--muted').trim(), surface = style.getPropertyValue('--card').trim();
      ctx.font = '11px "Segoe UI", Arial, sans-serif';
      ctx.lineWidth = 1;
      ctx.strokeStyle = grid; ctx.fillStyle = muted; ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
      for (let value = 0; value <= yMax + 1e-9; value += step) {
        const py = Math.round(y(value)) + 0.5;
        ctx.beginPath(); ctx.moveTo(f.left, py); ctx.lineTo(f.width - f.right, py); ctx.stroke();
        ctx.fillText(this.options.format ? this.options.format(value) : compact(value), f.left - 6, py);
      }
      ctx.textAlign = 'center'; ctx.textBaseline = 'top';
      const xStep = niceStep(xMax / 5);
      for (let value = 0; value <= xMax + 1e-9; value += xStep) ctx.fillText(value ? compact(value) : '0', Math.min(f.width - f.right - 12, x(value)), f.height - f.bottom + 6);
      if (!this.xs.length) { ctx.textAlign = 'left'; ctx.fillText('данных пока нет', f.left + 8, f.top + 8); return; }
      this.series.forEach((series, n) => {
        const list = this.ys[n];
        ctx.strokeStyle = series.color; ctx.lineWidth = 2; ctx.lineJoin = 'round'; ctx.lineCap = 'round';
        ctx.beginPath();
        let open = false;
        list.forEach((value, k) => {
          if (value === null) { open = false; return; }
          if (!open) { ctx.moveTo(x(this.xs[k]), y(value)); open = true; } else ctx.lineTo(x(this.xs[k]), y(value));
        });
        ctx.stroke();
        for (let k = list.length - 1; k >= 0; k--) if (list[k] !== null) { dot(ctx, x(this.xs[k]), y(list[k]), series.color, surface); break; }
      });
      if (this.hover >= 0 && this.hover < this.xs.length) {
        const px = Math.round(x(this.xs[this.hover])) + 0.5;
        ctx.strokeStyle = muted; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(px, f.top); ctx.lineTo(px, f.height - f.bottom); ctx.stroke();
        this.series.forEach((series, n) => { const value = this.ys[n][this.hover]; if (value !== null && value !== undefined) dot(ctx, x(this.xs[this.hover]), y(value), series.color, surface); });
      }
    }
    pointer(event) {
      if (!this.xs.length) return;
      const rect = this.canvas.getBoundingClientRect(), {x} = this.scale(), mx = event.clientX - rect.left;
      let best = 0;
      this.xs.forEach((value, k) => { if (Math.abs(x(value) - mx) < Math.abs(x(this.xs[best]) - mx)) best = k; });
      this.hover = best;
      this.tip.replaceChildren(element('div', 'muted', `прочитано ${compact(this.xs[best])} символов`), ...this.series.map((series, n) => {
        const row = element('div'), key = element('i'), value = this.ys[n][best];
        key.style.background = series.color;
        row.append(key, document.createTextNode(`${series.name}: ${value === null || value === undefined ? '—' : this.options.format ? this.options.format(value) : number(value)}`));
        return row;
      }));
      this.tip.style.display = 'block';
      const left = Math.min(mx + 14, rect.width - this.tip.offsetWidth - 4);
      this.tip.style.left = `${Math.max(4, left)}px`;
      this.tip.style.top = '8px';
      this.draw();
    }
  }
  function niceStep(raw) {
    const power = 10 ** Math.floor(Math.log10(Math.max(raw, 1e-9))), unit = raw / power;
    return (unit <= 1 ? 1 : unit <= 2 ? 2 : unit <= 5 ? 5 : 10) * power;
  }
  function dot(ctx, x, y, colour, surface) {
    ctx.beginPath(); ctx.arc(x, y, 6, 0, 2 * Math.PI); ctx.fillStyle = surface; ctx.fill();
    ctx.beginPath(); ctx.arc(x, y, 4, 0, 2 * Math.PI); ctx.fillStyle = colour; ctx.fill();
  }
  const legend = (target, series) => target.replaceChildren(...series.map((s) => { const item = element('span'), key = element('i'); key.style.background = s.color; item.append(key, document.createTextNode(s.name)); return item; }));

  let charts = null;
  // Уровни абстракции кусков на графике (уровень 3 — из букв; выше — из склеенных; на одном этаже — до 3 + шагов слоёв)
  const HIER_LEVELS = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12];  // этап 2 (этажи над кусками) — уровни выше 9
  let hierLast = null;  // прошлый замер уровней — для событий «появился / исчез уровень»
  let unitsBefore = null;  // куски слоёв в прошлой сводке — для длины за последний отрезок
  const hierEvents = [];  // события уровней (новые — сверху)
  function makeCharts(widths) {
    // Холсты — новые (у прежних графиков остались свои обработчики): так графики можно пересоздать при загрузке графа.
    for (const id of ['chartEdges', 'chartHits', 'chartUnitLength', 'chartLevels', 'chartMemory', 'chartQuality', 'chartLayerRight', 'chartHeadroom']) { const old = $(id), fresh = old.cloneNode(false); old.replaceWith(fresh); }
    lastQualityAt = -1;
    const layers = widths.map((width, n) => ({name: `слой ${width}`, color: layerColour(n, widths.length)}));
    legend($('legendEdges'), layers);
    legend($('legendHits'), layers);
    legend($('legendLayerRight'), layers);
    const quality = [{name: 'постоянный набор: верный следующий', color: QUALITY_COLOURS[0]}, {name: 'с памятью текста', color: '#c04442'},
      {name: 'отложенное: верный следующий', color: QUALITY_COLOURS[1]}, {name: '4 символа подряд', color: QUALITY_COLOURS[2]}, {name: 'молчит', color: '#007b2a'}];
    legend($('legendQuality'), quality);
    const headroom = [{name: 'ответ верен', color: QUALITY_COLOURS[0]}, {name: 'верен хоть один слой', color: QUALITY_COLOURS[1]},
      {name: 'несогласие: прав широкий', color: QUALITY_COLOURS[2]}, {name: 'несогласие: прав узкий', color: '#007b2a'}];
    legend($('legendHeadroom'), headroom);
    const percent = {yMax: 100, format: (v) => `${Math.round(v)} %`};
    legend($('legendUnitLength'), layers);
    const levelSeries = HIER_LEVELS.map((level, n) => ({name: `уровень ${level}`, color: layerColour(n, HIER_LEVELS.length)}));
    legend($('legendLevels'), levelSeries);
    hierLast = null;  // события уровней — заново для нового графика
    charts = {
      unitLength: new LineChart($('chartUnitLength'), layers, {format: (v) => (v < 10 ? v.toFixed(1) : `${Math.round(v)}`)}),
      levels: new LineChart($('chartLevels'), levelSeries),
      edges: new LineChart($('chartEdges'), layers),
      hits: new LineChart($('chartHits'), layers, percent),
      memory: new LineChart($('chartMemory'), [{name: 'память', color: '#0092df'}], {format: (v) => `${v < 10 ? v.toFixed(1) : Math.round(v)} МБ`}),
      quality: new LineChart($('chartQuality'), quality, percent),
      layerRight: new LineChart($('chartLayerRight'), layers, percent),
      headroom: new LineChart($('chartHeadroom'), headroom, percent),
    };
  }

  // ------------------------------------------------------------------ плитки и таблица
  let lastQualityAt = -1;
  let lastStats = null;  // последняя сводка графа (для «Под завязку»)
  // Сводка графа в журнал: не чаще раза в 5 с и всегда — после новой проверки качества (в ней разбор по слоям).
  let journalStatsAt = 0, journalQualityAt = -1, fillInfo = () => null;  // fillInfo — круг «Под завязку» (задаётся ниже, у кнопки)
  function journalStats(stats) {
    if (service.on) return;  // граф на сервере — сводки в журнал пишет сам сервис
    const stamp = `${stats.quality ? stats.quality.at : -1}:${stats.fixed ? stats.fixed.at : -1}`, fresh = stamp !== journalQualityAt;
    if (!fresh && Date.now() - journalStatsAt < 5000) return;
    journalStatsAt = Date.now();
    journalQualityAt = stamp;
    journal('stats', {fresh, visible: document.visibilityState, fill: fillInfo(), queue: queue.length, reading: active.size, paused, stats});
  }
  function show(stats) {
    lastStats = stats;
    $('tRead').dataset.symbols = stats.symbols;
    $('tRead').textContent = compact(stats.symbols);
    $('tReadSub').textContent = `в граф — ${compact(stats.trained)}, отложено — ${compact(stats.held)}; кусков ${stats.chunks}`;
    $('tSpeed').textContent = stats.speed ? compact(stats.speed) : '—';
    $('tSpeedSub').textContent = `символов в секунду счёта · потоков ${stats.workers || 1}`;
    $('tMemory').textContent = `${(stats.bytes / 1048576).toFixed(1)} МБ`;
    $('tMemorySub').textContent = `${stats.trained ? (stats.bytes / stats.trained).toFixed(2) : '—'} байта на символ; выделено ${Math.round(stats.tableBytes / 1048576)} МБ`;
    $('tAlphabet').textContent = number(stats.alphabet);
    $('tAlphabetSub').textContent = `«прочее» — ${compact(stats.other)} символов`;
    // Качество: главное — постоянный набор (не дрейфует вместе с последним датасетом); отложенное — для сравнения.
    const fixed = stats.fixed, held = stats.quality;
    if (fixed) {
      $('tQuality').textContent = `${fixed.right.toFixed(1)} %`;
      $('tQualitySub').textContent = `постоянный набор (${fixed.n} запросов): 4 подряд — ${Math.round(fixed.four)} %, молчит — ${Math.round(fixed.silent)} %`
        + (fixed.recall ? `; с памятью текста — ${fixed.recall.right.toFixed(1)} %` : '') + (held ? `; на отложенном — ${Math.round(held.right)} %` : '');
    } else if (held) {
      $('tQuality').textContent = `${Math.round(held.right)} %`;
      $('tQualitySub').textContent = `на отложенном: 4 подряд — ${Math.round(held.four)} %, молчит — ${Math.round(held.silent)} % (${held.n} запросов)`;
    }
    // Разбор проверки по слоям (на постоянном наборе, если он есть, иначе на отложенном): знает — у скольких запросов у
    // узла слоя есть связь не реже 2 раз; прав лучший — из знающих; отвечает — доля запросов, где ответил этот слой.
    const source = fixed && fixed.diag && fixed.diag.layers ? fixed : held && held.diag && held.diag.layers ? held : null, diag = source ? source.diag : null;
    const pct = (part, whole) => (whole ? `${Math.round(100 * part / whole)} %` : '—');
    const head = element('tr');
    for (const title of ['слой', 'узлов', 'новых узлов за кусок', 'связей (≥ 2 раз)', 'в таблице', 'новых связей за кусок', 'попало в известный узел', 'порог забывания', 'забыто связей',
      'проверка: знает', 'прав лучший', 'верный среди 3 лучших', 'отвечает', 'прав, когда отвечает']) head.append(element('th', '', title));
    $('layers').replaceChildren(head, ...stats.layers.map((layer, n) => {
      const row = element('tr'), name = element('td'), chip = element('span', 'chip'), d = diag && diag.layers[n];
      chip.style.background = layerColour(n, stats.layers.length);
      name.append(chip, document.createTextNode(`ширина ${layer.width}`));
      row.append(name, element('td', '', number(layer.nodes)), element('td', '', number(layer.newNodes)), element('td', '', number(layer.edges)),
        element('td', '', number(layer.table)), element('td', '', number(layer.newEdges)), element('td', '', layer.hit === null ? '—' : `${layer.hit.toFixed(1)} %`), element('td', '', String(layer.threshold)), element('td', '', number(layer.forgotten)),
        element('td', '', d ? pct(d.known, diag.n) : '—'), element('td', '', d ? pct(d.top1, d.known) : '—'), element('td', '', d ? pct(d.top3, d.known) : '—'),
        element('td', '', d ? pct(d.answered, diag.n) : '—'), element('td', '', d ? pct(d.answeredRight, d.answered) : '—'));
      return row;
    }));
    // Постоянный набор по датасетам.
    if (fixed) {
      const top = element('tr');
      for (const title of ['набор', 'верный следующий', 'с памятью текста', '4 подряд', 'молчит', 'запросов']) top.append(element('th', '', title));
      const own = (name) => (fixed.recall ? (name === 'всего' ? fixed.recall : fixed.recall.sets[name]) : null);
      const line = (name, part, bold) => { const row = element('tr', bold ? 'total' : ''), mine = own(name); row.append(element('td', '', name), element('td', '', `${part.right.toFixed(1)} %`), element('td', '', mine ? `${mine.right.toFixed(1)} %` : '—'), element('td', '', `${part.four.toFixed(1)} %`), element('td', '', `${part.silent.toFixed(1)} %`), element('td', '', number(part.n))); return row; };
      $('fixedSets').replaceChildren(top, ...Object.entries(fixed.sets).map(([name, part]) => line(name, part)), line('всего', fixed, true));
      $('fixedNote').textContent = `замер на ${compact(fixed.at)} символов`;
      const match = fixed.diag && fixed.diag.match;
      if (match) {
        const often = match.buckets.filter((b) => b.from >= 8).reduce((sum, b) => sum + b.n, 0), right = match.buckets.filter((b) => b.from >= 8).reduce((sum, b) => sum + b.right, 0);
        $('matchNote').textContent = `память документа (набрано ${match.typed} символов): повтор от 8 символов — в ${(100 * often / match.n).toFixed(1)} % запросов, прав в ${often ? (100 * right / often).toFixed(0) : '—'} %; `
          + `если бы отвечал повтор, когда он длиннее контекста ответившего слоя, — ${match.longer.toFixed(1)} % вместо ${match.graph.toFixed(1)} % (пока только замер)`;
      }
    }
    journalStats(stats);
    if (!charts) return;
    const x = stats.symbols;
    charts.edges.push(x, stats.layers.map((layer) => layer.edges));
    if (stats.layers.some((layer) => layer.units)) {
      // длина кусков за последний отрезок (не с начала обучения) — видно, как куски режутся и склеиваются
      const now = stats.layers.map((layer) => (layer.units ? {closed: layer.units.closed, letters: layer.units.length * layer.units.closed} : null));
      if (unitsBefore && now.every((u, j) => !u || (unitsBefore[j] && u.closed - unitsBefore[j].closed >= 1000))) {
        charts.unitLength.push(x, now.map((u, j) => (u ? (u.letters - unitsBefore[j].letters) / (u.closed - unitsBefore[j].closed) : null)));
        unitsBefore = now;
      } else if (!unitsBefore || now.some((u, j) => u && unitsBefore[j] && u.closed < unitsBefore[j].closed)) unitsBefore = now;
    }
    if (stats.layers.some((layer) => layer.hit !== null)) charts.hits.push(x, stats.layers.map((layer) => layer.hit));
    charts.memory.push(x, [stats.bytes / 1048576]);
    const stamp = `${held ? held.at : -1}:${fixed ? fixed.at : -1}`;
    if ((held || fixed) && stamp !== lastQualityAt) {
      lastQualityAt = stamp;
      const at = Math.max(held ? held.at : 0, fixed ? fixed.at : 0), main = fixed || held;
      charts.quality.push(at, [fixed ? fixed.right : null, fixed && fixed.recall ? fixed.recall.right : null, held ? held.right : null, main.four, main.silent]);
      if (diag && source.at === at) {
        charts.layerRight.push(at, diag.layers.map((d) => (d.known ? 100 * d.top1 / d.known : null)));
        charts.headroom.push(at, [source.right, 100 * diag.oracle / diag.n,
          diag.split.n ? 100 * diag.split.wide / diag.split.n : null, diag.split.n ? 100 * diag.split.narrow / diag.split.n : null]);
      }
    }
  }

  // ------------------------------------------------------------------ очередь текста
  const queue = [];
  let started = false, paused = false, pumping = false, sourceCount = 0;
  // Статус — в журнал, когда меняется его вид (без чисел: «читаю … 45 %» и отсчёт паузы не пишутся каждый раз).
  let statusShape = '';
  const setStatus = (text, kind) => {
    $('status').textContent = text; $('status').className = kind || '';
    const shape = text.replace(/[\d.,\s%]+/g, '');
    if (shape !== statusShape) { statusShape = shape; journal('status', {text, kind}); }
  };
  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

  // ------------------------------------------------------------------ датасеты Hugging Face
  // Строки отдаёт сервис просмотра датасетов (datasets-server): по 100 строк в JSON, чтение со страниц разрешено, в том
  // числе со страницы, открытой с диска. У очень больших датасетов так доступно только начало (partial). Закрытые
  // датасеты (нужен вход) так не открыть.
  const HF_API = 'https://datasets-server.huggingface.co';
  // Что прочитано: «датасет|конфигурация|раздел» → следующая строка. Хранится и в файле графа (.dgraph): после «Загрузить
  // граф» датасеты продолжаются с этих мест (повтор текста завышал бы счёты и портил проверку на отложенном).
  let presetsReady = false;  // кнопки датасетов ещё не созданы (они ниже)
  class Positions extends Map {
    set(key, value) { super.set(key, value); showRead(); return this; }
  }
  const resumeAt = new Positions();
  function showRead() {
    const list = [...resumeAt].filter(([, rows]) => rows > 0).map(([key, rows]) => { const [dataset, config, split] = key.split('|'); return `${dataset} (${config}/${split}) — до строки ${number(rows)}`; });
    $('readList').textContent = list.length ? `граф помнит, что прочитано: ${list.join('; ')}` : 'из датасетов граф пока ничего не читал';
    if (presetsReady) refreshPresets();
  }
  showRead();
  // Частота запросов (замер 2026-12-06): без входа Hugging Face пропускает около 40 запросов подряд (~25 млн символов),
  // дальше отвечает 429 на 1–3 минуты — в среднем 5–7 млн символов в минуту. Ответ 429 приходит без разрешения CORS, и
  // браузер видит только «Failed to fetch». Поэтому сбой сети и 429/5xx — не ошибка, а пауза: общая для всех запросов,
  // 15 → 30 → 60 → 120 с с отсчётом, потом повтор, пока не выйдет (переподключение). После отказа запросы идут по одному
  // и не чаще раза в 4–10 с; 20 удачных подряд — темп снова растёт. Ошибка — только настоящая: датасета нет, он закрыт,
  // у него нет просмотра.
  const hfPace = {parallel: 3, interval: 0, last: 0, calm: 0, strikes: 0, blockedUntil: 0, waiting: null};
  // Токен Hugging Face (hf-token.local.js — из .env скриптом tools/text/hf_token_page.py, в git не попадает): с ним
  // читаются закрытые датасеты, к которым у учётной записи есть доступ. Предел частоты он не поднимает (замер
  // 2026-12-06: с токеном 31 запрос подряд, без — 37–41).
  const HF_TOKEN = typeof window.DAMP_HF_TOKEN === 'string' ? window.DAMP_HF_TOKEN : '';
  $('hfLogin').textContent = HF_TOKEN
    ? 'вход Hugging Face: есть (токен из .env) — открываются и закрытые датасеты, к которым у учётной записи есть доступ'
    : 'вход Hugging Face: нет — только открытые датасеты (токен: HF_TOKEN в .env, затем tools/text/hf_token_page.py)';
  async function hfWaitBlock() {
    while (Date.now() < hfPace.blockedUntil) {
      const left = Math.ceil((hfPace.blockedUntil - Date.now()) / 1000);
      setStatus(`Hugging Face ограничил частоту запросов — повтор через ${left} с (без входа он отдаёт около 6 млн символов в минуту)`, 'pause');
      if (hfPace.waiting) hfPace.waiting(left);
      await sleep(Math.min(1000, hfPace.blockedUntil - Date.now()));
    }
  }
  async function hfJson(path) {
    for (;;) {
      await hfWaitBlock();
      while (paused) await sleep(200);
      const gap = hfPace.last + hfPace.interval - Date.now();
      if (gap > 0) await sleep(gap);
      hfPace.last = Date.now();
      let response = null;
      try { response = await fetch(HF_API + path, HF_TOKEN ? {headers: {Authorization: `Bearer ${HF_TOKEN}`}} : undefined); } catch (error) { response = null; }
      if (response && response.ok) {
        hfPace.strikes = 0;
        if (hfPace.interval && ++hfPace.calm >= 20) {  // спокойно — быстрее
          hfPace.calm = 0;
          hfPace.interval = hfPace.interval < 1500 ? 0 : Math.round(hfPace.interval * 0.6);
          if (!hfPace.interval) hfPace.parallel = 3;
        }
        return response.json();
      }
      if (response && response.status !== 429 && response.status < 500) {  // настоящая ошибка
        let detail = '';
        try { detail = (await response.json()).error || ''; } catch (error) { detail = ''; }
        throw new Error(`Hugging Face: ответ ${response.status}${detail ? ` — ${detail}` : ''}`);
      }
      // 429, 5xx или сбой сети: общая пауза, медленнее темп, повтор.
      hfPace.parallel = 1;
      hfPace.interval = Math.min(10000, Math.max(4000, Math.round(hfPace.interval * 1.5)));
      hfPace.calm = 0;
      const pause = 15000 * 2 ** Math.min(hfPace.strikes, 3);
      journal('hf_pause', {path: path.slice(0, 120), status: response ? response.status : 'сбой сети', pauseSeconds: pause / 1000, strikes: hfPace.strikes + 1});
      hfPace.strikes++;
      hfPace.blockedUntil = Math.max(hfPace.blockedUntil, Date.now() + pause);
    }
  }
  // Локальный сервер (tools/text/graph_server.py): если страница открыта через него, датасеты читаются из их файлов
  // Parquet (/api/feed) — без пауз сервиса просмотра, упор только в скорость графа; там же — готовые графы.
  const serverInfo = location.protocol.startsWith('http')
    ? fetch('/api/ping', {cache: 'no-store'}).then((response) => (response.ok ? response.json() : null)).catch(() => null)
    : Promise.resolve(null);
  async function readViaServer(item) {
    // Сначала — точные конфигурация и раздел: по ним ключ «прочитано до строки» (тот же, что у чтения без сервера и у
    // сборки вне браузера).
    const ask = new URLSearchParams({dataset: item.dataset});
    if (item.config) ask.set('config', item.config);
    if (item.split) ask.set('split', item.split);
    setStatus(`сервер открывает файлы «${item.dataset}»…`, 'run');
    const described = await fetch(`/api/describe?${ask}`, {cache: 'no-store'}).then((response) => response.json());
    if (described.error) throw new Error(`сервер: ${described.error}`);
    const key = `${item.dataset}|${described.config}|${described.split}`;
    if (item.offset === null) item.offset = resumeAt.get(key) || 0;
    const params = new URLSearchParams({dataset: item.dataset, config: described.config, split: described.split, column: described.column, offset: String(item.offset)});
    if (item.limit) params.set('limit', String(item.limit));
    const response = await fetch(`/api/feed?${params}`, {cache: 'no-store'});
    if (!response.ok) throw new Error(`сервер: ${await response.text()}`);
    const info = JSON.parse(response.headers.get('X-Feed-Info') || '{}');
    journal('feed_open', {item: item.id, key, offset: item.offset, limit: item.limit, files: info.files, bytes: info.bytes, partial: info.partial});
    item.row[0].textContent = `${item.dataset} · ${info.config}/${info.split} · ${info.column} · файлы через сервер${item.offset ? ` · со строки ${number(item.offset)}` : ''}`;
    item.row[0].title = `${info.files} файлов Parquet, ${compact(info.bytes || 0)} байт${info.partial ? ' (только начало датасета)' : ''}`;
    const reader = response.body.getReader(), decoder = new TextDecoder('utf-8');
    // Лента: текст; после каждого блока — метка «\u0001{"rows_done": N}\u0002» (до какой строки дочитано — после обрыва
    // «повторить» продолжит с неё); в конце — «\0{"rows_done": N, "chars": …}». Нет конца — лента оборвалась.
    // Следующий кусок читается, пока граф переваривает текущий (не больше одного куска впереди) — граф не ждёт сеть.
    let pending = '', done = null;
    const flights = [];  // до двух кусков в работе: главный поток счёта готовит следующий, пока дочерние учатся
    const marks = (text) => text.replace(/\u0001(\{[^\u0002]*\})\u0002/g, (_, json) => { try { resumeAt.set(key, JSON.parse(json).rows_done); } catch (error) { /* метка испорчена */ } return ''; });
    const dispatch = async (text, last) => {
      if (flights.length >= 2) await flights.shift();
      item.read += text.length;
      flights.push(call({type: 'chunk', text, source: item.id, last}).then((answer) => {
        addRead(key, text.length);
        show(answer.stats);
        const share = item.limit ? Math.min(1, item.read / item.limit) : 0;
        progress(item, `${compact(item.read)} символов${item.limit ? ` из ${compact(item.limit)}` : ''}`, share);
        setStatus(active.size > 1
          ? `читаю файлами ${active.size} датасета сразу: ${[...active].map((other) => `«${other.dataset || other.name}»${other.limit ? ` ${Math.round(100 * Math.min(1, other.read / other.limit))} %` : ''}`).join(', ')}`
          : `читаю «${item.dataset}» файлами${item.limit ? ` — ${Math.round(100 * share)} %` : ''}`, 'run');
      }));
    };
    for (;;) {
      while (paused) await sleep(200);
      const {done: finished, value} = await reader.read();
      if (finished) break;
      pending = marks(pending + decoder.decode(value, {stream: true}));
      const open = pending.lastIndexOf('\u0001'), safe = open >= 0 ? open : pending.length;  // недочитанная метка остаётся
      if (safe >= 1 << 20 && !pending.includes('\0')) { const text = pending.slice(0, safe); pending = pending.slice(safe); await dispatch(text, false); }
    }
    pending = marks(pending + decoder.decode());
    const marker = pending.indexOf('\0');
    if (marker >= 0) { try { done = JSON.parse(pending.slice(marker + 1)); } catch (error) { done = null; } pending = pending.slice(0, marker); }
    await dispatch(pending, true);
    await Promise.all(flights);
    if (done) resumeAt.set(key, done.rows_done);
    else throw new Error('лента оборвалась (сервер перезапущен или нет сети) — «повторить» продолжит с места остановки');
  }
  serverInfo.then(async (info) => {
    if (!info) {
      $('hfLogin').textContent += ' · быстрее (файлами, без пауз Hugging Face): запустить .venv\\Scripts\\python.exe tools\\text\\graph_server.py и открыть http://127.0.0.1:8770/';
      return;
    }
    $('hfLogin').textContent = `сервер: есть — датасеты читаются файлами, без пауз Hugging Face (вход Hugging Face на сервере: ${info.token ? 'есть' : 'нет'})`;
    const graphs = await fetch('/api/graphs', {cache: 'no-store'}).then((response) => response.json()).catch(() => []);
    if (!graphs.length) return;
    $('serverGraphs').replaceChildren(...graphs.map((graph) => { const option = element('option', '', `${graph.name} (${(graph.bytes / 1048576).toFixed(0)} МБ)`); option.value = graph.name; return option; }));
    $('serverGraphs').hidden = false; $('loadServerGraph').hidden = false;
  });
  // ------------------------------------------------------------------ граф на сервере
  // Сервис графа (tools/text/graph_service.js, 127.0.0.1:8772; автор 2026-12-06: «что перенести на бэк, чтобы связей
  // стало в разы больше» → «делай»): граф живёт там (таблицы до ~14 ГБ вместо 2–4 ГБ во вкладке), датасеты читает он сам;
  // страница — пульт: «Под завязку», кнопки датасетов, «проверить», сохранить / загрузить, графики — по потоку его
  // сводок. Открытая заново, пока сервис учится, страница подключается к идущему обучению.
  // порт сервиса: 8772; ?service=8773 — проверочный сервис (свой граф, свой журнал)
  const SERVICE = `http://127.0.0.1:${/^\d{4,5}$/.test(new URLSearchParams(location.search).get('service') || '') ? new URLSearchParams(location.search).get('service') : 8772}/api/graph`;
  const service = {on: false, info: null, events: null, filling: false, timer: 0};
  const serviceCall = (name, data) => fetch(`${SERVICE}/${name}`, data === undefined ? {cache: 'no-store'} : {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data)})
    .then(async (response) => { const value = await response.json(); if (!response.ok) throw new Error(value.error || `ответ ${response.status}`); return value; });
  const serviceFound = location.protocol.startsWith('http') ? fetch(`${SERVICE}/ping`, {cache: 'no-store'}).then((response) => (response.ok ? response.json() : null)).catch(() => null) : Promise.resolve(null);
  function listen() {
    if (service.events) return;
    service.events = new EventSource(`${SERVICE}/events`);
    service.events.onmessage = (event) => {
      const data = JSON.parse(event.data);
      if (data.type === 'stats' || (data.type === 'snapshot' && data.stats)) show(data.stats);
      if (data.type === 'status') setStatus(data.text, 'run');
      if (data.type === 'snapshot') { setStatus(data.status, 'run'); applyServiceState(data); }
      if (data.type === 'fill_round') { service.filling = true; mix.textContent = `Под завязку: круг ${data.round} — стоп`; }
      if (data.type === 'fill_stop') { service.filling = false; mix.textContent = 'Под завязку'; $('status').title = (data.history || []).join('\n'); }
      if (data.type === 'error') setStatus(`ошибка на сервере: ${data.message}`, 'ask');
    };
    service.timer = setInterval(() => serviceCall('state').then(applyServiceState).catch(() => {}), 3000);
  }
  // Очередь и «прочитано» — из состояния сервиса.
  function applyServiceState(data) {
    const rows = [...(data.active || []), ...(data.queue || [])].flatMap((item) => {
      const bar = element('div', 'bar'), filled = element('span');
      filled.style.width = `${item.limit ? Math.min(100, 100 * item.read / item.limit) : 0}%`;
      bar.append(filled);
      return [element('div', '', `${item.label || item.dataset}${item.split ? ` · ${item.split}` : ''} · на сервере`), bar,
        element('div', 'state', item.state === 'читается' ? `${compact(item.read)} символов${item.limit ? ` из ${compact(item.limit)}` : ''}` : item.state)];
    });
    $('queue').replaceChildren(...rows);
    resumeAt.clear(); readChars.clear();
    for (const [key, chars] of Object.entries(data.chars || {})) readChars.set(key, chars);
    for (const [key, rows] of Object.entries(data.positions || {})) resumeAt.set(key, rows);
    showRead();
    if (data.fill && !service.filling) { service.filling = true; mix.textContent = `Под завязку: круг ${data.fill.round} — стоп`; }
    if (!data.fill && service.filling) { service.filling = false; mix.textContent = 'Под завязку'; }
  }
  // Подключиться к графу на сервере (уже созданному или только что загруженному): настройки — его, графики — заново.
  function attach(options) {
    started = true;
    setGraphText(options);
    $('widths').value = options.widths.join(' ');
    $('tables').value = String(options.tables);
    $('sieve').value = options.sieve ? '25' : '0';
    $('packed').value = options.packed ? '1' : '0';
    $('nodeTables').value = options.nodeTables === false ? '0' : '1';
    for (const id of ['widths', 'hold', 'tables', 'sieve', 'packed', 'nodeTables', 'where']) $(id).disabled = true;
    makeCharts(chartWidths(options));
    if (options.nodeTables === false) $('legendHits').previousElementSibling.textContent = 'таблицы узлов отключены — их память отдана связям; график пуст';
    $('saveGraph').disabled = false;
    listen();
    setTimeout(() => loadHierarchy(), 1500);  // уровни иерархии — сразу, дальше раз в минуту
  }
  serviceFound.then((info) => {
    if (!info) return;
    service.info = info;
    $('whereBox').hidden = false;
    $('where').options[0].textContent = `на сервере (памяти ${info.memoryGB} ГБ)`;
    service.on = $('where').value === 'server';
    // Самые мощные настройки по умолчанию (автор 2026-12-06): на сервере — сверхбольшие таблицы (в браузере — очень большие)
    // у «сторон» (три таблицы связей на слой и этажи иерархии) — огромные: сверхбольшие не помещаются в 24 ГБ
    if (service.on && !started) $('tables').value = '4';
    tableSizes();
    if (info.started && service.on) { attach(info.options); setStatus('подключено к графу на сервере — он учится и без этой вкладки', 'run'); }
  });
  $('where').addEventListener('change', () => {
    service.on = $('where').value === 'server' && Boolean(service.info);
    $('tables').value = service.on ? '4' : '3';
    tableSizes();
  });

  $('loadServerGraph').addEventListener('click', async () => {
    const name = $('serverGraphs').value;
    if (!name) return;
    if (service.on) {  // граф загружает сам сервис — из data/text/graph
      try {
        const answer = await serviceCall('load', {name, options: {holdShare: Math.max(0, Math.min(50, Number($('hold').value) || 0)), sieve: Number($('sieve').value) || 0}});
        attach(answer.options);
      } catch (error) { setStatus(`ошибка: ${error.message}`, 'ask'); }
      return;
    }
    setStatus(`скачиваю граф «${name}» с сервера…`, 'run');
    const buffer = await fetch(`/graphs/${encodeURIComponent(name)}`).then((response) => response.arrayBuffer());
    await loadGraph(buffer, name);
  });
  // Ссылка на датасет: https://huggingface.co/datasets/владелец/название[/viewer/конфигурация/раздел][?offset=N] или
  // «владелец/название». Иначе — null (обычная ссылка на текст).
  function datasetOf(link) {
    const match = link.match(/^https?:\/\/huggingface\.co\/datasets\/([\w.-]+\/[\w.-]+)(?:\/viewer\/([^/?#]+)(?:\/([^/?#]+))?)?/);
    let dataset = null, config = null, split = null;
    if (match) { dataset = match[1]; config = match[2] ? decodeURIComponent(match[2]) : null; split = match[3] ? decodeURIComponent(match[3]) : null; }
    else if (/^[\w.-]+\/[\w.-]+(\?.*)?$/.test(link)) dataset = link.split('?')[0];
    else return null;
    const query = new URLSearchParams(link.includes('?') ? link.slice(link.indexOf('?') + 1) : '');
    const given = query.get('offset') || query.get('row');
    return {dataset, config, split, offset: given === null ? null : Math.max(0, Math.floor(Number(given) || 0))};
  }
  // Датасет: конфигурация (default или первая), раздел (train или первый), столбец (text или самый длинный строковый);
  // строки — по 100, три запроса впереди, чтобы граф не простаивал.
  async function readDataset(item) {
    if (await serverInfo) return readViaServer(item);
    const enc = encodeURIComponent, base = `dataset=${enc(item.dataset)}`;
    setStatus(`узнаю устройство «${item.dataset}»…`, 'run');
    const {splits} = await hfJson(`/splits?${base}`);
    if (!splits || !splits.length) throw new Error('у датасета нет разделов для чтения');
    const config = item.config || (splits.find((s) => s.config === 'default') || splits[0]).config;
    const ofConfig = splits.filter((s) => s.config === config);
    if (!ofConfig.length) throw new Error(`у датасета нет конфигурации «${config}»`);
    const split = item.split || (ofConfig.find((s) => s.split === 'train') || ofConfig[0]).split;
    const where = `${base}&config=${enc(config)}&split=${enc(split)}`, key = `${item.dataset}|${config}|${split}`;
    if (item.offset === null) item.offset = resumeAt.get(key) || 0;  // тот же датасет ещё раз — с места, где остановились
    const first = await hfJson(`/first-rows?${where}`);
    const strings = (first.features || []).filter((f) => f.type && f.type.dtype === 'string').map((f) => f.name);
    if (!strings.length) throw new Error('в датасете нет текстового столбца');
    let column = strings.includes('text') ? 'text' : strings[0];
    if (!strings.includes('text')) {
      let longest = -1;
      for (const name of strings) {
        const total = (first.rows || []).reduce((sum, row) => sum + String(row.row[name] || '').length, 0);
        if (total > longest) { longest = total; column = name; }
      }
    }
    item.row[0].textContent = `${item.dataset} · ${config}/${split} · ${column}${item.offset ? ` · со строки ${number(item.offset)}` : ''}`;
    item.row[0].title = `конфигурации: ${[...new Set(splits.map((s) => s.config))].join(', ')}; разделы «${config}»: ${ofConfig.map((s) => s.split).join(', ')}; строковые столбцы: ${strings.join(', ')}`;
    hfPace.waiting = (left) => progress(item, `жду Hugging Face — ${left} с · прочитано ${compact(item.read)} символов`, item.share || 0);
    const LENGTH = 100, inflight = [];
    let next = item.offset, total = null, partial = false;
    for (;;) {
      while (inflight.length < hfPace.parallel && (total === null || next < total) && !(item.limit && item.read >= item.limit)) {
        const promise = hfJson(`/rows?${where}&offset=${next}&length=${LENGTH}`);
        promise.catch(() => {});  // ошибку покажет await ниже
        inflight.push({at: next, promise});
        next += LENGTH;
      }
      if (!inflight.length) break;
      const {at, promise} = inflight.shift();
      const data = await promise;
      total = data.num_rows_total;
      partial = Boolean(data.partial);
      const rows = data.rows || [];
      if (!rows.length) break;
      const texts = rows.map((row) => row.row[column]).filter((value) => typeof value === 'string' && value.trim()).map((value) => value.trim());
      while (paused) await sleep(200);
      if (texts.length) {
        const chunk = texts.join('\n\n') + '\n\n';
        item.read += chunk.length;
        const answer = await call({type: 'chunk', text: chunk, source: item.id, last: false});
        addRead(key, chunk.length);
        show(answer.stats);
      }
      const done = at + rows.length;
      const share = item.limit ? Math.min(1, item.read / item.limit) : total > item.offset ? (done - item.offset) / (total - item.offset) : 1;  // от предела, если он задан
      resumeAt.set(key, done);
      progress(item, `${compact(done)} из ${compact(total)} строк${partial ? ' (доступно только начало датасета)' : ''} · ${compact(item.read)} символов`, share);
      setStatus(`читаю «${item.dataset}» — ${Math.round(100 * share)} %${item.limit ? ` (до ${compact(item.limit)} символов)` : ''}`, 'run');
      if (item.limit && item.read >= item.limit) break;
    }
    hfPace.waiting = null;
    const answer = await call({type: 'chunk', text: '', source: item.id, last: true});
    show(answer.stats);
  }

  // ------------------------------------------------------------------ сохранить и загрузить граф
  // Граф (не текст): файл .dgraph — связи и узлы слоёв, встреченные не реже двух раз, алфавит, настройки. Загруженный граф
  // можно смотреть, проверять и доливать дальше; собранный вне браузера (tools/text/graph_build.js) — тоже.
  async function saveGraph() {
    // Можно и во время загрузки: поток счёта сохраняет граф между кусками.
    if (!started) { setStatus('граф ещё пуст', 'ask'); return; }
    if (service.on) {  // граф сохраняет сам сервис — в data/text/graph
      try { await serviceCall('save', {name: `graph-${new Date().toISOString().slice(0, 10)}-${compact(Number($('tRead').dataset.symbols || 0)).replace(/ /g, '').replace('.', ',')}-сервер`}); } catch (error) { setStatus(`ошибка: ${error.message}`, 'ask'); }
      return;
    }
    setStatus('сохраняю граф…', 'run');
    const answer = await call({type: 'save', sources: Object.fromEntries(resumeAt), chars: Object.fromEntries(readChars)});
    const link = element('a');
    link.href = URL.createObjectURL(new Blob([answer.buffer], {type: 'application/octet-stream'}));
    link.download = `graph-${new Date().toISOString().slice(0, 10)}-${compact(Number($('tRead').dataset.symbols || 0)).replace(/ /g, '').replace('.', ',')}.dgraph`;  // «1,1млрд», а не «11млрд»
    document.body.append(link); link.click(); link.remove();
    setStatus(`граф сохранён: ${(answer.buffer.byteLength / 1048576).toFixed(1)} МБ`, 'run');
    journal('save', {file: link.download, bytes: answer.buffer.byteLength, symbols: lastStats ? lastStats.symbols : 0, sources: Object.fromEntries(resumeAt)});
  }
  async function loadGraph(buffer, name) {
    if (active.size || queue.length) { setStatus('загрузить граф можно, когда очередь дочитана', 'ask'); return; }
    setStatus(`загружаю граф «${name}»…`, 'run');
    const answer = await call({type: 'load', buffer, subSource, workers: WORKERS, options: {holdShare: Math.max(0, Math.min(50, Number($('hold').value) || 0)), sieve: Number($('sieve').value) || 0, gate: 5, measureEvery: 3}}, [buffer]);
    started = true;
    setGraphText(answer.options);
    $('widths').value = answer.options.widths.join(' ');
    $('tables').value = String(Math.min(4, answer.options.tables));
    $('packed').value = answer.options.packed ? '1' : '0';
    $('nodeTables').value = answer.options.nodeTables === false ? '0' : '1';
    for (const id of ['widths', 'hold', 'tables', 'sieve', 'packed', 'nodeTables']) $(id).disabled = true;
    makeCharts(answer.stats.layers.map((layer) => layer.width));
    show(answer.stats);
    await sendTestset();
    $('pause').disabled = false; $('saveGraph').disabled = false;
    resumeAt.clear();
    readChars.clear();
    for (const [key, chars] of Object.entries(answer.chars || {})) readChars.set(key, chars);
    for (const [key, rows] of Object.entries(answer.sources || {})) resumeAt.set(key, rows);
    showRead();
    const known = Object.keys(answer.sources || {}).length;
    journal('load', {name, options: answer.options, symbols: answer.stats.symbols, sources: answer.sources, chars: answer.chars, workers: WORKERS});
    setStatus(`граф «${name}» загружен: ${compact(answer.stats.symbols)} символов — можно проверять и доливать`
      + (known ? '; датасеты продолжатся с прочитанного' : '; в этом файле нет сведений о прочитанном — датасеты начнутся с начала (продолжить: ссылка с ?offset=N)'), 'run');
  }
  $('saveGraph').addEventListener('click', saveGraph);
  $('graphFile').addEventListener('change', async () => {
    const file = $('graphFile').files[0];
    $('graphFile').value = '';
    if (service.on) { setStatus('граф на сервере загружается из списка «Загрузить с сервера» — положите файл в data/text/graph', 'ask'); return; }
    if (file) await loadGraph(await file.arrayBuffer(), file.name);
  });

  // Постоянный проверочный набор — с сервера (/api/testset; собирает tools/text/graph_testset.py). Без сервера — только
  // проверка на отложенном.
  async function sendTestset() {
    if (!(await serverInfo)) { $('fixedNote').textContent = 'только через сервер (tools/text/graph_server.py)'; return; }
    const data = await fetch('/api/testset', {cache: 'no-store'}).then((response) => (response.ok ? response.json() : null)).catch(() => null);
    if (!data || !data.texts) { $('fixedNote').textContent = 'набора нет — собрать: .venv\Scripts\python.exe tools\text\graph_testset.py'; return; }
    const answer = await call({type: 'testset', texts: data.texts});
    journal('testset', {sets: answer.sets});
    $('fixedNote').textContent = `${answer.sets.length} наборов по ${answer.sets[0] ? answer.sets[0].n : 0} запросов — замер появится после первых кусков`;
    show(answer.stats);
  }
  async function start() {
    if (started) return;
    started = true;
    const widths = ($('widths').value.match(/\d+/g) || ['1']).map(Number);
    for (const id of ['widths', 'hold', 'tables', 'sieve', 'packed', 'nodeTables', 'corpus']) $(id).disabled = true;
    // новый граф — кодировщик «стороны» (автор 2026-12-06: L, M, R у буквы на каждом слое, цепочка через буквы, этажи иерархии)
    const options = {widths, holdShare: Math.max(0, Math.min(50, Number($('hold').value) || 0)), tables: Number($('tables').value), sieve: Number($('sieve').value) || 0, gate: 5, measureEvery: 3,
      coder: 'sides'};
    makeCharts(chartWidths(options));
    if (corpusIs2ch()) options.testset = 'testset-2ch.json';  // корпус 2ch — свой проверочный набор
    if ($('packed').value === '1') options.packed = true;  // только включённые: без них заголовок графа — как раньше
    if ($('nodeTables').value === '0') { options.nodeTables = false; $('legendHits').previousElementSibling.textContent = 'таблицы узлов отключены — их память отдана связям; график пуст'; }
    if (service.on) {  // граф создаёт сервис; сводки — по его потоку
      $('where').disabled = true;
      const answer = await serviceCall('start', {options});
      show(answer.stats);
      listen();
      $('saveGraph').disabled = false;
      return;
    }
    journal('start', {options, workers: WORKERS});
    const answer = await call({type: 'init', subSource, workers: WORKERS, options});
    show(answer.stats);
    await sendTestset();
    $('pause').disabled = false; $('saveGraph').disabled = false;
  }

  function addItem(item) {
    item.id = ++sourceCount;
    item.read = 0;
    item.row = [element('div', '', item.name), element('div', 'bar'), element('div', 'state', 'ждёт')];
    item.row[1].append(element('span'));
    $('queue').append(...item.row);
    queue.push(item);
    journal('queue_add', {item: item.id, name: item.name, dataset: item.dataset, config: item.config, split: item.split, limit: item.limit, size: item.size || undefined,
      url: item.url, fill: item.fill ? true : undefined, waiting: queue.length});
    pump();
  }
  const progress = (item, state, share) => {
    const value = share !== undefined ? share : item.size ? item.read / item.size : 1;
    item.share = value;
    item.row[1].firstChild.style.width = `${Math.min(100, 100 * value).toFixed(1)}%`;
    item.row[2].replaceChildren(state);
  };
  // Датасет или ссылка не прочитались: полоска остаётся на прочитанном, рядом — «повторить» (датасет продолжит с места
  // остановки).
  function failed(item, message) {
    item.row[1].firstChild.style.background = '#b91c1c';
    const again = element('button', 'preset', 'повторить');
    again.addEventListener('click', () => {
      again.disabled = true;
      const copy = {name: item.name, size: item.size, limit: item.limit ? Math.max(0, item.limit - item.read) : 0, file: item.file, url: item.url,
        dataset: item.dataset, config: item.config, split: item.split, offset: null};
      addItem(copy);
    });
    item.row[2].replaceChildren(document.createTextNode(`ошибка: ${message} `), again);
    journal('queue_fail', {item: item.id, name: item.name, read: item.read, message});
    // Закрытый датасет: условия не приняты — подсказка, где их принять.
    if (item.dataset && /\b(401|404)\b|gated|not accessible/i.test(message)) {
      const terms = element('a', '', 'принять условия');
      terms.href = `https://huggingface.co/datasets/${item.dataset}`; terms.target = '_blank';
      item.row[2].append(document.createTextNode(' · закрытый датасет: '), terms, document.createTextNode(' (войдя в учётную запись токена), потом «повторить»'));
    }
  }

  // Очередь: queue — ждущие, active — читаются. Датасеты через сервер читаются по LANES сразу (прогон автора 2026-12-06:
  // упор был в сеть — страница ждала её 30–60 % времени, граф был занят на 4–5 ядер из 12); файлы, ссылки и датасеты
  // без сервера — по одному. Куски разных источников идут в граф вперемешку, окна у каждого свои.
  const LANES = 3;
  const active = new Set();
  let serverUp = null;
  async function pump() {
    if (pumping) return;  // планировщик уже работает — он увидит новое
    pumping = true;
    try {
      await start();
      if (serverUp === null) serverUp = Boolean(await serverInfo);
      const lane = (item) => serverUp && Boolean(item.dataset);
      // Тот же датасет (и раздел) двумя полосами сразу не читается: обе начали бы с одной строки.
      const busy = (item) => [...active].some((other) => other.dataset === item.dataset && (other.split || '') === (item.split || ''));
      for (;;) {
        while (queue.length && (active.size === 0 || (active.size < LANES && lane(queue[0]) && [...active].every(lane) && !busy(queue[0])))) {
          const item = queue.shift();
          active.add(item);
          readItem(item).finally(() => { active.delete(item); pump(); });
        }
        if (active.size || queue.length) break;
        if (filling && continueFill()) continue;  // очередь дочитана — следующий круг «Под завязку»
        setStatus(fillNote || 'готово — можно добавить ещё', 'run');
        fillNote = '';
        break;
      }
    } catch (error) {
      setStatus(`ошибка: ${error.message}`, 'ask');
    } finally {
      pumping = false;
    }
  }
  // Один источник целиком: файл, датасет или ссылка. Ошибка — только у него («повторить» продолжит с места остановки).
  async function readItem(item) {
    try {
      progress(item, 'читается', item.file ? 0 : item.share || 0);
      item.began = Date.now();
      journal('queue_start', {item: item.id, name: item.name, symbols: lastStats ? lastStats.symbols : 0});
      if (item.file) {
        const flights = [];  // до двух кусков в работе: следующий читается и готовится, пока граф учится
        for (let at = 0; at < item.size; at += CHUNK) {
          while (paused) await new Promise((resolve) => setTimeout(resolve, 200));
          const buffer = await item.file.slice(at, at + CHUNK).arrayBuffer();
          const last = at + CHUNK >= item.size, read = Math.min(item.size, at + CHUNK);
          if (flights.length >= 2) await flights.shift();
          flights.push(call({type: 'chunk', buffer, source: item.id, last}, [buffer]).then((answer) => {
            item.read = read;
            progress(item, `${compact(item.read)} из ${compact(item.size)} байт`);
            setStatus(`читаю «${item.name}» — ${Math.round(100 * item.read / item.size)} %`, 'run');
            show(answer.stats);
          }));
        }
        await Promise.all(flights);
      } else if (item.dataset) {
        await readDataset(item);
      } else {
        const response = await fetch(item.url, {cache: 'no-store'});
        if (!response.ok) throw new Error(`ответ ${response.status}`);
        item.size = Number(response.headers.get('content-length')) || 0;
        const reader = response.body.getReader();
        let parts = [], length = 0;
        const flush = async (last) => {
          const buffer = new Uint8Array(length);
          let offset = 0;
          for (const part of parts) { buffer.set(part, offset); offset += part.length; }
          parts = []; length = 0;
          const answer = await call({type: 'chunk', buffer: buffer.buffer, source: item.id, last}, [buffer.buffer]);
          progress(item, `${compact(item.read)} байт`);
          setStatus(`читаю «${item.name}»${item.size ? ` — ${Math.round(100 * item.read / item.size)} %` : ''}`, 'run');
          show(answer.stats);
        };
        for (;;) {
          while (paused) await new Promise((resolve) => setTimeout(resolve, 200));
          const {done, value} = await reader.read();
          if (done) break;
          parts.push(value); length += value.length; item.read += value.length;
          if (length >= CHUNK) await flush(false);
        }
        await flush(true);
      }
      progress(item, item.dataset ? `готово · ${compact(item.read)} символов` : 'готово', 1);
      journal('queue_done', {item: item.id, name: item.name, read: item.read, unit: item.dataset ? 'символов' : 'байт', seconds: (Date.now() - item.began) / 1000, symbols: lastStats ? lastStats.symbols : 0});
      if (filling && item.fill && item.read === 0) filling.skip.add(item.fill);  // датасет кончился
    } catch (error) {
      // Обрыв сети (лента оборвалась, Hugging Face не ответил вовремя — прогон автора 2026-12-06: проза «Тайги» на 2.7 млн)
      // сам повторяется до трёх раз с места остановки; настоящая ошибка (датасета нет, закрыт) — «повторить» вручную, а в
      // «Под завязку» такой датасет выпадает из кругов.
      const network = /оборвалась|timed out|failed to fetch|networkerror|network/i.test(error.message), retries = item.retries || 0;
      if (network && retries < 3) {
        setStatus(`лента «${item.name}» оборвалась — повторяю с места остановки (${retries + 1} из 3)`, 'pause');
        progress(item, `оборвалась — повтор ${retries + 1} из 3`, item.share || 0);
        journal('queue_retry', {item: item.id, name: item.name, message: error.message, retry: retries + 1});
        await sleep(5000);
        addItem({name: item.name, size: item.size, limit: item.limit ? Math.max(0, item.limit - item.read) : 0, file: item.file, url: item.url,
          dataset: item.dataset, config: item.config, split: item.split, offset: null, fill: item.fill, retries: retries + 1});
        return;
      }
      setStatus(`ошибка: ${error.message}`, 'ask');
      if (filling && item.fill) filling.skip.add(item.fill);
      failed(item, error.message);
    }
  }

  $('file').addEventListener('change', () => { if (service.on) { $('file').value = ''; setStatus('файлы с диска — в режиме «в браузере»; граф на сервере читает датасеты', 'ask'); return; } for (const file of $('file').files) addItem({name: file.name, size: file.size, file}); $('file').value = ''; });
  // Ссылка: датасет Hugging Face (по адресу датасета или «владелец/название») — строки через сервис просмотра; иначе —
  // прямая ссылка на текст. «Не больше N млн символов» — для датасетов.
  function addSource(url, limit, extra = {}) {
    const dataset = datasetOf(url);
    if (service.on) {  // на сервере — только датасеты Hugging Face: читает их сам сервис
      if (!dataset) { setStatus('граф на сервере читает датасеты Hugging Face (ссылка или «владелец/название»); файлы и ссылки на текст — в режиме «в браузере»', 'ask'); return; }
      (started ? Promise.resolve() : start()).then(() => serviceCall('add', Object.assign({label: extra.label || dataset.dataset, limit}, dataset)))
        .catch((error) => setStatus(`ошибка: ${error.message}`, 'ask'));
      return;
    }
    if (dataset) addItem(Object.assign({name: dataset.dataset, size: 0, limit}, dataset, extra));
    else addItem(Object.assign({name: url.split('/').pop() || url, size: 0, url}, extra));
  }
  const limitField = () => Math.max(0, Number($('limit').value.replace(',', '.')) || 0) * 1e6;
  function addLink() {
    const url = $('link').value.trim();
    if (url) addSource(url, limitField());
  }
  $('addLink').addEventListener('click', addLink);

  // Быстрый доступ: датасеты на русском, проверенные 2026-12-06 с токеном (просмотр на Hugging Face работает). Без
  // просмотра — pikabu, ru_stackoverflow, rulm, librusec, ru_news, cc100 — не годятся; закрытые (habr, CulturaX) — с
  // пометкой: у каждого нужно один раз принять условия на его странице. Кнопка — добавить с пределом из поля «не больше»
  // (пусто — preset.limit); датасет продолжается с прочитанного (граф помнит). На кнопке — сколько уже залито.
  // «Под завязку» — все mix-датасеты кругами, пока память графа растёт (см. ниже).
  const TAIGA = 'https://huggingface.co/datasets/cointegrated/taiga_stripped_rest/viewer/default/';
  const PRESETS = [
    {label: '«Война и мир»', link: DEFAULT_LINK, note: 'Толстой, 1.9 млн символов (по ссылке gist)', limit: 0},
    {label: 'cultura_ru_edu', link: 'https://huggingface.co/datasets/deepvk/cultura_ru_edu', note: 'просветительские статьи и новости; доступно ~3 млрд символов (552 тыс. документов)', limit: 100e6, mix: true},
    {label: 'Википедия', link: 'https://huggingface.co/datasets/wikimedia/wikipedia/viewer/20231101.ru/train', note: 'русская Википедия, 1.9 млн статей', limit: 100e6, mix: true},
    {label: 'Викитека', link: 'https://huggingface.co/datasets/wikimedia/wikisource/viewer/20231201.ru/train', note: 'русская Викитека: литература и документы, 373 тыс. текстов, ~5 млрд символов', limit: 100e6, mix: true},
    {label: 'Тайга: проза', link: 'https://huggingface.co/datasets/cointegrated/taiga_stripped_proza', note: 'художественная проза (proza.ru), 1.7 млн текстов', limit: 100e6, mix: true},
    {label: 'Тайга: журналы', link: TAIGA + 'Magazines', note: 'литературные журналы, 39 тыс. текстов, ~780 млн символов', limit: 100e6, mix: true},
    {label: 'Газета.ру', link: 'https://huggingface.co/datasets/IlyaGusev/gazeta', note: 'новости, 61 тыс. статей, ~270 млн символов', limit: 100e6, mix: true},
    {label: 'Lenta.ru', link: 'https://huggingface.co/datasets/zloelias/lenta-ru', note: 'новости, 186 тыс. статей, ~255 млн символов', limit: 100e6, mix: true},
    {label: 'Тайга: Фонтанка', link: TAIGA + 'Fontanka', note: 'новости «Фонтанки», 343 тыс. статей, ~450 млн символов', limit: 100e6, mix: true},
    {label: 'FineWeb-2', link: 'https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/viewer/rus_Cyrl/train', note: 'русский веб, очищенный; 699 млн документов', limit: 100e6, mix: true},
    {label: 'Тайга: субтитры', link: TAIGA + 'Subtitles', note: 'субтитры фильмов — разговорная речь, ~120 млн символов', limit: 100e6, mix: true},
    {label: 'Тайга: соцсети', link: TAIGA + 'social', note: 'посты соцсетей, 804 тыс. записей, ~200 млн символов', limit: 100e6, mix: true},
    {label: 'Диалоги', link: 'https://huggingface.co/datasets/Den4ikAI/russian_dialogues', note: 'реплики диалогов (столбец answer), короткие, ~120 млн символов', limit: 100e6},
    {label: 'mC4', link: 'https://huggingface.co/datasets/allenai/c4/viewer/ru/train', note: 'русский веб, много рекламы, отдаётся медленно (~16 млн символов в минуту); доступно ~2.4 млрд', limit: 100e6},
    {label: '🔒 Хабр', link: 'https://huggingface.co/datasets/IlyaGusev/habr', note: 'статьи Хабра — закрытый: один раз примите условия на странице датасета (вход — ваш токен)', limit: 100e6, gated: true},
    {label: '🔒 CulturaX', link: 'https://huggingface.co/datasets/uonlp/CulturaX/viewer/ru/train', note: 'большой очищенный веб — закрытый: один раз примите условия на странице датасета', limit: 100e6, gated: true},
  ];
  const readChars = new Map();  // «датасет|конфигурация|раздел» → сколько символов из него залито (хранится и в графе)
  const presetKeys = (preset) => {  // ключи «прочитано», относящиеся к кнопке
    const found = datasetOf(preset.link);
    if (!found) return () => false;
    return (key) => (found.config && found.split ? key === `${found.dataset}|${found.config}|${found.split}` : key.startsWith(`${found.dataset}|`));
  };
  const buttons = PRESETS.map((preset) => {
    const button = element('button', `preset${preset.gated ? ' gated' : ''}`, preset.label);
    button.title = `${preset.note}\n${preset.link}\nдобавится ${preset.limit ? `не больше ${compact(preset.limit)} символов (или сколько указано в поле «не больше»)` : 'целиком'}; продолжит с прочитанного`;
    button.addEventListener('click', () => addSource(preset.link, limitField() || preset.limit, {label: preset.label}));
    button.matches = presetKeys(preset);
    return button;
  });
  // Кнопки показывают, что уже залито: «· 150 млн» — столько символов из датасета в графе.
  function refreshPresets() {
    buttons.forEach((button, n) => {
      let chars = 0, rows = 0;
      for (const [key, value] of readChars) if (button.matches(key)) chars += value;
      for (const [key, value] of resumeAt) if (button.matches(key)) rows += value;
      button.textContent = PRESETS[n].label + (chars ? ` · ${compact(chars)}` : rows ? ' · ✓' : '');
      button.classList.toggle('loaded', chars > 0 || rows > 0);
    });
  }
  const addRead = (key, chars) => { readChars.set(key, (readChars.get(key) || 0) + chars); refreshPresets(); };
  $('presets').append(...buttons);
  const mix = element('button', 'preset mix', 'Под завязку');
  const mixed = PRESETS.filter((p) => p.mix);
  // Корпус 2ch (автор 2026-12-06: «все настройки должны быть включены по умолчанию, чтобы я только нажал „под завязку“ и
  // обучение на дваче началось»): 64 доски vladlinv/2ch — текст постов (вложенный столбец), без ссылок-ответов «>>число».
  const BOARDS_2CH = ('b,po,fag,sex,news,dev,mov,wm,wrk,au,pr,s,tv,cg,rf,ftb,psy,sp,ai,mobi,zog,re,fa,soc,me,fiz,mus,sn,diy,biz,spc,mg,hi,hc,w,un,mu,kpop,nvr,' +
    'gg,fet,ga,sci,vape,ukr,t,cc,fg,e,se,h,alco,ya,ph,ussr,old,tr,nf,fem,ho,smo,cute,r34,hg').split(',');
  const TWOCH = BOARDS_2CH.map((board) => ({label: `2ch /${board}/`, dataset: 'vladlinv/2ch', config: board, split: 'train', column: 'posts.list.element.comment.text', dropReplies: true}));
  const corpusIs2ch = () => $('corpus').value === '2ch';
  mix.title = `Круг за кругом одни и те же ${mixed.length} русских датасетов (${mixed.map((p) => p.label).join(', ')}), каждый круг — дальше с прочитанного, `
    + 'без повторов: по 5 / 10 / 25 / 50 / 100 млн символов с датасета за круг (малые / средние / большие / очень большие / огромные таблицы). Останавливается, когда память графа за круг '
    + 'выросла меньше чем на 2 % — таблицы заполнены, дальше граф только забывал бы редкое. Кончившийся или закрытый датасет выпадает. Повторное нажатие — стоп';
  // «Под завязку» (автор 2026-12-06: «чтобы кнопка под завязку набивала русскими датасетами, пока не упрётся в предел
  // выделенной памяти для графа»): круг за кругом все mix-датасеты по шагу, каждый с прочитанного. Таблицы графа
  // фиксированного размера: заполнившись, граф забывает самое редкое, и его память (связи не реже двух раз) почти
  // перестаёт расти — если за круг она выросла меньше чем на 2 %, граф заполнен, круги прекращаются. Кончившийся или
  // закрытый датасет из кругов выпадает. Нажатие во время заполнения — стоп.
  // Символов с датасета за круг: малые, средние, большие, очень большие, огромные, сверхбольшие таблицы. Огромные и
  // сверхбольшие — тоже по 50 млн: при заполненных таблицах граф помнит лучше прочитанное последним — мельче шаг, ровнее смесь.
  const FILL_STEP = [5e6, 10e6, 25e6, 50e6, 50e6, 50e6];
  const FILL_GROWTH = 0.02;
  let filling = null, fillNote = '';  // fillNote — чем кончилось заполнение (показывается, когда очередь дочитана)
  fillInfo = () => (filling ? {round: filling.round, before: filling.before} : null);
  function fillRound() {
    const live = mixed.filter((preset) => !filling.skip.has(preset.link));
    if (!live.length) { stopFill('датасеты кончились или закрыты'); return false; }
    filling.round++;
    filling.before = lastStats ? lastStats.bytes : 0;
    const step = FILL_STEP[Number($('tables').value)] || FILL_STEP[1];
    journal('fill_round', {round: filling.round, step, bytes: filling.before, datasets: live.map((preset) => preset.label), skipped: [...filling.skip]});
    for (const preset of live) addSource(preset.link, step, {fill: preset.link});
    mix.textContent = `Под завязку: круг ${filling.round} — стоп`;
    return true;
  }
  // Очередь дочитана — решить, нужен ли ещё круг.
  function continueFill() {
    const now = lastStats ? lastStats.bytes : 0, growth = filling.before ? (now - filling.before) / filling.before : 1;
    filling.history.push(`круг ${filling.round}: память ${(now / 1048576).toFixed(0)} МБ (${growth >= 0 ? '+' : ''}${(100 * growth).toFixed(1)} %)`);
    if (filling.round >= 2 && growth < FILL_GROWTH) {
      stopFill(`граф заполнен — память ${(now / 1048576).toFixed(0)} МБ, за последний круг выросла на ${(100 * growth).toFixed(1)} %; дальше граф только забывал бы редкое`);
      return false;
    }
    if (filling.round >= 200) { stopFill('200 кругов — хватит'); return false; }
    return fillRound();
  }
  function stopFill(reason) {
    if (!filling) return;
    const history = filling.history;
    filling = null;
    // Ещё не начатые датасеты круга снимаются; читающиеся дочитывают свой шаг (позиции запомнятся).
    for (let n = queue.length - 1; n >= 0; n--) if (queue[n].fill) { progress(queue[n], 'снято', 0); journal('queue_drop', {item: queue[n].id, name: queue[n].name}); queue.splice(n, 1); }
    journal('fill_stop', {reason, history});
    mix.textContent = 'Под завязку';
    fillNote = `«под завязку»: ${reason}`;
    setStatus(fillNote, 'run');
    $('status').title = history.join('\n');
  }
  mix.addEventListener('click', async () => {
    if (service.on) {  // «Под завязку» ведёт сервис — те же датасеты, тот же шаг, то же правило остановки
      try {
        if (service.filling) { await serviceCall('fill', {stop: true}); return; }
        if (!started) await start();
        const datasets = corpusIs2ch() ? TWOCH : mixed.map((preset) => Object.assign({label: preset.label}, datasetOf(preset.link)));
        await serviceCall('fill', {datasets, step: FILL_STEP[Number($('tables').value)] || FILL_STEP[1]});
      } catch (error) { setStatus(`ошибка: ${error.message}`, 'ask'); }
      return;
    }
    if (filling) { stopFill('остановлено'); return; }
    if (corpusIs2ch()) { setStatus('корпус 2ch льётся только через сервис графа (tools/text/graph_service.js) — выберите «на сервере» или русскую смесь', 'ask'); return; }
    filling = {round: 0, before: 0, skip: new Set(), history: []};
    if (!started) start();
    fillRound();
  });
  $('presets').append(mix);
  presetsReady = true;
  refreshPresets();
  $('link').addEventListener('keydown', (event) => { if (event.key === 'Enter') addLink(); });
  $('pause').addEventListener('click', () => { paused = !paused; $('pause').textContent = paused ? 'Продолжить' : 'Пауза'; setStatus(paused ? 'пауза' : 'читаю', paused ? 'pause' : 'run'); });
  window.addEventListener('dragover', (event) => { if (event.dataTransfer && [...event.dataTransfer.types].includes('Files')) event.preventDefault(); });
  window.addEventListener('drop', (event) => { if (!event.dataTransfer || !event.dataTransfer.files.length) return; event.preventDefault(); if (service.on) { setStatus('файлы с диска — в режиме «в браузере»', 'ask'); return; } for (const file of event.dataTransfer.files) addItem({name: file.name, size: file.size, file}); });

  // ------------------------------------------------------------------ проверка
  // Какой граф загружен: код (options.text === 'code') или текст — подпись у «Проверить» и подсказка, если набранного нет
  // в алфавите графа (граф Kotlin русских букв почти не видел: «кра» → «¤¤¤»).
  let graphText = 'text';
  function setGraphText(options) {
    graphText = options && options.text === 'code' ? 'code' : 'text';
    $('graphKind').textContent = graphText === 'code' ? 'граф кода (без нормализации текста)' : 'граф текста';
  }
  const OUTSIDE = '¤ — знак вне алфавита графа: таких знаков граф почти не видел';
  let asked = 0;
  async function probe() {
    if (!started) return;
    const text = $('probe').value, request = ++asked;
    if (!text) { $('answer').replaceChildren(element('span', 'quiet', 'наберите текст')); return; }
    let answer;
    try {
      answer = service.on ? await serviceCall('see', {text, recall: $('recall').value === '1'}) : await call({type: 'see', text, recall: $('recall').value === '1'});
    } catch (error) { return; }
    if (request !== asked) return;
    const tail = text.slice(-40);
    $('answer').replaceChildren(element('span', 'typed', tail), answer.line ? element('span', 'next', answer.line) : element('span', 'quiet', '   молчит — такого граф не знает'));
    if (answer.line && answer.line.includes('¤')) $('answer').append(element('div', 'quiet', `${OUTSIDE}${graphText === 'code' ? ' — загружен граф кода, русского текста в нём почти нет' : ''}`));
    $('answer').title = answer.line ? (answer.recalled ? 'из памяти текста — повтор или слово, уже встречавшееся в набранном' : `ответил слой шириной ${answer.width}`) : '';
    clearTimeout(probeTimer);  // в журнал — набранное, на котором автор остановился
    probeTimer = setTimeout(() => journal('probe', {text: text.slice(-80), answer: answer.line, width: answer.recalled ? 'память текста' : answer.width}), 800);
  }
  let probeTimer = 0;
  $('probe').addEventListener('input', probe);

  // ------------------------------------------------------------------ граф слова
  // Набираемое слово в центре; слева — что граф знает перед ним, справа — продолжения, на глубину ползунка, через пробелы
  // и знаки (автор 2026-12-06: «убери „до пробела“, делай ползунок, который будет регулировать глубину»); узлы слабее
  // порога скрыты («показывай узлы с высоким рейтингом, с низким — скрывай»). Цвет связи — ширина слоя (красный — узкий,
  // фиолетовый — широкий), толщина — счёт. Нажатие на узел слева — справа продолжения от этой левой строки.
  const LAYER_COLOR = {0: '#5f6772', 1: '#e5534b', 3: '#f47b47', 5: '#f99a1c', 7: '#e3c02a', 9: '#5cc15a', 11: '#2bb3b3', 13: '#4b9fe0', 15: '#8f83ea', 17: '#c07ae6'};
  const SVG_NS = 'http://www.w3.org/2000/svg';
  let wordLeft = null, wordWord = '', wordTimer = 0, wordAsked = 0;
  const wordView = {k: 1, tx: 0, ty: 0, drag: null, moved: false};
  function scheduleWord() { clearTimeout(wordTimer); wordTimer = setTimeout(wordGraph, 250); }
  async function wordGraph() {
    if (!started) return;
    const text = $('probe').value, share = Number($('wordShare').value) / 100, depth = Number($('wordDepth').value), request = ++wordAsked;
    const args = {type: 'word', text, share, top: 5, depth, nodes: 40, whole: $('wordWhole').checked};  // на сторону — 40 узлов поровну по уровням (сильнейшие), у узла — до 5; whole — по всему набранному
    if (wordLeft !== null) args.leftText = wordLeft;
    let result;
    try { result = service.on ? await serviceCall('word', args) : (await call(args)).result; } catch (error) { $('wordNote').textContent = `граф слова: ${error.message}`; return; }
    if (request !== wordAsked) return;
    const key = result.whole ? Array.from(result.word).slice(0, 16).join('') : result.word;  // по всему полю: левая строка — к началу набранного
    if (key !== wordWord) { wordWord = key; if (wordLeft !== null) { wordLeft = null; scheduleWord(); return; } }
    drawWord(result, true);
  }
  function svgEl(tag, attrs, text) {
    const e = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs || {})) if (v !== null && v !== undefined) e.setAttribute(k, v);  // null — атрибута нет
    if (text !== undefined) e.textContent = text;
    return e;
  }
  const glyph = (ch) => ({' ': '␣', '\n': '⏎', '\t': '⇥'}[ch] || ch);
  const visible = (s) => s.replace(/\n/g, '⏎').replace(/\t/g, '⇥');
  function drawWord(r, refit) {
    const view = $('wordView'), DX = 34, DY = 15, fmt = (n) => Math.round(n).toLocaleString('ru-RU');
    view.replaceChildren();
    if (!r.word) { $('wordNote').textContent = 'наберите текст — граф покажет, что он знает слева и справа от набираемого слова'; return; }
    if (!r.left || Array.isArray(r.left) || !r.right) { $('wordNote').textContent = 'сервис графа — прежней версии (граф слова до пробела): перезапустите сервис'; return; }
    r.leftText = r.leftText ?? null;
    // по всему полю: в центре — всё набранное (длинное — начало … конец), в подписях — начало (слева) и конец (справа)
    const chars = Array.from(r.word), long = chars.length > 40;
    const core = r.word.trim() ? visible(r.word) : glyph(r.word);
    const shown = r.whole && long ? `${visible(chars.slice(0, 16).join(''))} … ${visible(chars.slice(-20).join(''))}` : core;
    const leftCore = r.whole && chars.length > 10 ? `${visible(chars.slice(0, 10).join(''))}…` : core;
    const rightCore = r.whole && chars.length > 10 ? `…${visible(chars.slice(-10).join(''))}` : core;
    // само набранное — цепочка узлов, по узлу на символ (автор 2026-12-06: «само слово тоже делай как цепочку узлов»):
    // выбранная левая строка — бледными узлами впереди; длинное — первые 12 … последние 20; ветки слева цепляются к первому
    // узлу, справа — к последнему
    // куски набранного — от развилки до развилки (cuts — места, где граф ветвится; без них — по символу)
    const GAPC = 8, centreNodes = [], coreChars = Array.from(r.word), cutAt = new Set(r.cuts || coreChars.map((_, i) => i));
    const corePieces = [];
    coreChars.forEach((ch, i) => { if (!i || cutAt.has(i)) corePieces.push({text: '', from: i}); corePieces[corePieces.length - 1].text += ch; });
    if (r.leftText !== null) centreNodes.push({text: r.leftText, muted: true});
    if (r.whole && coreChars.length > 40) {  // длинное — куски первых 12 символов … куски последних 20
      for (const p of corePieces) if (p.from < 12) centreNodes.push({text: Array.from(p.text).slice(0, 12 - p.from).join('')});
      centreNodes.push({text: '…', gap: true});
      const tail = coreChars.length - 20;
      for (const p of corePieces) { const end = p.from + Array.from(p.text).length; if (end > tail) centreNodes.push({text: Array.from(p.text).slice(Math.max(0, tail - p.from)).join('')}); }
    } else for (const p of corePieces) centreNodes.push({text: p.text});
    for (const n of centreNodes) n.w2 = n.gap ? 6 : Array.from(n.text).length > 1 ? 7 + 3.4 * Array.from(n.text).length : 8;
    const half = (centreNodes.reduce((sum, n) => sum + 2 * n.w2, 0) + GAPC * (centreNodes.length - 1)) / 2;
    // Цепочки с известным началом и концом — одним узлом-куском (автор 2026-12-06: «склеивать только те, о которых мы
    // знаем, что цепочка имеет начало и конец, как на картинке», «склеивать во время обучения нельзя — может склеиться
    // слишком рано»): после развилки (или у слова) — подряд узлы с одним показанным продолжением до следующей развилки
    // (≥ 2 продолжений); цепочка, упёршаяся в предел глубины или узлов, не склеивается — её конец неизвестен.
    let pieces = 0;
    const compress = (node, side) => {
      node.kids = node.kids.map((first) => {
        const steps = [first];
        let end = first;
        while (end.kids.length === 1) { end = end.kids[0]; steps.push(end); }
        if (steps.length >= 2 && end.kids.length >= 2) {
          const text = steps.map((x) => x.ch);
          const piece = {ch: (side > 0 ? text : text.slice().reverse()).join(''), piece: true, c: first.c, w: first.w, kids: end.kids, hidden: end.hidden, hiddenSum: end.hiddenSum,
            steps: steps.map((x) => ({ch: x.ch, c: x.c, w: x.w})), innerHidden: steps.slice(0, -1).reduce((n, x) => n + x.hidden, 0)};
          pieces++;
          compress(piece, side);
          return piece;
        }
        compress(first, side);
        return first;
      });
    };
    compress(r.left, -1); compress(r.right, 1);
    // раскладка: листья подряд, узел — посередине детей; по горизонтали — по ширине узлов (кусок шире буквы); подписи
    // листьев — в колонке за самыми дальними узлами стороны
    const GAP = 18, label = (node) => Array.from(node.ch).map(glyph).join(''), halfW = (node) => (node.piece ? 7 + 3.4 * Array.from(node.ch).length : 7);
    let slot = 0, count = 0, farthest = 0;
    const place = (node, depth, side, path, x) => {
      Object.assign(node, {depth, side, path, x});
      farthest = Math.max(farthest, Math.abs(x) + node.w2);
      const ys = [];
      for (const kid of node.kids) {
        kid.w2 = halfW(kid);
        place(kid, depth + 1, side, side > 0 ? path + kid.ch : kid.ch + path, x + side * (node.w2 + GAP + kid.w2));
        ys.push(kid.y); count++;
      }
      if (!ys.length) ys.push(slot++ * DY);
      node.y = (Math.min(...ys) + Math.max(...ys)) / 2;
    };
    r.left.w2 = half; r.right.w2 = half;
    place(r.left, 0, -1, '', 0); const lShift = r.left.y, leftCount = count, leftFar = farthest;
    slot = 0; count = 0; farthest = 0; place(r.right, 0, 1, '', 0); const rShift = r.right.y, rightCount = count, rightFar = farthest;
    let maxCount = 1;
    const scan = (n) => { for (const k of n.kids) { maxCount = Math.max(maxCount, k.c); scan(k); } };
    scan(r.left); scan(r.right);
    const thick = (c) => 0.7 + 5 * Math.log1p(c) / Math.log1p(maxCount);
    const curve = (x1, y1, x2, y2) => { const xm = (x1 + x2) / 2; return `M${x1},${y1} C${xm},${y1} ${xm},${y2} ${x2},${y2}`; };
    const edges = svgEl('g'), nodes = svgEl('g');
    const labelX = (side) => side * ((side > 0 ? rightFar : leftFar) + 18);
    const draw = (node, px, py, shift) => {
      const side = node.side;
      for (const kid of node.kids) {
        const x = kid.x, y = kid.y - shift, color = LAYER_COLOR[kid.w] || LAYER_COLOR[0], w2 = kid.w2;
        const full = side > 0 ? `${rightCore}${visible(kid.path)}` : `${visible(kid.path)}|${leftCore}`;
        const path = svgEl('path', {class: 'edge', d: curve(px, py, x - side * w2, y), stroke: color, 'stroke-width': thick(kid.c)});
        path.append(svgEl('title', {}, `${full}: счёт ${fmt(kid.c)}, слой ${kid.w}`));
        edges.append(path);
        const isPick = side < 0, on = isPick && wordLeft === kid.path;
        const g = svgEl('g', {class: `${isPick ? 'pick' : ''}${on ? ' on' : ''}`});
        if (kid.piece) g.append(svgEl('rect', {class: 'nd', x: x - w2, y: y - 8, width: 2 * w2, height: 16, rx: 6, stroke: color}), svgEl('text', {x, y, 'text-anchor': 'middle'}, label(kid)));
        else g.append(svgEl('circle', {class: 'nd', cx: x, cy: y, r: 7, stroke: color}), svgEl('text', {x, y, 'text-anchor': 'middle'}, glyph(kid.ch)));
        const inside = kid.piece ? `\nкусок — цепочка без развилок от развилки до развилки: ${kid.steps.map((x) => `${glyph(x.ch)} ${fmt(x.c)}`).join(' · ')}${kid.innerHidden ? `; внутри скрыто слабых ответвлений: ${kid.innerHidden}` : ''}` : '';
        g.append(svgEl('title', {}, `${full}: счёт ${fmt(kid.c)}, слой ${kid.w}${inside}${kid.cut === 'depth' ? ' — дальше глубина ползунка' : kid.cut === 'nodes' ? ' — дальше не раскрыто (слишком много узлов)' : ''}${isPick ? '\nнажмите — справа продолжения от этой строки' : ''}`));
        if (kid.hidden) {  // скрытые слабые продолжения — мелко у узла, подробности — в подсказке
          const more = svgEl('text', {class: 'hid', x: x + side * (w2 + 2), y: y - 9, 'text-anchor': side > 0 ? 'start' : 'end'}, `+${kid.hidden}`);
          more.append(svgEl('title', {}, `скрыто ${kid.hidden} слабых продолжений (счёт ${fmt(kid.hiddenSum)})`));
          nodes.append(more);
        }
        if (!kid.kids.length) {
          const lx = labelX(side);
          if (Math.abs(lx - x) > w2 + 6) edges.append(svgEl('path', {d: `M${x + side * (w2 + 1)},${y} L${lx - side * 4},${y}`, stroke: 'var(--line-strong)', 'stroke-width': 1, 'stroke-dasharray': '2 3', fill: 'none'}));
          const label = svgEl('text', {x: lx, y, 'text-anchor': side > 0 ? 'start' : 'end'});
          label.append(svgEl('tspan', {}, `${full} `), svgEl('tspan', {class: 'lbl'}, fmt(kid.c)));
          g.append(label);
        }
        if (isPick) g.addEventListener('click', () => { if (wordView.moved) return; wordLeft = wordLeft === kid.path ? null : kid.path; scheduleWord(); });
        nodes.append(g);
        draw(kid, x + side * w2, y, shift);
      }
    };
    draw(r.left, -half, 0, lShift);
    draw(r.right, half, 0, rShift);
    for (const [root, side] of [[r.left, -1], [r.right, 1]]) if (root.hidden) {
      const more = svgEl('text', {class: 'hid', x: side * (half + 4), y: -16, 'text-anchor': side > 0 ? 'start' : 'end'}, `+${root.hidden}`);
      more.append(svgEl('title', {}, `скрыто ${root.hidden} слабых ${side > 0 ? 'продолжений' : 'символов слева'} (счёт ${fmt(root.hiddenSum)})`));
      nodes.append(more);
    }
    const box = svgEl('g');
    let cx = -half;
    centreNodes.forEach((n, i) => {
      const x = cx + n.w2;
      if (i) box.append(svgEl('line', {x1: cx - GAPC, y1: 0, x2: cx, y2: 0, stroke: 'var(--accent)', 'stroke-width': 2, 'stroke-dasharray': n.gap || centreNodes[i - 1].gap ? '2 3' : null, opacity: n.muted ? 0.5 : 1}));
      cx += 2 * n.w2 + GAPC;
      if (n.gap) { box.append(svgEl('text', {x, y: 0, 'text-anchor': 'middle'}, '…')); return; }
      const g = svgEl('g', {opacity: n.muted ? 0.55 : 1}), shownText = Array.from(n.text).map(glyph).join('');
      if (Array.from(n.text).length > 1) g.append(svgEl('rect', {x: x - n.w2, y: -9, width: 2 * n.w2, height: 18, rx: 7, fill: 'var(--card)', stroke: 'var(--accent)', 'stroke-width': 1.8, 'stroke-dasharray': n.muted ? '2 2' : null}));
      else g.append(svgEl('circle', {cx: x, cy: 0, r: 8, fill: 'var(--card)', stroke: 'var(--accent)', 'stroke-width': 1.8, 'stroke-dasharray': n.muted ? '2 2' : null}));
      g.append(svgEl('text', {x, y: 0, 'text-anchor': 'middle', style: 'font-weight:700'}, shownText));
      g.append(svgEl('title', {}, n.muted ? 'выбранная левая строка' : `набранное: кусок «${visible(n.text)}» — от развилки до развилки (граф внутри куска не ветвится)`));
      box.append(g);
    });
    view.append(edges, nodes, box);
    const typedWord = ($('probe').value.match(graphText === 'code' ? /[\p{L}\p{N}_]*$/u : /[\p{L}\p{N}]*$/u) || [''])[0];
    const outside = r.whole ? r.word.includes('¤') : Array.from(typedWord).length > Array.from(r.word).length;
    $('wordNote').textContent = `${r.whole ? 'по всему полю' : 'по последнему слову'}; узлов: слева ${leftCount}, справа ${rightCount}; склеено цепочек: ${pieces}; глубина ${r.depth}` +
      (r.whole && chars.length > 16 ? ' · слева — что перед началом набранного (окно 17 накрывает его первые символы)' : '') +
      (r.leftText !== null ? ` · слева выбрано «${visible(r.leftText)}»` : '') +
      (outside ? ` · в набранном есть знаки вне алфавита графа${graphText === 'code' ? ' (граф кода)' : ''} — для графа это «¤»` : '');
    if (refit) fitWord();
  }
  function applyWord() { $('wordView').setAttribute('transform', `translate(${wordView.tx},${wordView.ty}) scale(${wordView.k})`); }
  function fitWord() {
    const svg = $('wordGraph'), box = $('wordView').getBBox(), W = svg.clientWidth, H = svg.clientHeight;
    if (!box.width || !W) return;
    wordView.k = Math.min(W / (box.width + 40), H / (box.height + 30), 1.6);
    wordView.tx = W / 2 - (box.x + box.width / 2) * wordView.k; wordView.ty = H / 2 - (box.y + box.height / 2) * wordView.k;
    applyWord();
  }
  $('wordGraph').addEventListener('wheel', (event) => {
    event.preventDefault();
    const rect = $('wordGraph').getBoundingClientRect(), x = event.clientX - rect.left, y = event.clientY - rect.top, f = Math.exp(-event.deltaY * 0.0015);
    wordView.tx = x - (x - wordView.tx) * f; wordView.ty = y - (y - wordView.ty) * f; wordView.k *= f; applyWord();
  }, {passive: false});
  $('wordGraph').addEventListener('mousedown', (event) => { wordView.drag = {x: event.clientX, y: event.clientY, tx: wordView.tx, ty: wordView.ty}; wordView.moved = false; $('wordGraph').classList.add('drag'); });
  window.addEventListener('mousemove', (event) => {
    if (!wordView.drag) return;
    const dx = event.clientX - wordView.drag.x, dy = event.clientY - wordView.drag.y;
    if (Math.abs(dx) + Math.abs(dy) > 3) wordView.moved = true;
    wordView.tx = wordView.drag.tx + dx; wordView.ty = wordView.drag.ty + dy; applyWord();
  });
  window.addEventListener('mouseup', () => { if (!wordView.drag) return; wordView.drag = null; $('wordGraph').classList.remove('drag'); setTimeout(() => { wordView.moved = false; }, 0); });
  $('wordFit').addEventListener('click', fitWord);

  // Иерархия (уровень 3; автор 2026-12-06: «по мере обучения создаются всё более высокие уровни»): по слоям — сколько кусков
  // прошло, средняя длина, разных; сильнейшие куски вообще и от 3 букв (␣ — пробел, ⏎ — перевод строки).
  async function loadHierarchy() {
    const note = $('hierNote'), box = $('hierTable');
    try {
      // 3000 сильнейших кусков каждого слоя — для уровней абстракции; в таблицу — первые
      const data = service.on ? await serviceCall('hier', {top: 3000}) : await call({type: 'hier', top: 3000});
      box.textContent = '';
      if (!data.layers || !data.layers.length) { note.textContent = 'иерархии нет: у графа прежний кодировщик (окна) или граф пуст'; return; }
      const at = `на ${compact(data.symbols)} символов`;
      note.textContent = ` ${at}, ${new Date().toLocaleTimeString()}`;
      const show = (text) => text.replace(/ /g, '␣').replace(/\n/g, '⏎');
      const levels = sizing.hierarchyLevels(data.layers);
      if (charts && charts.levels) charts.levels.push(data.symbols, HIER_LEVELS.map((level) => levels.levels[level] || 0));
      // события: уровень появился (из двух склеенных — новый склеенный) или исчез (разрезали)
      const example = (level) => { const u = levels.examples.find((e) => e.level === level); return u ? ` — «${show(u.text)}» = ${(u.parts || []).map((p) => `«${show(p)}»`).join(' + ')}` : ''; };
      if (!hierLast) hierEvents.unshift(`${at}: уровни сейчас — ${Object.keys(levels.levels).sort((a, b) => a - b).join(', ')} (высший ${levels.maxLevel})`);
      else for (const level of HIER_LEVELS) {
        const before = hierLast.levels[level] || 0, now = levels.levels[level] || 0;
        if (!before && now) hierEvents.unshift(`${at}: появился уровень ${level}${example(level)}`);
        if (before && !now) hierEvents.unshift(`${at}: уровень ${level} исчез — его куски разрезаны`);
      }
      hierLast = levels;
      const table = element('table', 'hier');
      const head = element('tr');
      for (const title of ['ширина', 'кусков прошло', 'средняя длина', 'разных', 'этажи: средняя длина составного (частей)', 'уровни (разных кусков)', 'сильнейшие от 3 букв (сила)']) head.append(element('th', '', title));
      table.append(head);
      for (const layer of data.layers) {
        const row = element('tr'), mine = levels.perLayer.find((l) => l.width === layer.width) || {levels: {}};
        const floors = (layer.floors || []).filter((f) => f.closed).map((f) => `${f.floor}: ${f.length < 10 ? f.length.toFixed(1) : Math.round(f.length)} (${f.parts.toFixed(1)})`).join(' · ');
        row.append(element('td', '', String(layer.width)), element('td', '', compact(layer.closed)), element('td', '', layer.length.toFixed(1)), element('td', '', compact(layer.kinds)),
          element('td', '', floors || '—'),
          element('td', '', Object.entries(mine.levels).map(([level, n]) => `${level}: ${n}`).join(' · ')),
          element('td', '', (layer.long || []).slice(0, 10).map((u) => `«${show(u.text)}» ${compact(u.count)}`).join(' · ')));
        table.append(row);
      }
      box.append(table);
      const top = element('div', 'muted', 'Высшие уровни сейчас (кусок = его части): ' + levels.examples.slice(0, 10)
        .map((u) => `уровень ${u.level}: «${show(u.text)}» (сила ${compact(u.count)}, слой ${u.width}${u.floor ? `, этаж ${u.floor}` : ''}) = ${(u.parts || []).map((p) => `«${show(p)}»`).join(' + ')}`).join(' ; '));
      const events = element('div', 'muted', `События уровней: ${hierEvents.slice(0, 30).join(' ; ')}`);
      box.append(top, events);
    } catch (error) { note.textContent = ` не получилось: ${error.message}`; }
  }
  $('hierRefresh').addEventListener('click', loadHierarchy);
  setInterval(() => { if (document.visibilityState === 'visible' && service.on) loadHierarchy(); }, 60000);
  $('wordShare').addEventListener('input', () => { $('wordShareText').textContent = `${$('wordShare').value} %`; scheduleWord(); });
  $('wordDepth').addEventListener('input', () => { $('wordDepthText').textContent = $('wordDepth').value; scheduleWord(); });
  $('wordWhole').addEventListener('change', () => { wordLeft = null; scheduleWord(); });
  $('probe').addEventListener('input', scheduleWord);
  // Курсор в поле — сервис перестаёт лить куски в граф (15 с после последнего запроса): очередь дообучается, пока
  // набирают, и ответы идут без ожидания (иначе первый ответ ждал 12–14 с).
  const quiet = () => { if (service.on) serviceCall('quiet', {}).catch(() => {}); };
  $('probe').addEventListener('focus', quiet);
  $('probe').addEventListener('keydown', () => { if (!quiet.at || Date.now() - quiet.at > 10000) { quiet.at = Date.now(); quiet(); } });

  // Размер таблиц в списке — по введённым слоям (таблица на ключ — 12 байт; у 9 слоёв памяти вдвое больше, чем у 5).
  // По умолчанию (автор 2026-12-06, «делай всё, что точно»): мелкая нарезка 1·3·5·…·17 и большие таблицы.
  const sizing = graphEngine();
  // ширины слоёв графа по его настройкам (у «сторон» — как заданы, без слоя ширины 1: он только основание вложения)
  const chartWidths = (options) => sizing.layerRadii(options).map((r) => 2 * r + 1);
  function tableSizes() {
    const widths = ($('widths').value.match(/\d+/g) || ['1']).map(Number), radii = sizing.layerRadii({widths, coder: 'sides'});
    const packed = $('packed').value === '1', nodes = $('nodeTables').value === '1';
    [...$('tables').options].forEach((option, scale) => {
      // новый граф — кодировщик «стороны»: связи угадывания, три таблицы связей L, M, R и куски на слой, этажи иерархии
      const hierarchy = 3 * 32 * 2 ** (17 + Math.min(5, scale)) + 12 * 2 ** (17 + Math.min(5, scale)) + 4 * (2 * 32 + 12) * 2 ** (15 + Math.min(4, scale));
      const bytes = radii.reduce((sum, r) => sum + (packed && r >= 2 ? 8 : 12) * 2 ** sizing.edgeBits(r, scale, 'sides') + (nodes ? 12 * 2 ** sizing.nodeBits(r, scale, 'sides') : 0) + hierarchy, 0);
      const edges = radii.filter((r) => r >= 2).length * 0.6 * 2 ** sizing.edgeBits(2, scale);
      option.textContent = `${['малые', 'средние', 'большие', 'очень большие', 'огромные', 'сверхбольшие'][scale]}${scale === 5 ? ', только на сервере' : ''} (~${bytes >= 2 ** 30 ? `${(bytes / 2 ** 30).toFixed(1)} ГБ` : `${Math.round(bytes / 2 ** 20)} МБ`}, до ${compact(edges)} связей)`;
    });
    // сверхбольшие (~8 ГБ) — только для графа на сервере
    $('tables').options[5].hidden = !service.on;
    if (!service.on && $('tables').value === '5') $('tables').value = '4';
    const sieved = radii.filter((r) => r >= 2).length;  // сито — у слоёв шире 3, 2^25 отпечатков по 2 байта
    $('sieve').options[1].textContent = `есть (+${Math.round(sieved * 2 ** 26 / 2 ** 20)} МБ)`;
  }
  $('widths').addEventListener('input', tableSizes);
  $('packed').addEventListener('change', tableSizes);
  $('nodeTables').addEventListener('change', tableSizes);
  tableSizes();

  // Из адреса: ?link=… (по умолчанию «Война и мир»; можно и датасет Hugging Face), ?limit=млн символов, ?auto=1 — сразу
  // добавить ссылку.
  const query = new URLSearchParams(location.search);
  $('link').value = query.get('link') || DEFAULT_LINK;
  if (query.get('limit')) $('limit').value = query.get('limit');
  if (query.get('auto') === '1') addLink();
})();
