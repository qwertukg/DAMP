// Дашборд текста DAMP: набранный текст → память книги → достраивание и зажжённые точки карт уровней.
// Сервер — client/dashboard/text_server.py. Цвет уровня: красный — узкое окно, фиолетовый — широкое.
(() => {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const input = $('input'), ghost = $('ghost'), rows = $('rows'), maps = $('maps'), tip = $('tip');
  const SHOWN = {' ': '␣', '\n': '⏎', '\f': '␌', '\t': '⇥'};
  const shown = (symbol) => SHOWN[symbol] || symbol;
  const LABELS = 10;  // у стольких сильнейших зажжённых точек карты подписан их кусок текста
  let model = null, levels = [], sight = null, asked = 0, drawn = 0;
  let offered = '';  // продолжение главной строки, как оно показано: его вставляет Tab

  const bytes = (text) => Uint8Array.from(atob(text), (c) => c.charCodeAt(0)).buffer;
  const rgba = (colour, alpha) => `rgba(${colour[0]},${colour[1]},${colour[2]},${Math.max(0, Math.min(1, alpha)).toFixed(3)})`;
  // Цвет слоя детекторов: фиолетовый — слой 0, самые широкие поля, красный — последний слой, самые узкие.
  const layerColour = (layer, layers, alpha) => `hsla(${(layers > 1 ? 271 * (1 - layer / (layers - 1)) : 271).toFixed(0)},100%,64%,${Math.max(0, Math.min(1, alpha)).toFixed(3)})`;
  const element = (tag, className, text) => { const e = document.createElement(tag); if (className) e.className = className; if (text !== undefined) e.textContent = text; return e; };
  // Цвет символа точки: тона идут через золотой угол — у соседних номеров алфавита разные цвета.
  const symbolColour = (label, light) => `hsl(${(label * 137.508) % 360}, 60%, ${light}%)`;

  // ------------------------------------------------------------------ модель: книга и карты уровней
  async function load() {
    const fetching = performance.now();
    model = await (await fetch('/api/model')).json();
    const fetched = performance.now();
    $('status').textContent = `${model.book}: ${model.symbols.toLocaleString('ru')} символов, ${model.alphabet} разных; порог зажигания точки ${model.lit_floor === undefined ? model.lambda : model.lit_floor}`;
    levels = model.levels.map((level, number) => ({
      ...level, number,
      y: new Int16Array(bytes(level.y)), x: new Int16Array(bytes(level.x)),
      labels: new Int16Array(bytes(level.labels)), places: new Int32Array(bytes(level.places)),
      detectorY: new Float32Array(bytes(level.detector_y)), detectorX: new Float32Array(bytes(level.detector_x)),
      detectorRadius: new Float32Array(bytes(level.detector_radius)), detectorLayer: new Int16Array(bytes(level.detector_layer)),
      reach: Math.max(1, Math.round(level.keyhole * model.reach)),
    }));
    $('legend').replaceChildren(...levels.flatMap((level) => {
      const chip = element('span', 'chip'); chip.style.background = rgba(level.colour, 1);
      return [chip, document.createTextNode(`${level.name} · окно ${level.keyhole}`)];
    }));
    rows.replaceChildren();
    maps.replaceChildren();
    for (const level of levels) {
      level.nameCell = element('div', 'name', `${level.name} · окно ${level.keyhole}`);
      level.nameCell.style.color = rgba(level.colour, 1);
      level.statCell = element('div', 'stat', '—');
      level.branchCell = element('div', 'branches');
      rows.append(level.nameCell, level.statCell, level.branchCell);
      const card = element('section', 'card map');
      level.title = element('h2');
      level.frame = element('div', 'frame');
      level.canvas = element('canvas');
      level.frame.append(level.canvas);
      card.append(level.title, level.frame);
      maps.append(card);
      level.cellOf = new Int32Array(level.rows * level.columns).fill(-1);
      for (let p = 0; p < level.points; p++) level.cellOf[level.y[p] * level.columns + level.x[p]] = p;
      level.canvas.addEventListener('mousemove', (event) => hover(level, event));
      level.canvas.addEventListener('mouseleave', () => { tip.hidden = true; });
      level.canvas.addEventListener('wheel', (event) => zoom(level, event), {passive: false});
      level.canvas.addEventListener('pointerdown', (event) => drag(level, event));
      level.canvas.addEventListener('dblclick', () => { level.view = null; fitView(level); paintMap(level); });
    }
    layout();
    // Мерки загрузки для замеров: получение и разбор модели, подготовка карт (точки, фон).
    window.dampTextLoad = {model: fetched - fetching, maps: performance.now() - fetched,
      points: levels.reduce((sum, level) => sum + level.points, 0)};
    // Сравнение двух текстов: поля можно заполнить из адреса (?first=…&second=…).
    const query = new URLSearchParams(location.search);
    pairFirst.value = query.get('first') || ''; pairSecond.value = query.get('second') || '';
    compare();
    const preset = new URLSearchParams(location.search).get('text');
    if (preset !== null) { input.value = preset; input.setSelectionRange(preset.length, preset.length); }
    input.focus();
    ask();
  }

  // Карта показывается через окно просмотра: view.scale — пикселей экрана на ячейку, view.x, view.y — ячейка в левом
  // верхнем углу. Сначала видна вся карта; колесо приближает к курсору, перетаскивание двигает, двойной щелчок —
  // снова вся карта. Фон (все точки цветом своего последнего символа) рисуется один раз в своём разрешении.
  function layout() {
    for (const level of levels) {
      const box = level.frame.getBoundingClientRect();
      const side = Math.max(160, Math.floor(Math.min(box.width, box.height)));
      level.canvas.width = side;
      level.canvas.height = side;
      if (!level.base) {
        const unit = Math.max(1, Math.min(8, Math.floor(2048 / Math.max(level.columns, level.rows))));
        const base = element('canvas'); base.width = level.columns * unit; base.height = level.rows * unit;
        const pen = base.getContext('2d');
        pen.fillStyle = '#000'; pen.fillRect(0, 0, base.width, base.height);
        // Ячейки фона без зазоров: зазор в пиксель на уменьшенной карте складывался в клетчатый муар. Границы ячеек
        // рисуются поверх, когда карта приближена (paintMap).
        const colours = new Map(), gap = 0;
        for (let p = 0; p < level.points; p++) {
          const label = level.labels[p];
          if (!colours.has(label)) colours.set(label, symbolColour(label, 13));
          pen.fillStyle = colours.get(label);
          pen.fillRect(level.x[p] * unit, level.y[p] * unit, unit - gap, unit - gap);
        }
        level.base = base;
        level.unit = unit;
      }
      fitView(level);
    }
    paintMaps();
  }

  // Масштаб «вся карта» и границы окна просмотра: карта не уезжает за край, маленькая — стоит посередине.
  function fitView(level) {
    const side = level.canvas.width;
    level.fit = side / Math.max(level.columns, level.rows);
    if (!level.view) level.view = {scale: level.fit, x: 0, y: 0};
    const view = level.view;
    view.scale = Math.max(level.fit, Math.min(48, view.scale));
    for (const [axis, cells] of [['x', level.columns], ['y', level.rows]]) {
      const seen = side / view.scale;
      view[axis] = cells <= seen ? (cells - seen) / 2 : Math.max(0, Math.min(cells - seen, view[axis]));
    }
  }

  function zoom(level, event) {
    event.preventDefault();
    const box = level.canvas.getBoundingClientRect(), view = level.view, old = view.scale;
    const mx = (event.clientX - box.left) * level.canvas.width / box.width;
    const my = (event.clientY - box.top) * level.canvas.height / box.height;
    view.scale = Math.max(level.fit, Math.min(48, old * (event.deltaY < 0 ? 1.3 : 1 / 1.3)));
    view.x += mx / old - mx / view.scale;  // ячейка под курсором остаётся под курсором
    view.y += my / old - my / view.scale;
    fitView(level);
    paintMap(level);
    hover(level, event);
  }

  function drag(level, event) {
    if (event.button !== 0) return;
    const start = {x: event.clientX, y: event.clientY, vx: level.view.x, vy: level.view.y};
    const box = level.canvas.getBoundingClientRect(), ratio = level.canvas.width / box.width;
    level.canvas.setPointerCapture(event.pointerId);
    level.canvas.style.cursor = 'grabbing';
    const move = (next) => {
      level.view.x = start.vx - (next.clientX - start.x) * ratio / level.view.scale;
      level.view.y = start.vy - (next.clientY - start.y) * ratio / level.view.scale;
      fitView(level);
      paintMap(level);
    };
    const stop = () => {
      level.canvas.removeEventListener('pointermove', move);
      level.canvas.style.cursor = '';
    };
    level.canvas.addEventListener('pointermove', move);
    level.canvas.addEventListener('pointerup', stop, {once: true});
    level.canvas.addEventListener('pointercancel', stop, {once: true});
  }

  // ------------------------------------------------------------------ запрос на каждое изменение текста или курсора
  let lastText = null;
  async function ask(final = false) {
    if (!model) return;
    const text = input.value.slice(0, input.selectionStart);
    if (text === lastText && !final) return;
    lastText = text;
    const number = ++asked;
    const started = performance.now();
    const answer = await (await fetch('/api/see', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text: text.slice(-256), final})})).json();
    if (number < drawn || !answer.ok) { if (!answer.ok) $('note').textContent = answer.error; return; }
    drawn = number;
    sight = {text, ms: answer.ms, round: performance.now() - started, known: answer.known || null, levels: answer.levels.map((level) => ({
      ...level, lit: new Int32Array(bytes(level.lit)), values: new Float32Array(bytes(level.values)),
      fired: new Int32Array(bytes(level.fired)), firedLevels: new Float32Array(bytes(level.fired_levels)),
    }))};
    paint();
    document.body.dataset.ready = '1';
  }
  for (const name of ['input', 'keyup', 'click', 'select', 'focus']) input.addEventListener(name, () => ask());
  // Tab — принять ближайшее продолжение: показанное в главной строке вставляется на место курсора (автор 2026-12-05).
  // Вставляется только продолжение, посчитанное для нынешнего текста перед курсором; фокус поля Tab не уводит.
  input.addEventListener('keydown', (event) => {
    if (event.key !== 'Tab' || event.shiftKey || event.ctrlKey || event.altKey || event.metaKey) return;
    event.preventDefault();
    if (!offered || !sight || sight.text !== input.value.slice(0, input.selectionStart)) return;
    const text = offered;
    offered = '';
    input.focus();
    // insertText сохраняет отмену (Ctrl+Z) в поле; где его нет — прямая вставка.
    if (!document.execCommand('insertText', false, text)) {
      input.setRangeText(text, input.selectionStart, input.selectionEnd, 'end');
      input.dispatchEvent(new Event('input'));
    }
    ask();
  });
  window.addEventListener('resize', layout);

  // Сравнение двух текстов (автор 2026-12-05): по уровням — косинусное сходство кодов окон, которые кончаются в конце
  // каждого текста (§2.2.4); в скобках — общие единицы и число единиц в каждом коде.
  const pairFirst = $('first'), pairSecond = $('second');
  let compared = 0;
  async function compare() {
    if (!model) return;
    const number = ++compared;
    if (!pairFirst.value || !pairSecond.value) { $('closeness').replaceChildren(element('span', 'muted', 'введите оба текста')); return; }
    const answer = await (await fetch('/api/compare', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({first: pairFirst.value, second: pairSecond.value})})).json();
    if (number !== compared) return;
    if (!answer.ok) { $('closeness').replaceChildren(element('span', 'muted', answer.error)); return; }
    $('closeness').replaceChildren(...answer.levels.map((item, n) => {
      const level = levels[n], cell = element('span');
      const name = element('span', 'name', `${level.name} · окно ${level.keyhole}`);
      name.style.color = rgba(level.colour, 1);
      cell.append(name, element('span', 'value', item.similarity.toFixed(2)),
        element('span', 'muted', `(общих ${item.shared} из ${item.first} и ${item.second})`));
      return cell;
    }));
    window.dampTextCompare = answer.levels;
    layout();  // карточка могла сменить высоту — карты занимают остаток
  }
  pairFirst.addEventListener('input', compare);
  pairSecond.addEventListener('input', compare);

  // Прозрачность символа продолжения: доля голосов × сила совпадения уровня × убывание с расстоянием до дальности уровня.
  const opacity = (level, answer, strength, step) => strength * answer.activation * Math.max(0, 1 - step / level.reach);

  function paint() {
    const started = performance.now();
    paintGhost();
    paintRows();
    paintMaps();
    const drawing = performance.now() - started;
    const lit = sight.levels.map((level) => level.lit.length).join(' / ');
    const fired = sight.levels.map((level) => level.fired.length).join(' / ');
    // Правило «узнанный отрезок»: сколько последних символов набранного память знает; меньше нужного — она молчит.
    const known = sight.known && sight.known.typed
      ? `узнано у курсора ${sight.known.after} из ${sight.known.typed} символов${sight.known.silent ? ' — память молчит: такого в книге нет' : ''} · `
      : '';
    $('note').textContent = `${known}отклик памяти ${sight.ms.toFixed(0)} мс (с дорогой ${sight.round.toFixed(0)} мс) · отрисовка ${drawing.toFixed(0)} мс · зажжено точек по уровням: ${lit} · сработало детекторов: ${fired}`;
    // Мерки страницы для замеров: отклик памяти, дорога до страницы, отрисовка, число зажжённых точек.
    window.dampTextStats = {count: (window.dampTextStats ? window.dampTextStats.count : 0) + 1, text: sight.text,
      server: sight.ms, round: sight.round, paint: drawing, lit: sight.levels.map((level) => level.lit.length),
      fired: sight.levels.map((level) => level.fired.length)};
  }

  // Главная строка: продолжение самого уверенного уровня (при равенстве — более широкого). Цвет символа — самый узкий
  // уровень, чьё первое продолжение совпадает с показанным до этого символа включительно: ближние символы знают и
  // узкие окна, дальние — только широкие.
  function paintGhost() {
    const typed = Array.from(sight.text).slice(-56).map((symbol) => symbol === '\n' ? '⏎' : symbol).join('');
    const parts = [element('span', 'typed', typed), element('span', 'caret')];
    let accepted = '';
    let provider = -1, score = 0;
    for (let n = levels.length - 1; n >= 0; n--) {
      const branch = sight.levels[n].continuations[0];
      const value = branch ? opacity(levels[n], sight.levels[n], branch.strength[0], 0) : 0;
      if (value > score + 1e-9) { score = value; provider = n; }
    }
    if (provider >= 0) {
      const tops = sight.levels.map((level) => level.continuations[0] || null);
      // Строка — продолжение уверенного уровня; дальше её достраивают более широкие уровни, если начинают так же:
      // узкое окно знает ближние символы, широкое — что идёт потом.
      const line = tops[provider].symbols.map((symbol, step) => ({symbol, from: provider, step}));
      for (let n = provider + 1; n < levels.length; n++) {
        const own = tops[n];
        if (!own || own.symbols.length <= line.length || !line.every((item, step) => own.symbols[step] === item.symbol)) continue;
        for (let step = line.length; step < own.symbols.length; step++) line.push({symbol: own.symbols[step], from: n, step});
      }
      const alive = levels.map(() => true);
      for (const item of line) {
        for (let n = 0; n < levels.length; n++) alive[n] = alive[n] && tops[n] !== null && tops[n].symbols[item.step] === item.symbol;
        const narrow = alive.indexOf(true);
        const colour = levels[narrow >= 0 ? narrow : item.from].colour;
        const value = opacity(levels[item.from], sight.levels[item.from], tops[item.from].strength[item.step], item.step);
        if (value < 0.04) break;  // дальше продолжение уже не видно: строка и вставка по Tab кончаются здесь
        const span = element('span', '', shown(item.symbol));
        span.style.color = rgba(colour, 0.12 + 0.88 * value);
        parts.push(span);
        accepted += item.symbol;
      }
    }
    offered = accepted;
    if (accepted) parts.push(element('span', 'key', 'Tab ↹'));
    ghost.replaceChildren(...parts);
  }

  function paintRows() {
    const typed = Array.from(sight.text);
    levels.forEach((level, n) => {
      const answer = sight.levels[n];
      level.statCell.textContent = `сходство ${answer.best.toFixed(2)}${answer.full ? '' : ' (вхождение)'} · мест ${answer.voters.toLocaleString('ru')}${sight.known ? ` · узнано ${answer.span}` : ''} · точек ${answer.lit.length}${level.detectors ? ` · детекторов ${answer.fired.length}` : ''}`;
      const parts = [];
      const tail = typed.slice(-level.keyhole).map(shown).join('');
      answer.continuations.forEach((branch, index) => {
        if (index) parts.push(element('span', 'sep', '   ·   '));
        parts.push(element('span', 'tail', tail));
        branch.symbols.forEach((symbol, step) => {
          const value = opacity(level, answer, branch.strength[step], step);
          if (value < 0.04) return;
          const span = element('span', '', shown(symbol));
          span.style.color = rgba(level.colour, 0.12 + 0.88 * value);
          span.title = `доля голосов ${branch.strength[step].toFixed(2)}`;
          parts.push(span);
        });
      });
      if (!parts.length) parts.push(element('span', 'tail', tail ? tail + '  — память молчит' : '—'));
      level.branchCell.replaceChildren(...parts);
    });
  }

  // Карта уровня: фон — точки цветом своего последнего символа; зажжённые точки — цветом уровня, яркость — активация;
  // сработавшие детекторы над картой (§6.5) — круги их полей.
  function paintMaps() { levels.forEach((level) => paintMap(level)); }

  function paintMap(level) {
    const pen = level.canvas.getContext('2d'), side = level.canvas.width;
    const view = level.view, scale = view.scale;
    pen.setTransform(1, 0, 0, 1, 0, 0);
    pen.fillStyle = '#000'; pen.fillRect(0, 0, side, side);
    pen.imageSmoothingEnabled = scale < level.unit;  // уменьшенная карта сглаживается, приближенная — чёткие ячейки
    pen.setTransform(scale / level.unit, 0, 0, scale / level.unit, -view.x * scale, -view.y * scale);
    pen.drawImage(level.base, 0, 0);
    pen.setTransform(1, 0, 0, 1, 0, 0);
    if (scale >= 8) {  // приближенная карта: тонкие границы ячеек
      pen.strokeStyle = 'rgba(0,0,0,0.55)'; pen.lineWidth = 1;
      pen.beginPath();
      for (let column = Math.ceil(view.x); column * scale - view.x * scale < side; column++) {
        const at = Math.round((column - view.x) * scale) + 0.5;
        pen.moveTo(at, 0); pen.lineTo(at, side);
      }
      for (let row = Math.ceil(view.y); row * scale - view.y * scale < side; row++) {
        const at = Math.round((row - view.y) * scale) + 0.5;
        pen.moveTo(0, at); pen.lineTo(side, at);
      }
      pen.stroke();
    }
    const answer = sight ? sight.levels[level.number] : null;
    const count = answer ? answer.lit.length : 0;
    const fired = level.detectors ? `, детекторов сработало ${answer ? answer.fired.length : 0} из ${level.detectors.toLocaleString('ru')}` : '';
    const zoomed = scale > level.fit * 1.01 ? ` · ×${(scale / level.fit).toFixed(1)}` : '';
    // Карту зажигает код одной позиции — последней, чьё окно целиком внутри набранного (окна на весь текст и по центру).
    const back = !answer || answer.lit_back === undefined || answer.lit_back === 0 ? ''
      : answer.lit_back < 0 ? ' (окно ещё не заполнено набранным)' : ` (код позиции за ${answer.lit_back} симв. до курсора)`;
    level.title.innerHTML = '';
    level.title.append(document.createTextNode(`${level.name} · окно ${level.keyhole} `),
      element('span', '', `— ${level.points.toLocaleString('ru')} точек из ${level.distinct.toLocaleString('ru')} кодов, на карте ${(100 * level.covered).toFixed(0)} % книги; зажжено ${count}${back}${fired}${zoomed}`));
    level.title.style.color = rgba(level.colour, 1);
    level.title.title = 'колесо — приблизить, тянуть — двигать, двойной щелчок — вся карта';
    level.lit = new Map();
    if (!answer) return;
    const floor0 = model.lit_floor === undefined ? model.lambda : model.lit_floor, span = Math.max(1e-9, 1 - floor0);
    const size = Math.max(scale, 2.5);  // на уменьшенной карте зажжённая точка не мельче 2.5 пикселя
    const order = Array.from(answer.lit.keys()).sort((a, b) => answer.values[a] - answer.values[b]);
    const exact = [];
    for (const k of order) {
      const p = answer.lit[k], value = Math.max(0, (answer.values[k] - floor0) / span);
      level.lit.set(p, answer.values[k]);
      const left = (level.x[p] + 0.5 - view.x) * scale - size / 2, top = (level.y[p] + 0.5 - view.y) * scale - size / 2;
      if (left < -size || top < -size || left > side || top > side) continue;
      pen.fillStyle = rgba(level.colour, 0.3 + 0.7 * value);
      pen.fillRect(left, top, size, size);
      if (value > 0.98) exact.push([left, top]);
    }
    // Точное совпадение обведено белым; на уменьшенной карте — кружком, чтобы его было видно.
    pen.strokeStyle = '#fff'; pen.lineWidth = 1;
    for (const [left, top] of exact) {
      if (size >= 6) pen.strokeRect(left - 1.5, top - 1.5, size + 3, size + 3);
      else { pen.beginPath(); pen.arc(left + size / 2, top + size / 2, 5, 0, 2 * Math.PI); pen.stroke(); }
    }
    // Сработавшие детекторы (§6.5): круг поля линией в 1 пиксель. Цвет — слой детектора (фиолетовый — самые широкие поля,
    // красный — самые узкие), яркость — уровень активации детектора над порогом μ_d.
    const layers = level.detector_thresholds.length, floor = model.detector_threshold;
    pen.lineWidth = 1;
    for (let k = 0; k < answer.fired.length; k++) {
      const d = answer.fired[k], radius = Math.max(level.detectorRadius[d] * scale, 3);
      const cx = (level.detectorX[d] + 0.5 - view.x) * scale, cy = (level.detectorY[d] + 0.5 - view.y) * scale;
      if (cx < -radius || cy < -radius || cx > side + radius || cy > side + radius) continue;
      const strength = Math.min(1, (answer.firedLevels[k] - floor) / Math.max(1e-9, 1 - floor));
      pen.strokeStyle = layerColour(level.detectorLayer[d], layers, 0.45 + 0.55 * strength);
      pen.beginPath(); pen.arc(cx, cy, radius, 0, 2 * Math.PI); pen.stroke();
    }
    // Подписи сильнейших зажжённых точек в окне просмотра: их кусок текста.
    pen.font = '12px Consolas, monospace'; pen.textBaseline = 'middle';
    const taken = [];
    for (const k of order.slice().reverse()) {
      if (taken.length >= LABELS) break;
      const p = answer.lit[k], text = level.tails[p], width = pen.measureText(text).width + 6;
      const cx = (level.x[p] + 0.5 - view.x) * scale, cy = (level.y[p] + 0.5 - view.y) * scale;
      if (cx < 0 || cy < 0 || cx > side || cy > side) continue;
      let left = cx + size / 2 + 4;
      const top = Math.max(0, Math.min(side - 16, cy - 8));
      if (left + width > side) left = cx - size / 2 - width - 4;
      if (taken.some((box) => left < box[0] + box[2] && box[0] < left + width && top < box[1] + 16 && box[1] < top + 16)) continue;
      taken.push([left, top, width]);
      pen.fillStyle = 'rgba(8,10,13,0.86)'; pen.fillRect(left, top, width, 16);
      pen.fillStyle = '#fff'; pen.fillText(text, left + 3, top + 8);
    }
  }

  function hover(level, event) {
    const box = level.canvas.getBoundingClientRect(), view = level.view;
    const column = Math.floor(view.x + (event.clientX - box.left) * level.canvas.width / box.width / view.scale);
    const row = Math.floor(view.y + (event.clientY - box.top) * level.canvas.height / box.height / view.scale);
    const p = (row >= 0 && row < level.rows && column >= 0 && column < level.columns) ? level.cellOf[row * level.columns + column] : -1;
    if (p < 0) { tip.hidden = true; return; }
    const value = level.lit && level.lit.get(p);
    tip.textContent = `«${level.tails[p]}»\nмест в книге: ${level.places[p]}` + (value !== undefined ? `\nактивация ${value.toFixed(2)}` : '');
    tip.style.left = `${Math.min(event.clientX + 14, innerWidth - 260)}px`;
    tip.style.top = `${event.clientY + 14}px`;
    tip.hidden = false;
  }

  load().catch((error) => { $('status').textContent = `ошибка: ${error}`; });
})();
