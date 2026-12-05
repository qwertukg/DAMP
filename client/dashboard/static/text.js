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

  const bytes = (text) => Uint8Array.from(atob(text), (c) => c.charCodeAt(0)).buffer;
  const rgba = (colour, alpha) => `rgba(${colour[0]},${colour[1]},${colour[2]},${Math.max(0, Math.min(1, alpha)).toFixed(3)})`;
  const element = (tag, className, text) => { const e = document.createElement(tag); if (className) e.className = className; if (text !== undefined) e.textContent = text; return e; };
  // Цвет символа точки: тона идут через золотой угол — у соседних номеров алфавита разные цвета.
  const symbolColour = (label, light) => `hsl(${(label * 137.508) % 360}, 60%, ${light}%)`;

  // ------------------------------------------------------------------ модель: книга и карты уровней
  async function load() {
    model = await (await fetch('/api/model')).json();
    $('status').textContent = `${model.book}: ${model.symbols.toLocaleString('ru')} символов, ${model.alphabet} разных; порог зажигания λ = ${model.lambda}`;
    levels = model.levels.map((level, number) => ({
      ...level, number,
      y: new Int16Array(bytes(level.y)), x: new Int16Array(bytes(level.x)),
      labels: new Int16Array(bytes(level.labels)), places: new Int32Array(bytes(level.places)),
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
    }
    layout();
    const preset = new URLSearchParams(location.search).get('text');
    if (preset !== null) { input.value = preset; input.setSelectionRange(preset.length, preset.length); }
    input.focus();
    ask();
  }

  // Размер карт под окно: ячейка — целое число пикселей; фон карты рисуется один раз.
  function layout() {
    for (const level of levels) {
      const box = level.frame.getBoundingClientRect();
      const cell = Math.max(2, Math.floor(Math.min(box.width / level.columns, box.height / level.rows)));
      level.cell = cell;
      level.canvas.width = level.columns * cell;
      level.canvas.height = level.rows * cell;
      const base = element('canvas'); base.width = level.canvas.width; base.height = level.canvas.height;
      const pen = base.getContext('2d');
      pen.fillStyle = '#000'; pen.fillRect(0, 0, base.width, base.height);
      for (let p = 0; p < level.points; p++) {
        pen.fillStyle = symbolColour(level.labels[p], 13);
        pen.fillRect(level.x[p] * cell, level.y[p] * cell, cell - (cell > 3 ? 1 : 0), cell - (cell > 3 ? 1 : 0));
      }
      level.base = base;
    }
    paintMaps();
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
    sight = {text, ms: answer.ms, round: performance.now() - started, levels: answer.levels.map((level) => ({
      ...level, lit: new Int32Array(bytes(level.lit)), values: new Float32Array(bytes(level.values)),
    }))};
    paint();
    document.body.dataset.ready = '1';
  }
  for (const name of ['input', 'keyup', 'click', 'select', 'focus']) input.addEventListener(name, () => ask());
  window.addEventListener('resize', layout);

  // Прозрачность символа продолжения: доля голосов × сила совпадения уровня × убывание с расстоянием до дальности уровня.
  const opacity = (level, answer, strength, step) => strength * answer.activation * Math.max(0, 1 - step / level.reach);

  function paint() {
    paintGhost();
    paintRows();
    paintMaps();
    const lit = sight.levels.map((level) => level.lit.length).join(' / ');
    $('note').textContent = `отклик памяти ${sight.ms.toFixed(0)} мс (с дорогой ${sight.round.toFixed(0)} мс) · зажжено точек по уровням: ${lit}`;
  }

  // Главная строка: продолжение самого уверенного уровня (при равенстве — более широкого). Цвет символа — самый узкий
  // уровень, чьё первое продолжение совпадает с показанным до этого символа включительно: ближние символы знают и
  // узкие окна, дальние — только широкие.
  function paintGhost() {
    const typed = Array.from(sight.text).slice(-56).map((symbol) => symbol === '\n' ? '⏎' : symbol).join('');
    const parts = [element('span', 'typed', typed), element('span', 'caret')];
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
        if (value < 0.04) continue;
        const span = element('span', '', shown(item.symbol));
        span.style.color = rgba(colour, 0.12 + 0.88 * value);
        parts.push(span);
      }
    }
    ghost.replaceChildren(...parts);
  }

  function paintRows() {
    const typed = Array.from(sight.text);
    levels.forEach((level, n) => {
      const answer = sight.levels[n];
      level.statCell.textContent = `сходство ${answer.best.toFixed(2)}${answer.full ? '' : ' (вхождение)'} · мест ${answer.voters.toLocaleString('ru')} · точек ${answer.lit.length}`;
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

  // Карта уровня: фон — точки цветом своего последнего символа; зажжённые точки — цветом уровня, яркость — активация.
  function paintMaps() {
    levels.forEach((level, n) => {
      const pen = level.canvas.getContext('2d');
      pen.drawImage(level.base, 0, 0);
      const answer = sight ? sight.levels[n] : null;
      const count = answer ? answer.lit.length : 0;
      level.title.innerHTML = '';
      level.title.append(document.createTextNode(`${level.name} · окно ${level.keyhole} `),
        element('span', '', `— ${level.points.toLocaleString('ru')} точек из ${level.distinct.toLocaleString('ru')} кодов, на карте ${(100 * level.covered).toFixed(0)} % книги; зажжено ${count}`));
      level.title.style.color = rgba(level.colour, 1);
      level.lit = new Map();
      if (!answer) return;
      const cell = level.cell, span = 1 - model.lambda;
      const order = Array.from(answer.lit.keys()).sort((a, b) => answer.values[a] - answer.values[b]);
      for (const k of order) {
        const p = answer.lit[k], value = (answer.values[k] - model.lambda) / span;
        level.lit.set(p, answer.values[k]);
        pen.fillStyle = rgba(level.colour, 0.3 + 0.7 * value);
        pen.fillRect(level.x[p] * cell, level.y[p] * cell, cell, cell);
        if (value > 0.98) { pen.strokeStyle = '#fff'; pen.lineWidth = 1; pen.strokeRect(level.x[p] * cell - 1.5, level.y[p] * cell - 1.5, cell + 3, cell + 3); }
      }
      // Подписи сильнейших зажжённых точек: их кусок текста.
      pen.font = '12px Consolas, monospace'; pen.textBaseline = 'middle';
      const taken = [];
      for (const k of order.slice().reverse()) {
        if (taken.length >= LABELS) break;
        const p = answer.lit[k], text = level.tails[p], width = pen.measureText(text).width + 6;
        let left = level.x[p] * cell + cell + 3, top = level.y[p] * cell + cell / 2 - 8;
        if (left + width > level.canvas.width) left = level.x[p] * cell - width - 3;
        if (taken.some((box) => left < box[0] + box[2] && box[0] < left + width && top < box[1] + 16 && box[1] < top + 16)) continue;
        taken.push([left, top, width]);
        pen.fillStyle = 'rgba(8,10,13,0.86)'; pen.fillRect(left, top, width, 16);
        pen.fillStyle = '#fff'; pen.fillText(text, left + 3, top + 8);
      }
    });
  }

  function hover(level, event) {
    const box = level.canvas.getBoundingClientRect();
    const column = Math.floor((event.clientX - box.left) / box.width * level.columns);
    const row = Math.floor((event.clientY - box.top) / box.height * level.rows);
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
