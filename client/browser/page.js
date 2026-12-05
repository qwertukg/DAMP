// Пробная страница «нечёткий поиск в браузере»: текст по ссылке (или с диска) → память в потоке счёта (worker.js,
// engine.js) → достраивание набранного и сравнение двух текстов. Сервера счёта нет: страницу и текст отдаёт любой
// раздатчик файлов. Вид и правила — как у страницы client/dashboard/static/text.js, без карт.
(() => {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const input = $('input'), ghost = $('ghost'), rows = $('rows');
  const SHOWN = {' ': '␣', '\n': '⏎', '\f': '␌', '\t': '⇥'};
  const shown = (symbol) => SHOWN[symbol] || symbol;
  const element = (tag, className, text) => { const e = document.createElement(tag); if (className) e.className = className; if (text !== undefined) e.textContent = text; return e; };
  const number = (value) => value.toLocaleString('ru');
  const DEFAULT_LINK = 'book/DAML_rus.txt', DEFAULT_WIDTHS = '1 2 3 4 8 9 16 27 32';
  const TAIL = 256;  // символов набранного текста перед курсором, которые идут в память

  // Цвет уровня: красный — узкое окно, фиолетовый — широкое (тон 0…271°).
  const colour = (place, count, alpha = 1) => `hsla(${(count > 1 ? 271 * place / (count - 1) : 0).toFixed(0)},76%,53%,${Math.max(0, Math.min(1, alpha)).toFixed(3)})`;
  const levelName = (width) => (width <= 2 ? 'буквы' : width <= 4 ? 'слоги' : 'слова');

  const worker = new Worker('worker.js');
  const waiting = new Map();
  let sent = 0;
  // Запрос потоку счёта; progress(шаг) — ход построения памяти.
  function call(message, progress) {
    const id = ++sent;
    return new Promise((resolve, reject) => {
      waiting.set(id, {resolve, reject, progress});
      worker.postMessage(Object.assign({id}, message));
    });
  }
  worker.onmessage = (event) => {
    const message = event.data, asked = waiting.get(message.id);
    if (!asked) return;
    if (message.type === 'progress') { if (asked.progress) asked.progress(message.step); return; }
    waiting.delete(message.id);
    if (message.type === 'failed') asked.reject(new Error(message.error)); else asked.resolve(message);
  };

  let levels = [], sight = null, asked = 0, drawn = 0, offered = '', lastText = null, ready = false;

  // ------------------------------------------------------------------------------------------ загрузка текста
  async function build(raw, source, loadMs) {
    ready = false;
    document.body.dataset.ready = '0';
    const widths = ($('widths').value.match(/\d+/g) || []).map(Number);
    $('status').textContent = `${source}: кодирую…`;
    const started = performance.now();
    let answer;
    try {
      answer = await call({type: 'build', raw, widths}, (step) => { $('status').textContent = `${source}: ${step}…`; });
    } catch (error) {
      $('status').textContent = `ошибка: ${error.message}`;
      return;
    }
    const summary = answer.summary, whole = performance.now() - started;
    levels = summary.levels.map((level, place) => Object.assign({place, name: levelName(level.width)}, level));
    $('status').textContent = `${source}: ${number(summary.symbols)} символов, ${summary.alphabet} разных`;
    const codes = levels.reduce((sum, level) => sum + level.distinct, 0);
    $('built').textContent = `чтение текста ${loadMs.toFixed(0)} мс · нормализация ${(1000 * summary.seconds.normalise).toFixed(0)} мс · кодирование и индекс `
      + `${(1000 * summary.seconds.levels).toFixed(0)} мс · всего с передачей в поток ${whole.toFixed(0)} мс · разных кодов ${number(codes)} · память индекса ${(summary.bytes / 1048576).toFixed(1)} МБ`
      + ` (${(summary.bytes / Math.max(1, summary.symbols)).toFixed(0)} байт на символ)`;
    const head = element('tr');
    for (const title of ['уровень', 'слои окон', 'разных кодов', 'единиц в коде', 'записей индекса', 'память, МБ', 'счёт, мс']) head.append(element('th', '', title));
    $('table').replaceChildren(head, ...levels.map((level) => {
      const row = element('tr');
      const name = element('td', '', `${level.name} · окно ${level.width}`);
      name.style.color = colour(level.place, levels.length); name.style.fontWeight = 600;
      row.append(name, element('td', '', level.fields.join(' · ')), element('td', '', number(level.distinct)), element('td', '', level.onesMean.toFixed(1)),
        element('td', '', number(level.postings)), element('td', '', (level.bytes / 1048576).toFixed(1)), element('td', '', (1000 * level.seconds).toFixed(0)));
      return row;
    }));
    $('legend').replaceChildren(...levels.flatMap((level) => {
      const chip = element('span', 'chip'); chip.style.background = colour(level.place, levels.length);
      return [chip, document.createTextNode(`${level.name} · окно ${level.width}`)];
    }));
    rows.replaceChildren();
    for (const level of levels) {
      level.nameCell = element('div', 'name', `${level.name} · окно ${level.width}`);
      level.nameCell.style.color = colour(level.place, levels.length);
      level.statCell = element('div', 'stat', '—');
      level.branchCell = element('div', 'branches');
      rows.append(level.nameCell, level.statCell, level.branchCell);
    }
    window.dampBrowserBuilt = {summary, loadMs, whole};
    ready = true;
    lastText = null;
    await Promise.all([ask(), compare()]);
    document.body.dataset.ready = '1';
  }

  async function loadLink() {
    const link = $('link').value.trim();
    if (!link) return;
    $('status').textContent = `${link}: читаю…`;
    const started = performance.now();
    let raw;
    try {
      const response = await fetch(link, {cache: 'no-store'});
      if (!response.ok) throw new Error(`ответ ${response.status}`);
      raw = new TextDecoder('utf-8').decode(await response.arrayBuffer());
    } catch (error) {
      $('status').textContent = `не удалось прочитать ссылку (${error.message}): файл должен быть текстом UTF-8, а его сервер — разрешать чтение со страницы`;
      return;
    }
    await build(raw, link.split('/').pop() || link, performance.now() - started);
  }
  $('load').addEventListener('click', loadLink);
  $('link').addEventListener('keydown', (event) => { if (event.key === 'Enter') loadLink(); });
  $('widths').addEventListener('keydown', (event) => { if (event.key === 'Enter') loadLink(); });
  $('file').addEventListener('change', async () => {
    const file = $('file').files[0];
    if (!file) return;
    const started = performance.now();
    const raw = new TextDecoder('utf-8').decode(await file.arrayBuffer());
    await build(raw, file.name, performance.now() - started);
  });

  // ------------------------------------------------------------------------------------------ набранный текст
  async function ask() {
    if (!ready) return;
    const text = input.value.slice(0, input.selectionStart);
    if (text === lastText) return;
    lastText = text;
    const request = ++asked, started = performance.now();
    let answer;
    try { answer = await call({type: 'see', text: text.slice(-TAIL)}); } catch (error) { $('note').textContent = `ошибка: ${error.message}`; return; }
    if (request < drawn || !answer.sight) return;
    drawn = request;
    sight = {text, ms: answer.sight.ms, round: performance.now() - started, levels: answer.sight.levels};
    const painting = performance.now();
    paintGhost();
    paintRows();
    const drawing = performance.now() - painting;
    $('note').textContent = `отклик памяти ${sight.ms.toFixed(1)} мс (с дорогой до потока счёта ${sight.round.toFixed(1)} мс) · отрисовка ${drawing.toFixed(1)} мс`;
    window.dampBrowserStats = {count: (window.dampBrowserStats ? window.dampBrowserStats.count : 0) + 1, text, memory: sight.ms, round: sight.round, paint: drawing};
  }
  for (const name of ['input', 'keyup', 'click', 'select', 'focus']) input.addEventListener(name, () => ask());
  // Tab — принять ближайшее продолжение: показанное в главной строке вставляется на место курсора.
  input.addEventListener('keydown', (event) => {
    if (event.key !== 'Tab' || event.shiftKey || event.ctrlKey || event.altKey || event.metaKey) return;
    event.preventDefault();
    if (!offered || !sight || sight.text !== input.value.slice(0, input.selectionStart)) return;
    const text = offered;
    offered = '';
    input.focus();
    if (!document.execCommand('insertText', false, text)) {
      input.setRangeText(text, input.selectionStart, input.selectionEnd, 'end');
      input.dispatchEvent(new Event('input'));
    }
    ask();
  });

  // Прозрачность символа продолжения: доля голосов × сила совпадения уровня × убывание с расстоянием до дальности уровня.
  const opacity = (level, answer, strength, step) => strength * answer.activation * Math.max(0, 1 - step / level.reach);

  // Главная строка: продолжение самого уверенного уровня (при равенстве — более широкого); дальше её достраивают более
  // широкие уровни, если начинают так же. Цвет символа — самый узкий уровень, чьё первое продолжение совпадает с
  // показанным до этого символа включительно.
  function paintGhost() {
    const typed = Array.from(sight.text).slice(-56).map((symbol) => (symbol === '\n' ? '⏎' : symbol)).join('');
    const parts = [element('span', 'typed', typed), element('span', 'caret')];
    let accepted = '', provider = -1, score = 0;
    for (let n = levels.length - 1; n >= 0; n--) {
      const branch = sight.levels[n].continuations[0];
      const value = branch ? opacity(levels[n], sight.levels[n], branch.strength[0], 0) : 0;
      if (value > score + 1e-9) { score = value; provider = n; }
    }
    if (provider >= 0) {
      const tops = sight.levels.map((level) => level.continuations[0] || null);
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
        const value = opacity(levels[item.from], sight.levels[item.from], tops[item.from].strength[item.step], item.step);
        if (value < 0.04) break;  // дальше продолжение уже не видно: строка и вставка по Tab кончаются здесь
        const span = element('span', '', shown(item.symbol));
        span.style.color = colour(narrow >= 0 ? narrow : item.from, levels.length, 0.12 + 0.88 * value);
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
      level.statCell.textContent = `сходство ${answer.best.toFixed(2)}${answer.full ? '' : ' (вхождение)'} · мест ${number(answer.voters)}`;
      const parts = [];
      const tail = typed.slice(-level.width).map(shown).join('');
      answer.continuations.forEach((branch, place) => {
        if (place) parts.push(element('span', 'sep', '   ·   '));
        parts.push(element('span', 'tail', tail));
        branch.symbols.forEach((symbol, step) => {
          const value = opacity(level, answer, branch.strength[step], step);
          if (value < 0.04) return;
          const span = element('span', '', shown(symbol));
          span.style.color = colour(level.place, levels.length, 0.12 + 0.88 * value);
          span.title = `доля голосов ${branch.strength[step].toFixed(2)}`;
          parts.push(span);
        });
      });
      if (!parts.length) parts.push(element('span', 'tail', tail ? tail + '  — память молчит' : '—'));
      level.branchCell.replaceChildren(...parts);
    });
  }

  // ------------------------------------------------------------------------------------------ сравнение двух текстов
  let compared = 0;
  async function compare() {
    if (!ready) return;
    const request = ++compared;
    if (!$('first').value || !$('second').value) { $('closeness').replaceChildren(element('span', 'muted', 'введите оба текста')); return; }
    let answer;
    try { answer = await call({type: 'compare', first: $('first').value.slice(-TAIL), second: $('second').value.slice(-TAIL)}); } catch (error) { return; }
    if (request !== compared || !answer.levels) return;
    $('closeness').replaceChildren(...answer.levels.map((item, n) => {
      const cell = element('span'), name = element('span', 'name', `${levels[n].name} · окно ${item.width}`);
      name.style.color = colour(n, levels.length);
      cell.append(name, element('span', 'value', item.similarity.toFixed(2)), element('span', 'muted', `(общих ${item.shared} из ${item.first} и ${item.second})`));
      return cell;
    }));
    window.dampBrowserCompare = answer.levels;
  }
  $('first').addEventListener('input', compare);
  $('second').addEventListener('input', compare);

  // ------------------------------------------------------------------------------------------ начало
  // Из адреса: ?book=ссылка на текст, ?widths=1,2,4, ?text=набранное, ?first=…&second=… — два текста для сравнения.
  const query = new URLSearchParams(location.search);
  $('link').value = query.get('book') || DEFAULT_LINK;
  $('widths').value = (query.get('widths') || DEFAULT_WIDTHS).replace(/[^\d]+/g, ' ').trim();
  $('first').value = query.get('first') || '';
  $('second').value = query.get('second') || '';
  if (query.get('text') !== null) { input.value = query.get('text'); input.setSelectionRange(input.value.length, input.value.length); }
  input.focus();
  loadLink();
})();
