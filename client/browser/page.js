// Страница «нечёткий поиск по книге» (браузерная версия — основная рабочая): книга по ссылке (или с диска) → память в
// потоке счёта (engine.js: книга и адреса её слов) → достраивание набранного в обе стороны и сравнение двух текстов.
// Сервера нет вовсе: страница открывается и с диска (двойной щелчок по index.html), и с любого раздатчика файлов. Ответ
// памяти — как у страницы с картами (client/dashboard/static/text.js; правило «узнанный отрезок» и правило молчания
// совпадают с Python бит в бит), карт здесь нет; начало набранного и исправление набранного по книге — только здесь.
// Вид страницы перерисован под нынешнее состояние (автор 2026-12-06: «нормально перерисуй UI/UX, он должен отражать
// текущее состояние»): сверху книга и память, главное — набор и строка ответа, ниже уровни и сравнение. Прежние режимы
// окон (на сетке текста, у курсора) со страницы убраны и остались только в адресе: ?windows=text | cursor.
(() => {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const input = $('input'), ghost = $('ghost'), rows = $('rows');
  const SHOWN = {' ': '␣', '\n': '⏎', '\f': '␌', '\t': '⇥'};
  const shown = (symbol) => SHOWN[symbol] || symbol;
  const element = (tag, className, text) => { const e = document.createElement(tag); if (className) e.className = className; if (text !== undefined) e.textContent = text; return e; };
  const number = (value) => value.toLocaleString('ru');
  // Текст по умолчанию — «Война и мир» (TEXT_BOOK_PATH из client/config.toml; автор 2026-12-05: «по умолчанию теперь
  // для всего используй этот текст: warandpeace.txt»), по ссылке, которую дал автор (gist, сервер разрешает чтение со
  // страниц); не загрузилась (нет интернета) — страница просит выбрать файл (автор 2026-12-05: «грузить ваш gist по
  // ссылке. если нет — просить выбрать файл»). tools/text/browser_trial.py открывает страницу со своей копией: ?book=.
  // Уровни по умолчанию — 1, 2, 4, 16: на них окна по центру проверены на «Войне и мире» (память готова за 1 с, 4 МБ —
  // книга и адреса её слов, — отклик 40–130 мс); девять уровней (1 2 3 4 8 9 16 27 32) можно вписать в поле: адреса слов
  // одни на все.
  const DEFAULT_LINK = 'https://gist.githubusercontent.com/romaklimenko/c95f3a864828f7f034b7a33d1676e420/raw/55f9027799b5b3c67e2f7cb3d6a7154f707ff08a/warandpeace.txt';
  const DEFAULT_WIDTHS = '1 2 4 16';
  const DEFAULT_GATE = 5;  // DampText.DEFAULTS.gate: страница движок не грузит (он в потоке счёта)
  const TAIL = 256;  // символов каждого из двух сравниваемых текстов, которые идут в память
  // Набранное идёт в память целиком, пока не длиннее LIMIT символов: память достраивает оба его конца. Длиннее — идут
  // последние TAIL символов, и начало не достраивается: начала всего текста память не видит.
  const LIMIT = 4096;
  const isBlank = (symbol) => /^\s$/u.test(symbol);

  // Цвет уровня: красный — узкое окно, фиолетовый — широкое (тон 0…271°).
  const colour = (place, count, alpha = 1) => `hsla(${(count > 1 ? 271 * place / (count - 1) : 0).toFixed(0)},76%,53%,${Math.max(0, Math.min(1, alpha)).toFixed(3)})`;
  const levelName = (width) => (width <= 2 ? 'буквы' : width <= 4 ? 'слоги' : 'слова');

  // Поток счёта — из текста движка, уже загруженного страницей (engine.js): так он запускается и со страницы с диска.
  const worker = new Worker(URL.createObjectURL(new Blob([DampText.source()], {type: 'text/javascript'})));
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

  let levels = [], sight = null, asked = 0, drawn = 0, acceptAfter = '', acceptBefore = '', lastText = null, ready = false;
  // Где лежат окна: по центру позиции (нынешний режим); прежние — на сетке текста и у курсора — только из адреса.
  const query = new URLSearchParams(location.search);
  const windowsMode = ['centre', 'text', 'cursor'].includes(query.get('windows')) ? query.get('windows') : 'centre';
  let builtWindows = windowsMode;  // где лежат окна у построенной памяти
  const MB = (bytes) => (bytes / 1048576).toFixed(1);

  // Строка состояния в шапке: busy — читаю или строю, ready — готово, ask — нужен файл с диска.
  function setStatus(text, kind) {
    $('status').textContent = text;
    $('status').className = kind || '';
  }

  // Настройки ответа: правило молчания (gate — поле на странице) и правило узнанного отрезка (stretch — из адреса).
  let stretchOn = true;
  const answerOptions = () => ({stretch: stretchOn, gate: Math.max(0, Math.floor(Number($('gate').value) || 0))});

  // ------------------------------------------------------------------------------------------ загрузка текста
  // Слово при числе: 1 слово, 2 слова, 5 слов.
  const plural = (count, [one, few, many]) => {
    const ten = count % 10, hundred = count % 100;
    return ten === 1 && hundred !== 11 ? one : ten >= 2 && ten <= 4 && (hundred < 12 || hundred > 14) ? few : many;
  };
  // Как уровень ищет место в книге (WordTree в engine.js): окно, которое видит 5 символов и больше, — по слову у якоря,
  // до двух опечаток; до 4 символов — по местам символов, до одной; окно в один символ — без опечаток.
  const searchOf = (level) => {
    const seen = level.radius + 1;
    return seen >= 5 ? 'по адресам слов, до 2 опечаток' : seen >= 2 ? 'по местам символов, до 1 опечатки' : 'по местам символа, без опечаток';
  };

  async function build(raw, source, loadMs) {
    ready = false;
    document.body.dataset.ready = '0';
    const widths = ($('widths').value.match(/\d+/g) || []).map(Number);
    setStatus(`${source}: кодирую…`, 'busy');
    const started = performance.now();
    let answer;
    try {
      builtWindows = windowsMode;
      answer = await call({type: 'build', raw, widths, windows: builtWindows, options: answerOptions()}, (step) => setStatus(`${source}: ${step}…`, 'busy'));
    } catch (error) {
      setStatus(`ошибка: ${error.message}`, 'ask');
      return;
    }
    const summary = answer.summary, whole = performance.now() - started;
    levels = summary.levels.map((level, place) => Object.assign({place, name: levelName(level.width)}, level));
    setStatus(`${source} · ${number(summary.symbols)} символов · ${summary.alphabet} разных`, 'ready');
    const seconds = `${(whole / 1000).toFixed(1)} с`;
    const head = element('tr');
    const nameCell = (level) => {
      const cell = element('td');
      const chip = element('span', 'chip'); chip.style.background = colour(level.place, levels.length);
      const name = element('span', '', `${level.name} · окно ${level.width}`); name.style.color = colour(level.place, levels.length); name.style.fontWeight = 600;
      cell.append(chip, name);
      return cell;
    };
    if (summary.tree) {
      // Окна по центру: записей индекса нет — хранятся книга и адреса её слов; места ищут адреса слов, коды мест — из книги.
      const words = summary.tree.words;
      $('memory').replaceChildren(document.createTextNode('память '), element('b', '', `${MB(summary.bytes)} МБ`),
        document.createTextNode(` — книга ${MB(summary.book)} МБ + адреса слов ${MB(summary.tree.bytes)} МБ (${number(words)} ${plural(words, ['слово', 'слова', 'слов'])}) · готова за ${seconds}`));
      $('howItWorks').textContent = 'Хранятся только книга (байт на символ) и адреса её слов — начала и концы слов, упорядоченные по самим словам. '
        + 'Записей индекса нет: код позиции пересчитывается из книги, когда нужен. Место в книге уровень ищет по слову у края набранного '
        + '(узкие окна — по местам символов) с допуском опечаток, остальное, что видит окно, сверяется с книгой; найденные места '
        + 'сверяются кодами всего набранного. Карт и детекторов здесь нет — они на странице с картами (python client/run.py book --windows centre).';
      $('built').textContent = `чтение текста ${loadMs.toFixed(0)} мс · нормализация ${(1000 * summary.seconds.normalise).toFixed(0)} мс · `
        + `адреса слов ${(1000 * summary.tree.seconds).toFixed(0)} мс · всего с передачей в поток счёта ${whole.toFixed(0)} мс · `
        + `${(summary.bytes / Math.max(1, summary.symbols)).toFixed(1)} байта на символ книги`;
      for (const title of ['уровень', 'слои окон', 'видит вокруг позиции', 'как ищет место в книге']) head.append(element('th', '', title));
      $('table').replaceChildren(head, ...levels.map((level) => {
        const row = element('tr');
        row.append(nameCell(level), element('td', '', level.fields.join(' · ')), element('td', '', `±${level.radius} симв.`), element('td', '', searchOf(level)));
        return row;
      }));
    } else {
      // Прежние режимы окон (на сетке текста, у курсора; только из адреса): указатель «бит → коды» на каждом уровне.
      const codes = levels.reduce((sum, level) => sum + level.distinct, 0);
      $('memory').replaceChildren(document.createTextNode('память '), element('b', '', `${MB(summary.bytes)} МБ`),
        document.createTextNode(` — книга и указатель «бит → коды» (${number(codes)} разных кодов) · готова за ${seconds} · окна ${builtWindows === 'text' ? 'на сетке текста' : 'у курсора'} (прежний режим)`));
      $('howItWorks').textContent = `Прежний режим окон (${builtWindows === 'text' ? 'на сетке текста' : 'у курсора'}; на странице — только из адреса, ?windows=). `
        + 'Каждый уровень хранит указатель «бит → коды»: по битам кода набранного находятся похожие коды книги и их места.';
      $('built').textContent = `чтение текста ${loadMs.toFixed(0)} мс · нормализация ${(1000 * summary.seconds.normalise).toFixed(0)} мс · кодирование и индекс `
        + `${(1000 * summary.seconds.levels).toFixed(0)} мс · всего с передачей в поток счёта ${whole.toFixed(0)} мс`;
      for (const title of ['уровень', 'слои окон', 'разных кодов', 'единиц в коде', 'записей индекса', 'память, МБ', 'счёт, мс']) head.append(element('th', '', title));
      $('table').replaceChildren(head, ...levels.map((level) => {
        const row = element('tr');
        row.append(nameCell(level), element('td', '', level.fields.join(' · ')), element('td', '', number(level.distinct)), element('td', '', level.onesMean.toFixed(1)),
          element('td', '', number(level.postings)), element('td', '', MB(level.bytes)), element('td', '', (1000 * level.seconds).toFixed(0)));
        return row;
      }));
    }
    $('legend').replaceChildren(...levels.map((level) => {
      const item = element('span'), chip = element('span', 'chip');
      chip.style.background = colour(level.place, levels.length);
      item.append(chip, document.createTextNode(`${level.name} · окно ${level.width}`));
      return item;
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
    setStatus(`${link.split('/').pop() || link}: читаю…`, 'busy');
    const started = performance.now();
    let raw;
    try {
      const response = await fetch(link, {cache: 'no-store'});
      if (!response.ok) throw new Error(`ответ ${response.status}`);
      raw = new TextDecoder('utf-8').decode(await response.arrayBuffer());
    } catch (error) {
      // Не вышло (нет интернета, сервер не разрешает чтение со страниц, файл рядом со страницей с диска) — выбрать файл.
      setStatus(`книга по ссылке не загрузилась (${error.message}) — выберите файл с диска или перетащите его в окно`, 'ask');
      $('filePick').classList.add('ask');
      return;
    }
    await build(raw, link.split('/').pop() || link, performance.now() - started);
  }
  $('load').addEventListener('click', loadLink);
  $('link').addEventListener('keydown', (event) => { if (event.key === 'Enter') loadLink(); });
  $('widths').addEventListener('keydown', (event) => { if (event.key === 'Enter') loadLink(); });
  // Правило молчания меняется без перестройки памяти: ответ на набранное пересчитывается сразу.
  $('gate').addEventListener('change', async () => {
    if (!ready) return;
    try { await call({type: 'options', options: answerOptions()}); } catch (error) { $('note').textContent = `ошибка: ${error.message}`; return; }
    lastText = null;
    ask();
  });
  async function openFile(file) {
    if (!file) return;
    $('filePick').classList.remove('ask');
    const started = performance.now();
    const raw = new TextDecoder('utf-8').decode(await file.arrayBuffer());
    await build(raw, file.name, performance.now() - started);
  }
  $('file').addEventListener('change', () => openFile($('file').files[0]));
  // Файл можно перетащить в окно.
  window.addEventListener('dragover', (event) => { if (event.dataTransfer && [...event.dataTransfer.types].includes('Files')) event.preventDefault(); });
  window.addEventListener('drop', (event) => {
    if (!event.dataTransfer || !event.dataTransfer.files.length) return;
    event.preventDefault();
    openFile(event.dataTransfer.files[0]);
  });

  // ------------------------------------------------------------------------------------------ набранный текст
  async function ask() {
    if (!ready) return;
    const text = input.value;  // набранное — весь текст поля: достраивается с обоих его концов
    if (text === lastText) return;
    lastText = text;
    const request = ++asked, started = performance.now();
    if (!text) {  // пустое поле — память не спрашивается
      drawn = request; sight = null; acceptAfter = ''; acceptBefore = '';
      ghost.replaceChildren(element('span', 'quiet', 'наберите текст — память достроит его с обеих сторон'));
      $('note').replaceChildren();
      for (const level of levels) { level.statCell.textContent = '—'; level.branchCell.replaceChildren(); }
      return;
    }
    const partial = text.length > LIMIT, sent = partial ? text.slice(-TAIL) : text;
    let answer;
    try { answer = await call({type: 'see', text: sent}); } catch (error) { $('note').textContent = `ошибка: ${error.message}`; return; }
    if (request < drawn || !answer.sight) return;
    drawn = request;
    sight = {text, sent, prefix: text.slice(0, text.length - sent.length), partial, ms: answer.sight.ms, round: performance.now() - started,
      symbols: answer.sight.symbols, levels: answer.sight.levels, known: answer.sight.known || null};
    const painting = performance.now();
    paintGhost();
    paintRows();
    const drawing = performance.now() - painting;
    // Под строкой — метки: сколько символов набранного память узнала у курсора и у начала (меньше нужного — с этой
    // стороны она молчит), сколько слов исправлено по книге, отклик.
    const tags = [];
    if (sight.known && sight.known.typed) {
      const {after, before, need, typed} = sight.known, quietAfter = need && after < need, quietBefore = need && before < need;
      const known = `узнано у курсора ${after}, у начала ${sight.partial ? '—' : before} из ${typed} символов`;
      if (quietAfter && (quietBefore || sight.partial)) tags.push(element('span', 'tag silent', `молчит — такого в книге нет (${known})`));
      else tags.push(element('span', 'tag known', known + (quietAfter ? ' · справа молчит' : quietBefore && !sight.partial ? ' · слева молчит' : '')));
    }
    if (fixedCount) tags.push(element('span', 'tag fixes', `исправлено по книге: ${fixedCount} ${plural(fixedCount, ['слово', 'слова', 'слов'])}`));
    if (sight.partial) tags.push(element('span', 'tag', `текст длиннее ${number(LIMIT)} символов — в память идут последние ${TAIL}, начало не достраивается`));
    const timing = element('span', 'tag', `отклик ${sight.ms.toFixed(0)} мс`);
    timing.title = `память ${sight.ms.toFixed(1)} мс · с дорогой до потока счёта ${sight.round.toFixed(1)} мс · отрисовка ${drawing.toFixed(1)} мс`;
    tags.push(timing);
    $('note').replaceChildren(...tags);
    window.dampBrowserStats = {count: (window.dampBrowserStats ? window.dampBrowserStats.count : 0) + 1, text, memory: sight.ms, round: sight.round, paint: drawing};
  }
  for (const name of ['input', 'keyup', 'click', 'select', 'focus']) input.addEventListener(name, () => ask());
  // Tab — принять главную строку справа: текст поля становится набранным так, как его узнала книга (исправления), и
  // продолжением после него. Shift+Tab — слева: началом перед набранным и набранным с исправлениями. Принимается ровно
  // то, что показано; отмена — Ctrl+Z.
  input.addEventListener('keydown', (event) => {
    if (event.key !== 'Tab' || event.ctrlKey || event.altKey || event.metaKey) return;
    event.preventDefault();
    const value = event.shiftKey ? acceptBefore : acceptAfter;
    if (!value || !sight || sight.text !== input.value) return;
    acceptAfter = ''; acceptBefore = '';
    input.focus();
    input.select();
    if (!document.execCommand('insertText', false, value)) {
      input.value = value;
      input.dispatchEvent(new Event('input'));
    }
    input.setSelectionRange(input.value.length, input.value.length);
    ask();
  });

  // Прозрачность символа продолжения: доля голосов × сила совпадения уровня × убывание с расстоянием до дальности уровня.
  const opacity = (level, answer, strength, step) => strength * answer.activation * Math.max(0, 1 - step / level.reach);

  // Продолжение главной строки в одну сторону (side: 'continuations' — после набранного, 'before' — перед ним): берётся
  // у самого уверенного уровня (при равенстве — более широкого); дальше его достраивают более широкие уровни, если
  // начинают так же. Цвет символа — самый узкий уровень, чьё первое продолжение совпадает с показанным до этого символа
  // включительно. Символы идут от ближнего к набранному к дальнему.
  //
  // Начало (side 'before') принимается только целыми словами: строка обрывается на самом дальнем пробеле или переводе
  // строки — иначе Shift+Tab вставлял бы хвост слова («брым, умным…»). Если пробела нет, слово продолжается в набранное
  // и показывается целиком. Возвращает символы и уровень, который дал строку (provider; −1 — строки нет).
  function mainLine(side) {
    // Уровни от самого уверенного (при равенстве — более широкий). Начало, обрезанное по словам, может оказаться пустым
    // (узкий уровень видит перед набранным пробел и хвост чужого слова) — тогда пробуется следующий уровень.
    const ranked = [];
    for (let n = levels.length - 1; n >= 0; n--) {
      const branch = (sight.levels[n][side] || [])[0];
      const value = branch ? opacity(levels[n], sight.levels[n], branch.strength[0], 0) : 0;
      if (value > 0) ranked.push({n, value});
    }
    ranked.sort((a, b) => b.value - a.value || b.n - a.n);
    for (const {n} of ranked) {
      if (!edgeFits(n, side)) continue;  // строка этого уровня пристроилась бы к чужому слову
      const found = lineFrom(n, side);
      if (found.items.length) return found;
    }
    return {items: [], provider: -1};
  }

  // Слово у края, к которому пристраивается строка уровня n, заменяется словом книги (viewTyped). Это можно, если книга
  // это слово узнала: оно отличается от слова книги одной правкой — заменой, пропуском или лишней буквой (у слов от 8
  // букв — двумя): «мудак» — «чудак»; или узнанный отрезок идёт дальше слова ещё на 5 символов и больше («ты» в
  // узнанном «ты чудаком, разбитным…» — это «ым» из «великодушным»). Иначе — нет: «программист» не становится
  // «прогремим», «мудак» — «дураком». (Прежнее правило «совпала половина букв» пропускало длинные слова с общим
  // началом, когда места стало искать дерево книги — оно находит и слова с пропуском и вставкой.)
  function edgeFits(n, side) {
    const answer = sight.levels[n], typed = sight.symbols, count = typed.length;
    const near = (a, b) => {  // расстояние правок не больше допуска
      const allowed = Math.max(a.length, b.length) >= 8 ? 2 : 1;
      if (Math.abs(a.length - b.length) > allowed) return false;
      let row = Array.from({length: b.length + 1}, (_, k) => k);
      for (let i = 1; i <= a.length; i++) {
        const next = [i];
        for (let k = 1; k <= b.length; k++) next[k] = Math.min(row[k] + 1, next[k - 1] + 1, row[k - 1] + (a[i - 1] === b[k - 1] ? 0 : 1));
        row = next;
      }
      return row[b.length] <= allowed;
    };
    if (side === 'continuations') {
      if (!count || isBlank(typed[count - 1])) return true;
      let start = count;
      while (start > 0 && !isBlank(typed[start - 1])) start--;
      const word = typed.slice(start), edge = answer.edgeAfter || [];
      return edge.length > 0 && (near(word, edge) || (answer.span || 0) >= word.length + 5);
    }
    if (!count || isBlank(typed[0])) return true;
    let stop = 0;
    while (stop < count && !isBlank(typed[stop])) stop++;
    const word = typed.slice(0, stop), edge = answer.edgeBefore || [];
    return edge.length > 0 && (near(word, edge) || (answer.spanBefore || 0) >= word.length + 5);
  }

  function lineFrom(provider, side) {
    const found = [];
    const tops = sight.levels.map((level) => (level[side] || [])[0] || null);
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
      found.push({symbol: item.symbol, shade: colour(narrow >= 0 ? narrow : item.from, levels.length, 0.12 + 0.88 * value)});
    }
    if (side === 'before') {
      let edge = -1;
      found.forEach((item, step) => { if (isBlank(item.symbol)) edge = step; });
      if (edge >= 0) found.length = edge;
    }
    return {items: found, provider: found.length ? provider : -1};
  }

  // Набранное так, как его узнала книга (этап вывода; автор 2026-12-05: «там должно быть исправлено уже»). Строка
  // собирается по словам набранного:
  //   - слово у края, к которому пристраивается строка, — словом книги целиком (даже другой длины): последнее слово —
  //     словом книги, которое кончается на месте конца набранного (edgeAfter: «мууудак» → «чудак»), первое — словом
  //     книги от места начала набранного (edgeBefore: «ты» → «ым», а строка слева дописывает «великодушн»). Принять
  //     строку — значит принять, как это место стоит в книге; иначе строка пристраивалась бы к чужому слову
  //     («великодушнты», «мучудаком»). Если набрано одно слово и края читают его по-разному, строка слева не
  //     показывается;
  //   - слово в середине — символ к символу по прочтениям отрезков у курсора и у начала (fixAfter, fixBefore), и
  //     только осторожно: прочтения накрывают слово целиком и согласны между собой, границы слова у книги те же
  //     (пробел там же), и совпала хотя бы половина букв («скозал» → «сказал»; «и» не становится «х» из «их»).
  // Возвращает куски строки по порядку (слово или пробелы: что показать, что набрано, отрезок набранного) и надо ли
  // убрать строку слева.
  function viewTyped(afterLevel, beforeLevel) {
    const typed = sight.symbols, count = typed.length;
    const words = [];
    for (let at = 0; at < count;) {
      if (isBlank(typed[at])) { at++; continue; }
      let stop = at;
      while (stop < count && !isBlank(typed[stop])) stop++;
      words.push({start: at, stop});
      at = stop;
    }
    const first = words[0], last = words[words.length - 1];
    let edgeAfter = afterLevel && last && last.stop === count && (afterLevel.edgeAfter || []).length ? afterLevel.edgeAfter : null;
    if (edgeAfter && (afterLevel.span || 0) < Math.min(2, last.stop - last.start)) edgeAfter = null;  // слово у курсора не узнано
    let edgeBefore = beforeLevel && first && first.start === 0 && (beforeLevel.edgeBefore || []).length ? beforeLevel.edgeBefore : null;
    let dropBefore = false;
    if (edgeBefore && edgeAfter && first === last && edgeBefore.join('') !== edgeAfter.join('')) { edgeBefore = null; dropBefore = true; }
    // Прочтения отрезков символ к символу — для слов в середине.
    const readings = [];
    if (afterLevel && (afterLevel.fixAfter || []).length) readings.push({fix: afterLevel.fixAfter, from: count - afterLevel.fixAfter.length});
    if (beforeLevel && (beforeLevel.fixBefore || []).length) readings.push({fix: beforeLevel.fixBefore, from: 0});
    const says = (at) => {
      if (at < 0 || at >= count) return undefined;
      const all = readings.filter((reading) => at >= reading.from && at < reading.from + reading.fix.length).map((reading) => reading.fix[at - reading.from]);
      return all.length && all.every((symbol) => symbol === all[0]) ? all[0] : null;  // null — не накрыто или спор
    };
    const middle = (word) => {
      const symbols = typed.slice(word.start, word.stop);
      for (const edge of [word.start - 1, word.stop]) {  // границы слова у книги — там же
        const symbol = says(edge);
        if (symbol !== undefined && symbol !== null && !isBlank(symbol)) return symbols;
      }
      let same = 0;
      const book = [];
      for (let at = word.start; at < word.stop; at++) {
        const symbol = says(at);
        if (symbol === null || symbol === undefined || isBlank(symbol)) return symbols;
        book.push(symbol);
        if (symbol === typed[at]) same++;
      }
      return 2 * same >= book.length ? book : symbols;
    };
    const pieces = [];
    let at = 0;
    for (const word of words) {
      if (word.start > at) pieces.push({shown: typed.slice(at, word.start), typed: typed.slice(at, word.start), start: at, stop: word.start});
      const own = typed.slice(word.start, word.stop);
      const shown = word === first && edgeBefore ? edgeBefore : word === last && edgeAfter ? edgeAfter : middle(word);
      pieces.push({shown, typed: own, start: word.start, stop: word.stop, word: true});
      at = word.stop;
    }
    if (at < count) pieces.push({shown: typed.slice(at), typed: typed.slice(at), start: at, stop: count});
    for (const piece of pieces) piece.fixed = piece.shown.join('') !== piece.typed.join('');
    return {pieces, dropBefore};
  }

  // Текст поля из кусков строки: исправленные слова — как в книге, остальное — как набрано. Если поле отличается от
  // того, что видит память, только регистром, неисправленные куски берутся из поля как есть, а у исправленного слова
  // заглавная первая буква сохраняется; иначе (лишние пробелы, виды кавычек — то, что убирает нормализация) поле
  // становится тем, что видит память. Без исправлений поле не меняется.
  function fieldOf(view) {
    if (!view.pieces.some((piece) => piece.fixed)) return sight.text;
    const raw = Array.from(sight.sent.normalize('NFC'));
    const same = raw.length === sight.symbols.length && raw.every((char, at) => char.toLowerCase() === sight.symbols[at]);
    const middle = view.pieces.map((piece) => {
      if (!same) return piece.shown.join('');
      const own = raw.slice(piece.start, piece.stop);
      if (!piece.fixed) return own.join('');
      const text = piece.shown.join('');
      return own.length && own[0] !== own[0].toLowerCase() ? text.charAt(0).toUpperCase() + text.slice(1) : text;
    }).join('');
    return sight.prefix + middle;
  }

  // Набранное для показа: длинный текст — начало и конец, чтобы были видны оба края, к которым пристроено продолжение.
  function shownTyped(symbols, head, tail) {
    const plain = (part) => part.map(shown).join('');
    return symbols.length > head + tail + 3 ? `${plain(symbols.slice(0, head))} … ${plain(symbols.slice(-tail))}` : plain(symbols);
  }

  // Набранное в главной строке: символ за символом; исправленное по книге слово — отмечено (что набрано — в подсказке).
  function typedParts(view, head, tail) {
    const flat = [];
    for (const piece of view.pieces) {
      for (const symbol of piece.shown) flat.push({symbol, piece});
    }
    const part = (item) => {
      const span = element('span', item.piece.fixed ? 'fixed' : 'typed', shown(item.symbol));
      if (item.piece.fixed) span.title = `набрано «${item.piece.typed.map(shown).join('')}», в книге «${item.piece.shown.map(shown).join('')}»`;
      return span;
    };
    if (flat.length <= head + tail + 3) return flat.map(part);
    return [...flat.slice(0, head).map(part), element('span', 'typed', ' … '), ...flat.slice(-tail).map(part)];
  }

  // Главная строка: что стояло перед набранным (слева), само набранное — как его узнала книга — и что идёт после
  // (справа). Tab и Shift+Tab принимают ровно то, что показано.
  let fixedCount = 0;
  function paintGhost() {
    const ahead = mainLine('continuations'), behind = sight.partial ? {items: [], provider: -1} : mainLine('before');
    const afterLevel = ahead.items.length ? sight.levels[ahead.provider] : null;
    const beforeLevel = behind.items.length ? sight.levels[behind.provider] : null;
    let view = viewTyped(afterLevel, beforeLevel);
    if (view.dropBefore) { behind.items = []; view = viewTyped(afterLevel, null); }
    fixedCount = view.pieces.filter((piece) => piece.fixed && piece.word).length;
    const piece = (item) => { const span = element('span', '', shown(item.symbol)); span.style.color = item.shade; return span; };
    const parts = [];
    if (behind.items.length) parts.push(element('span', 'key', '⇧Tab'), document.createTextNode(' '));
    parts.push(...behind.items.slice().reverse().map(piece));
    parts.push(...typedParts(view, 24, 30), element('span', 'caret'));
    parts.push(...ahead.items.map(piece));
    if (ahead.items.length) parts.push(element('span', 'key', 'Tab ↹'));
    const field = fieldOf(view);
    acceptAfter = ahead.items.length ? field + ahead.items.map((item) => item.symbol).join('') : '';
    acceptBefore = behind.items.length ? behind.items.slice().reverse().map((item) => item.symbol).join('') + field : '';
    ghost.replaceChildren(...parts);
  }

  function paintRows() {
    const typed = Array.from(sight.text);
    levels.forEach((level, n) => {
      const answer = sight.levels[n];
      // «(вхождение)» — только у окон у курсора, пока окно не заполнено: при сверке всего набранного у каждой позиции
      // своя мерка (полная — косинус, у краёв — вхождение).
      level.statCell.textContent = (sight.known ? `узнано ${answer.span || 0} · ` : '') + `мест ${number(answer.voters)}`
        + ` · сходство ${answer.best.toFixed(2)}${answer.full || builtWindows !== 'cursor' ? '' : ' (вхождение)'}`;
      const parts = [];
      const tail = typed.slice(-level.width).map(shown).join('');
      const ghostOf = (branch) => branch.symbols.map((symbol, step) => {
        const value = opacity(level, answer, branch.strength[step], step);
        if (value < 0.04) return null;
        const span = element('span', '', shown(symbol));
        span.style.color = colour(level.place, levels.length, 0.12 + 0.88 * value);
        span.title = `доля голосов ${branch.strength[step].toFixed(2)}`;
        return span;
      }).filter(Boolean);
      // Перед набранным — самое сильное продолжение назад (от дальнего символа к ближнему).
      const behind = (answer.before || [])[0];
      const left = behind ? ghostOf(behind).reverse() : [];
      answer.continuations.forEach((branch, place) => {
        if (place) parts.push(element('span', 'sep', '   ·   '));
        if (!place && left.length) parts.push(...left);
        parts.push(element('span', 'tail', !place && left.length ? shownTyped(typed, level.width, level.width) : tail));
        parts.push(...ghostOf(branch));
      });
      if (!answer.continuations.length && left.length) parts.push(...left, element('span', 'tail', shownTyped(typed, level.width, level.width)));
      if (!parts.length) parts.push(element('span', 'tail', tail), element('span', 'quiet', '   молчит'));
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
  // Из адреса: ?book=ссылка на текст, ?widths=1,2,4, ?windows=centre | text | cursor (по умолчанию centre), ?text=набранное,
  // ?first=…&second=… — два текста для сравнения; ?gate=число — правило молчания (0 — выключено), ?stretch=0 — прежнее
  // правило ответа (место сверяется всем набранным сразу, молчания нет).
  $('link').value = query.get('book') || DEFAULT_LINK;
  $('widths').value = (query.get('widths') || DEFAULT_WIDTHS).replace(/[^\d]+/g, ' ').trim();
  stretchOn = query.get('stretch') !== '0';
  $('gate').value = query.get('gate') !== null && /^\d+$/.test(query.get('gate')) ? query.get('gate') : String(DEFAULT_GATE);
  $('first').value = query.get('first') || '';
  $('second').value = query.get('second') || '';
  if (query.get('text') !== null) { input.value = query.get('text'); input.setSelectionRange(input.value.length, input.value.length); }
  input.focus();
  loadLink();
})();
