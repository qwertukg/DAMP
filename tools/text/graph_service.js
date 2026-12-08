// Сервис графа откликов (автор 2026-12-06: «что нужно перенести на бэк, чтобы увеличить кол-во связей в разы?» →
// «делай»). Граф живёт в отдельном процессе Node, а не во вкладке браузера: таблицы до ~14 ГБ (на этом компьютере 24 ГБ)
// вместо 2–4 ГБ, датасеты читаются здесь же (без пути сервер → браузер → граф), вкладку можно закрыть, пока граф учится.
// Логика — та же, что у страницы: поток-координатор страницы (graphWorkerMain из client/browser-graph/graph_core.js) и
// его дочерние потоки (graphSubMain) работают здесь через переходники вместо браузерных Blob / URL / Worker. Страница
// (client/browser-graph, режим «граф на сервере») — пульт: «Под завязку», «проверить», сохранить / загрузить, графики по
// потоку сводок /api/graph/events.
//
//   node tools/text/graph_service.js [--port 8772] [--workers N] [--autosave минут] [--resume]
//
// Копия на диске (автор 2026-12-07 после аварийной перезагрузки: «сделай чтобы писался сразу на диск»): раз в --autosave
// минут (по умолчанию 10; 0 — без копии) граф целиком — таблицы связей, иерархия, что прочитано, «Под завязку» — пишется
// в data/text/graph/autosave/last (новая копия пишется рядом и подменяет прежнюю только готовой: сбой посреди записи
// оставляет прежнюю). --resume — при запуске поднять последнюю копию и продолжить «Под завязку» с прочитанного места.
//
// API (127.0.0.1, JSON; разрешён доступ со страницы на 8770):
//   GET  /api/graph/ping            → {ok, started, options, memoryGB}
//   GET  /api/graph/state           → настройки, сводка, очередь, «Под завязку», прочитано
//   GET  /api/graph/events          → поток сводок и событий (text/event-stream)
//   POST /api/graph/start {options} → новый граф (с нуля; прежний — забыт)
//   POST /api/graph/fill  {datasets: [{label, dataset, config, split}], step} | {stop: true} → «Под завязку»
//        (датасеты вперемешку по жанрам: три полосы читают разные; стоп — когда качество постоянного набора не растёт)
//   POST /api/graph/add   {label, dataset, config, split, limit} → датасет в очередь
//   POST /api/graph/see   {text, recall} → ответ
//   POST /api/graph/word  {text, leftText, share, top, depth} → граф набираемого слова: слева и справа на depth символов
//   POST /api/graph/quiet {}       → 15 с новые куски не идут в граф (страница набирает — ответы без очереди)
//   POST /api/graph/save  {name}    → data/text/graph/<name>.dgraph (частями — файл может быть больше 4 ГБ;
//                                     {whole: true} — одним куском, как прежде, до 4 ГБ)
//   POST /api/graph/load  {name}    → граф из data/text/graph
//   POST /api/graph/autosave {}     → копия на диске сейчас (иначе — раз в --autosave минут)
// Журнал — data/text/graph/log/journal.jsonl (src «service»), как у страницы.
'use strict';
const http = require('http');
const fs = require('fs');
const os = require('os');
const path = require('path');
const {spawn} = require('child_process');
const WT = require('worker_threads');

const ROOT = path.resolve(__dirname, '..', '..');
const GRAPHS = path.join(ROOT, 'data', 'text', 'graph');
const core = require(path.join(ROOT, 'client', 'browser-graph', 'graph_core.js'));
const graphFile = require(path.join(__dirname, 'graph_file.js'));
const engine = require(path.join(ROOT, 'client', 'browser', 'engine.js'));
const args = process.argv.slice(2);
const option = (name, fallback) => (args.includes(name) ? args[args.indexOf(name) + 1] : fallback);
const PORT = Number(option('--port', 8772));
const JOURNAL = path.join(GRAPHS, 'log', PORT === 8772 ? 'journal.jsonl' : `journal-${PORT}.jsonl`);  // проверочный сервис — свой журнал
const WORKERS = Number(option('--workers', Math.max(1, os.cpus().length - 2)));
const PYTHON = fs.existsSync(path.join(ROOT, '.venv', 'Scripts', 'python.exe')) ? path.join(ROOT, '.venv', 'Scripts', 'python.exe') : 'python';
const LANES = 3, CHUNK = 1 << 20;
const AUTOSAVE_MINUTES = Number(option('--autosave', 10));
const RESUME = args.includes('--resume');
const AUTOSAVE = path.join(GRAPHS, PORT === 8772 ? 'autosave' : `autosave-${PORT}`);
// Символов с датасета за круг — по размеру таблиц (0 … 5). Огромные и сверхбольшие — тоже по 50 млн, а не 100 / 200:
// при заполненных таблицах граф помнит лучше то, что читал последним (прогон 2026-12-06: FineWeb-2 67 → 65 %, пока
// подряд шли 600 млн энциклопедий), — мельче шаг, ровнее смесь.
const FILL_STEP = [5e6, 10e6, 25e6, 50e6, 50e6, 50e6];
const FILL_GROWTH = 0.02;  // без проверочного набора: стоп, когда память за круг выросла меньше чем на 2 %
// С проверочным набором стоп по качеству: память при заполненных таблицах ходит пилой (слой копит до предела, чистка
// срезает до 0.8 предела — ± несколько процентов за круг), правило по памяти срабатывает случайно. Новое лучшее —
// на FILL_GAIN пункта выше прежнего; FILL_PATIENCE символов (и не меньше двух кругов) без нового лучшего — стоп.
// Терпение — в символах, а не в кругах: круг у трёх частей KStack — 150 млн, у 11 русских датасетов — 550 млн
// (у русского прогона 2026-12-06 ровный участок длился 1.5 млрд, потом рост ещё на 0.9 пункта).
const FILL_GAIN = 0.15, FILL_PATIENCE = 2e9;
const PROBE_QUIET = 15000;  // мс после запроса страницы (или курсора в поле «Проверить») без новых кусков в граф
// Три полосы читают разные жанры: список датасетов (как на странице: энциклопедии, проза, журналы, новости, веб,
// разговорный) берётся через ceil(n / 3) — 0, 4, 8, 1, 5, 9, … для 11.
function interleave(list) {
  const stride = Math.ceil(list.length / LANES), order = [];
  for (let s = 0; s < stride; s++) for (let k = s; k < list.length; k += stride) order.push(list[k]);
  return order;
}

// ------------------------------------------------------------------ переходники для координатора страницы
// graphWorkerMain создаёт дочерние потоки так: URL.createObjectURL(new Blob([исходник])) → new Worker(url). Здесь
// исходник запоминается под ключом, а Worker — это worker_threads.Worker с тем же исходником (eval) и с «self» вместо
// браузерного глобального объекта.
const SUB_PRELUDE = "const {parentPort} = require('worker_threads');\n"
  + "const self = {postMessage: (m, t) => parentPort.postMessage(m, t), set onmessage(f) { parentPort.on('message', (data) => f({data})); }};\n";
const sources = new Map();
globalThis.Blob = class SourceBlob { constructor(parts) { this.source = parts.join(''); } };
URL.createObjectURL = (blob) => { const key = `source:${sources.size + 1}`; sources.set(key, blob.source); return key; };
globalThis.Worker = class SubWorker {
  constructor(key) {
    this.thread = new WT.Worker(SUB_PRELUDE + sources.get(key), {eval: true});
    this.thread.on('message', (data) => { if (this.onmessage) this.onmessage({data}); });
    this.thread.on('error', (error) => { console.error('дочерний поток:', error); note('error', {message: String(error && error.stack ? error.stack : error)}); });
  }
  postMessage(message, transfer) { this.thread.postMessage(message, transfer); }
  terminate() { this.thread.terminate(); }
};
const SUB_SOURCE = `${core.graphEngine.toString()}\n(${core.graphSubMain.toString()})(self);\n`;

// Координатор — в этом процессе: «self» с DampText (нормализация — общий движок) и ответами в call.
const coordinator = {DampText: {clean: engine.clean, split: engine.split}, postMessage: (message) => reply(message)};
core.graphWorkerMain(coordinator);
const waiting = new Map();
let asked = 0;
function reply(message) {
  const ask = waiting.get(message.id);
  if (!ask) return;
  waiting.delete(message.id);
  if (message.type === 'failed') ask.reject(new Error(message.error)); else ask.resolve(message);
}
const call = (message) => new Promise((resolve, reject) => {
  const id = ++asked;
  waiting.set(id, {resolve, reject});
  coordinator.onmessage({data: Object.assign({id}, message)});
});

// ------------------------------------------------------------------ состояние, журнал, поток событий
const state = {started: false, options: null, stats: null, status: 'графа нет — «Под завязку» или «Загрузить»', positions: {}, chars: {},
  queue: [], active: new Set(), fill: null, items: 0, probeUntil: 0};
const listeners = new Set();
function journal(kind, data = {}) {
  fs.mkdirSync(path.dirname(JOURNAL), {recursive: true});
  const now = new Date(), local = new Date(now.getTime() - now.getTimezoneOffset() * 60000).toISOString().slice(0, 23);  // местное время, как у сервера страницы
  fs.appendFileSync(JOURNAL, `${JSON.stringify(Object.assign({t: local, src: 'service', k: kind, at: now.getTime()}, data))}\n`);
}
function broadcast(event) {
  const line = `data: ${JSON.stringify(event)}\n\n`;
  for (const response of listeners) response.write(line);
}
function note(kind, data = {}) { journal(kind, data); broadcast(Object.assign({type: kind}, data)); }
function setStatus(text) { state.status = text; broadcast({type: 'status', text}); }
const snapshot = () => ({started: state.started, options: state.options, stats: state.stats, status: state.status, positions: state.positions, chars: state.chars,
  fill: state.fill ? {round: state.fill.round, history: state.fill.history} : null,
  queue: state.queue.map(itemView), active: [...state.active].map(itemView)});
const itemView = (item) => ({id: item.id, label: item.label, dataset: item.dataset, split: item.split, limit: item.limit, read: item.read, state: item.state, fill: Boolean(item.fill)});
let statsAt = 0, statsStamp = '';
function showStats(stats) {
  state.stats = stats;
  broadcast({type: 'stats', stats, fill: state.fill ? {round: state.fill.round} : null, queue: state.queue.length, reading: state.active.size});
  const stamp = `${stats.quality ? stats.quality.at : -1}:${stats.fixed ? stats.fixed.at : -1}`, fresh = stamp !== statsStamp;
  if (fresh || Date.now() - statsAt > 5000) {
    statsAt = Date.now(); statsStamp = stamp;
    journal('stats', {fresh, visible: 'service', fill: state.fill ? {round: state.fill.round, before: state.fill.before} : null, queue: state.queue.length, reading: state.active.size, stats});
  }
}

// ------------------------------------------------------------------ граф: создать, проверочный набор, сохранить, загрузить
async function sendTestset() {
  const file = path.join(GRAPHS, path.basename((state.options && state.options.testset) || 'testset.json'));  // у графа кода — свой набор
  if (!fs.existsSync(file)) return;
  const {texts} = JSON.parse(fs.readFileSync(file, 'utf8'));
  const answer = await call({type: 'testset', texts});
  showStats(answer.stats);
}
async function start(options) {
  if (state.active.size || state.queue.length) throw new Error('сначала дождитесь конца очереди или остановите «Под завязку»');
  state.options = options; state.positions = {}; state.chars = {}; state.fill = null;
  const answer = await call({type: 'init', subSource: SUB_SOURCE, workers: WORKERS, options});
  state.started = true;
  note('start', {options, workers: WORKERS});
  showStats(answer.stats);
  await sendTestset();
  setStatus('граф создан — можно лить датасеты');
}
// Сохранение частями: заголовок, затем таблицы по одной (в памяти — одна таблица, файл может быть больше 4 ГБ).
// Пока сохраняется, чтение не льёт куски в граф (state.hold) — размеры частей не меняются.
async function save(name, whole) {
  if (!state.started) throw new Error('графа нет');
  if (state.hold) throw new Error('граф уже сохраняется');
  const safe = String(name || `graph-${new Date().toISOString().slice(0, 10)}-server`).replace(/[^\p{L}\p{N}._,-]+/gu, '-');
  const file = path.join(GRAPHS, `${safe}.dgraph`);
  let release = null;
  state.hold = new Promise((resolve) => { release = resolve; });
  setStatus('сохраняю граф…');
  try {
    let bytes;
    if (whole) {
      const answer = await call({type: 'save', sources: state.positions, chars: state.chars});
      fs.writeFileSync(file, Buffer.from(answer.buffer));
      bytes = answer.buffer.byteLength;
    } else {
      const begun = await call({type: 'saveBegin', sources: state.positions, chars: state.chars});
      bytes = await graphFile.writeGraph(file, begun.head, begun.parts, (j, kind) => call({type: 'dumpTable', j, kind}));
    }
    note('save', {file: path.basename(file), bytes, symbols: state.stats ? state.stats.symbols : 0, sources: state.positions, whole: whole ? true : undefined});
    setStatus(`граф сохранён на сервере: data/text/graph/${path.basename(file)} (${(bytes / 1048576).toFixed(0)} МБ)`);
    return {name: path.basename(file), bytes};
  } finally {
    state.hold = null;
    release();
  }
}
async function load(name, overrides) {
  if (state.active.size || state.queue.length) throw new Error('сначала дождитесь конца очереди');
  const file = path.join(GRAPHS, path.basename(name));
  if (!fs.existsSync(file)) throw new Error(`нет файла ${name}`);
  setStatus(`загружаю граф «${name}»…`);
  const graph = graphFile.openGraph(file);  // частями: файл может быть больше 4 ГБ
  let answer;
  try {
    answer = await call({type: 'load', header: graph.header, readPart: graph.part, subSource: SUB_SOURCE, workers: WORKERS, options: Object.assign({gate: 5, measureEvery: 3}, overrides || {})});
  } finally { graph.close(); }
  state.started = true; state.options = answer.options; state.positions = answer.sources || {}; state.chars = answer.chars || {}; state.fill = null;
  note('load', {name, options: answer.options, symbols: answer.stats.symbols, sources: state.positions, workers: WORKERS});
  showStats(answer.stats);
  await sendTestset();
  setStatus(`граф «${name}» загружен: ${(answer.stats.symbols / 1e6).toFixed(0)} млн символов — можно проверять и доливать`);
  return {options: answer.options, sources: state.positions};
}

// Копия на диске: потоки пишут свои таблицы в autosave/next, затем head.json (копия готова), затем next → last
// (прежняя last — в prev и удаляется). Пока пишется, чтение не льёт куски (state.hold), как при сохранении.
const fillView = (fill) => (fill ? Object.assign({}, fill, {skip: [...fill.skip]}) : null);
async function autosave() {
  if (!state.started || state.hold) return null;
  const symbols = state.stats ? state.stats.symbols : 0;
  if (symbols === state.savedSymbols) return null;  // нового нет
  const next = path.join(AUTOSAVE, 'next'), last = path.join(AUTOSAVE, 'last'), prev = path.join(AUTOSAVE, 'prev'), started = Date.now();
  let release = null;
  state.hold = new Promise((resolve) => { release = resolve; });
  try {
    fs.rmSync(next, {recursive: true, force: true});
    fs.mkdirSync(next, {recursive: true});
    const answer = await call({type: 'snapshot', dir: next, sources: state.positions, chars: state.chars});
    fs.writeFileSync(path.join(next, 'head.json'), JSON.stringify({head: answer.head, subs: answer.subs, workers: WORKERS, saved: new Date().toISOString(),
      service: {options: state.options, positions: state.positions, chars: state.chars, fill: fillView(state.fill)}}));
    fs.rmSync(prev, {recursive: true, force: true});
    if (fs.existsSync(last)) fs.renameSync(last, prev);
    fs.renameSync(next, last);
    fs.rmSync(prev, {recursive: true, force: true});
    state.savedSymbols = symbols;
    const bytes = fs.readdirSync(last).reduce((sum, name) => sum + fs.statSync(path.join(last, name)).size, 0), seconds = (Date.now() - started) / 1000;
    note('autosave', {symbols, bytes, seconds});
    return {symbols, bytes, seconds};
  } catch (error) {
    note('error', {message: `копия на диске не записана: ${error.message}`});
    return null;
  } finally {
    state.hold = null;
    release();
  }
}
// Подъём с последней готовой копии: last, иначе next или prev, если в них уже есть head.json.
async function resume() {
  const dir = ['last', 'next', 'prev'].map((name) => path.join(AUTOSAVE, name)).find((d) => fs.existsSync(path.join(d, 'head.json')));
  if (!dir) { console.log('копии на диске нет — граф не поднят'); return; }
  const saved = JSON.parse(fs.readFileSync(path.join(dir, 'head.json'), 'utf8'));
  if (saved.workers !== WORKERS) throw new Error(`копия записана при ${saved.workers} потоках, сейчас ${WORKERS}: запустите с --workers ${saved.workers}`);
  setStatus(`поднимаю граф с копии на диске (${saved.saved})…`);
  const answer = await call({type: 'restore', head: saved.head, subs: saved.subs, dir, subSource: SUB_SOURCE, workers: WORKERS});
  state.started = true; state.options = answer.options; state.positions = saved.service.positions || {}; state.chars = saved.service.chars || {};
  state.savedSymbols = answer.stats.symbols;
  note('resume', {dir: path.basename(dir), saved: saved.saved, symbols: answer.stats.symbols, fill: Boolean(saved.service.fill)});
  showStats(answer.stats);
  await sendTestset();
  if (saved.service.fill) {
    state.fill = Object.assign({}, saved.service.fill, {skip: new Set(saved.service.fill.skip || [])});
    fillRound();  // «Под завязку» — дальше, каждый датасет с прочитанного
  }
  setStatus(`граф поднят с копии: ${(answer.stats.symbols / 1e6).toFixed(0)} млн символов${saved.service.fill ? ' — «Под завязку» продолжается' : ''}`);
}

// ------------------------------------------------------------------ датасеты: очередь, чтение, «Под завязку»
function add(spec) {
  const item = Object.assign({id: ++state.items, read: 0, state: 'ждёт', retries: 0}, spec);
  state.queue.push(item);
  note('queue_add', {item: item.id, name: item.label || item.dataset, dataset: item.dataset, config: item.config, split: item.split, limit: item.limit, fill: item.fill ? true : undefined, waiting: state.queue.length});
  pump();
  return item;
}
// files — часть файлов датасета («0:11»): один большой раздел читается в несколько полос, у каждой части своя позиция.
const sameDataset = (a, b) => a.dataset === b.dataset && (a.split || '') === (b.split || '') && (a.config || '') === (b.config || '') && (a.files || '') === (b.files || '');
const filesTag = (item) => (item.files ? `files ${item.files}` : '');
function pump() {
  while (state.started && state.active.size < LANES && state.queue.length) {
    const index = state.queue.findIndex((item) => ![...state.active].some((other) => sameDataset(other, item)));
    if (index < 0) break;
    const [item] = state.queue.splice(index, 1);
    state.active.add(item);
    read(item).finally(() => { state.active.delete(item); pump(); });
  }
  if (state.started && !state.active.size && !state.queue.length) {
    if (state.fill && continueFill()) return;
    setStatus(state.fillNote || 'готово — можно добавить ещё');
    state.fillNote = '';
  }
}
// Один датасет: hf_text со строки, где остановились, куски по ~1 млн символов в граф (до двух в работе).
async function read(item) {
  item.state = 'читается';
  const started = Date.now();
  let key = null, offset = null, done = null, failure = null;
  const argv = ['-X', 'utf8', path.join(ROOT, 'tools', 'text', 'hf_text.py'), item.dataset, '--marks', '--reserve-test'];  // проверочный хвост — не для обучения
  if (item.config) argv.push('--config', item.config);
  if (item.split) argv.push('--split', item.split);
  if (item.files) argv.push('--files', item.files);
  if (item.column) argv.push('--column', item.column);  // вложенный текст (2ch: posts.list.element.comment.text)
  if (item.dropReplies) argv.push('--drop-replies');  // без ссылок-ответов «>>число»
  const knownKey = Object.keys(state.positions).find((k) => k.startsWith(`${item.dataset}|`) && (!item.config || k.split('|')[1] === item.config) && (!item.split || k.split('|')[2] === item.split)
    && (k.split('|')[3] || '') === filesTag(item));
  offset = knownKey ? state.positions[knownKey] : 0;
  argv.push('--offset', String(offset));
  if (item.limit) argv.push('--limit', String(item.limit / 1e6));
  setStatus(`читаю: ${[...state.active].map((other) => other.label || other.dataset).join(', ')}`);
  const child = spawn(PYTHON, argv, {stdio: ['ignore', 'pipe', 'pipe']});
  let said = '';
  child.stderr.on('data', (data) => {
    said += data;
    let n;
    while ((n = said.indexOf('\n')) >= 0) {
      const line = said.slice(0, n).trim(); said = said.slice(n + 1);
      if (!line.startsWith('{')) { if (line) failure = line; continue; }
      let info; try { info = JSON.parse(line); } catch (error) { continue; }
      if (info.config && info.split) { key = `${info.dataset}|${info.config}|${info.split}` + (item.files ? `|${filesTag(item)}` : ''); item.config = info.config; item.split = info.split; }
      else if (info.mark !== undefined && key) state.positions[key] = info.mark;
      else if (info.rows_done !== undefined) done = info;
    }
  });
  const closed = new Promise((resolve) => child.on('close', resolve));
  const decoder = new TextDecoder('utf-8'), flights = [];
  let pending = '';
  const dispatch = async (text, last) => {
    if (flights.length >= 2) await flights.shift();
    // Граф сохраняется (state.hold) или на странице набирают («проверить», граф слова: запросы за последние PROBE_QUIET мс) —
    // новые куски не идут: иначе каждый шаг ответа ждёт, пока потоки доучат очередной кусок (ответ из 24 символов шёл 12 с).
    // Оба условия — в одном цикле: кусок, дождавшийся конца паузы, не должен войти посреди сохранения.
    while (state.hold || Date.now() < state.probeUntil) {
      if (state.hold) await state.hold; else await new Promise((resolve) => setTimeout(resolve, Math.max(50, state.probeUntil - Date.now())));
    }
    item.read += text.length;
    flights.push(call({type: 'chunk', text, source: item.id, last}).then((answer) => { showStats(answer.stats); }));
  };
  for await (const block of child.stdout) {
    pending += decoder.decode(block, {stream: true});
    if (pending.length >= CHUNK) { const text = pending; pending = ''; await dispatch(text, false); }
  }
  pending += decoder.decode();
  await dispatch(pending, true);
  await Promise.all(flights);
  await closed;
  const seconds = (Date.now() - started) / 1000;
  if (done && key) {
    state.positions[key] = done.rows_done;
    state.chars[key] = (state.chars[key] || 0) + done.chars;
    item.state = 'готово';
    note('feed_end', {dataset: item.dataset, config: item.config, split: item.split, offset, rows_done: done.rows_done, chars: done.chars, seconds: Math.round(seconds),
      rate_m_per_min: Math.round(done.chars / seconds * 60 / 1e5) / 10, page_waited: '—', server_waited: '—', finished: true, broken: false, error: null});
    note('queue_done', {item: item.id, name: item.label || item.dataset, read: item.read, unit: 'символов', seconds, symbols: state.stats ? state.stats.symbols : 0});
    if (state.fill && item.fill && !done.chars) state.fill.skip.add(item.fill);  // датасет кончился
    return;
  }
  // обрыв: повтор с последней метки до трёх раз, дальше — ошибка (в «Под завязку» датасет выпадает из кругов)
  if (item.retries < 3) {
    note('queue_retry', {item: item.id, name: item.label || item.dataset, message: failure || 'лента оборвалась', retry: item.retries + 1});
    await new Promise((resolve) => setTimeout(resolve, 5000));
    add(Object.assign({}, item, {id: undefined, read: 0, state: 'ждёт', retries: item.retries + 1, limit: item.limit ? Math.max(0, item.limit - item.read) : 0}));
    return;
  }
  item.state = 'ошибка';
  if (state.fill && item.fill) state.fill.skip.add(item.fill);
  note('queue_fail', {item: item.id, name: item.label || item.dataset, read: item.read, message: failure || 'лента оборвалась'});
}
// «Под завязку»: круг за кругом те же датасеты, каждый с прочитанного, вперемешку по жанрам; стоп — качество
// постоянного набора не растёт FILL_PATIENCE символов (без набора — память за круг выросла меньше чем на 2 %).
function fillRound() {
  const live = interleave(state.fill.datasets.filter((d) => !state.fill.skip.has(d.label)));
  if (!live.length) { stopFill('датасеты кончились или закрыты'); return false; }
  state.fill.round++;
  state.fill.before = state.stats ? state.stats.bytes : 0;
  note('fill_round', {round: state.fill.round, step: state.fill.step, bytes: state.fill.before, datasets: live.map((d) => d.label), skipped: [...state.fill.skip]});
  for (const d of live) add(Object.assign({}, d, {limit: state.fill.step, fill: d.label}));
  return true;
}
function continueFill() {
  const fill = state.fill, round = fill.round;
  const now = state.stats ? state.stats.bytes : 0, growth = fill.before ? (now - fill.before) / fill.before : 1;
  const fixed = state.stats && state.stats.fixed, right = fixed ? fixed.right : null;
  fill.history.push(`круг ${round}: ${right !== null ? `постоянный набор ${right.toFixed(1)} %, ` : ''}память ${(now / 1048576).toFixed(0)} МБ (${growth >= 0 ? '+' : ''}${(100 * growth).toFixed(1)} %)`);
  if (right !== null) {
    const symbols = state.stats.symbols;
    if (fill.best === undefined || right > fill.best + FILL_GAIN) { fill.best = right; fill.bestRound = round; fill.bestSymbols = symbols; }
    note('fill_quality', {round, right, best: fill.best, bestRound: fill.bestRound, bestSymbols: fill.bestSymbols, symbols, bytes: now});
    if (symbols - fill.bestSymbols >= FILL_PATIENCE && round - fill.bestRound >= 2) {
      stopFill(`качество не растёт ${(FILL_PATIENCE / 1e9).toFixed(0)} млрд символов — лучшее ${fill.best.toFixed(1)} % на ${(fill.bestSymbols / 1e9).toFixed(2)} млрд, сейчас ${right.toFixed(1)} %`);
      return false;
    }
  } else if (round >= 2 && growth < FILL_GROWTH) { stopFill(`граф заполнен — память ${(now / 1048576).toFixed(0)} МБ, за последний круг ${growth >= 0 ? '+' : ''}${(100 * growth).toFixed(1)} %`); return false; }
  if (state.fill.round >= 200) { stopFill('200 кругов — хватит'); return false; }
  return fillRound();
}
function stopFill(reason) {
  if (!state.fill) return;
  const history = state.fill.history;
  state.fill = null;
  for (let n = state.queue.length - 1; n >= 0; n--) if (state.queue[n].fill) { note('queue_drop', {item: state.queue[n].id, name: state.queue[n].label}); state.queue.splice(n, 1); }
  note('fill_stop', {reason, history});
  state.fillNote = `«под завязку»: ${reason}`;
  setStatus(state.fillNote);
}

// ------------------------------------------------------------------ HTTP
// тело запроса — целиком, потом раскодировать (русская буква может разорваться на стыке кусков)
const body = (request) => new Promise((resolve) => { const parts = []; request.on('data', (part) => parts.push(part)); request.on('end', () => { try { const data = Buffer.concat(parts).toString('utf8'); resolve(data ? JSON.parse(data) : {}); } catch (error) { resolve({}); } }); });
const send = (response, status, value) => { response.writeHead(status, {'Content-Type': 'application/json; charset=utf-8', 'Access-Control-Allow-Origin': '*', 'Cache-Control': 'no-store'}); response.end(JSON.stringify(value)); };
const server = http.createServer(async (request, response) => {
  const url = new URL(request.url, `http://127.0.0.1:${PORT}`);
  if (request.method === 'OPTIONS') {
    response.writeHead(204, {'Access-Control-Allow-Origin': '*', 'Access-Control-Allow-Methods': 'GET, POST, OPTIONS', 'Access-Control-Allow-Headers': 'Content-Type'});
    response.end();
    return;
  }
  try {
    if (url.pathname === '/api/graph/ping') return send(response, 200, {ok: true, started: state.started, options: state.options, memoryGB: Math.round(os.totalmem() / 2 ** 30), workers: WORKERS});
    if (url.pathname === '/api/graph/state') return send(response, 200, snapshot());
    if (url.pathname === '/api/graph/events') {
      response.writeHead(200, {'Content-Type': 'text/event-stream; charset=utf-8', 'Access-Control-Allow-Origin': '*', 'Cache-Control': 'no-store', Connection: 'keep-alive'});
      response.write(`data: ${JSON.stringify(Object.assign({type: 'snapshot'}, snapshot()))}\n\n`);
      listeners.add(response);
      const keep = setInterval(() => response.write(': жив\n\n'), 15000);
      request.on('close', () => { clearInterval(keep); listeners.delete(response); });
      return undefined;
    }
    if (request.method !== 'POST') return send(response, 404, {error: 'нет такого'});
    const data = await body(request);
    if (url.pathname === '/api/graph/start') { await start(data.options); return send(response, 200, {stats: state.stats, options: state.options}); }
    if (url.pathname === '/api/graph/fill') {
      if (data.stop) { stopFill('остановлено'); return send(response, 200, {ok: true}); }
      if (!state.started) throw new Error('графа нет — сначала создайте или загрузите');
      if (state.fill) throw new Error('«Под завязку» уже идёт');
      state.fill = {round: 0, before: 0, skip: new Set(), history: [], datasets: data.datasets || [], step: data.step || FILL_STEP[Math.min(5, (state.options && state.options.tables) || 2)]};
      fillRound();
      return send(response, 200, {ok: true, step: state.fill.step});
    }
    if (url.pathname === '/api/graph/add') { if (!state.started) throw new Error('графа нет'); const item = add(data); return send(response, 200, {id: item.id}); }
    if (url.pathname === '/api/graph/see' || url.pathname === '/api/graph/word' || url.pathname === '/api/graph/quiet') state.probeUntil = Date.now() + PROBE_QUIET;
    if (url.pathname === '/api/graph/quiet') return send(response, 200, {ok: true, until: state.probeUntil});  // курсор в поле «Проверить»: очередь кусков — дообучить заранее
    if (url.pathname === '/api/graph/see') {
      if (!state.started) throw new Error('графа нет');
      const answer = await call({type: 'see', text: String(data.text || ''), recall: Boolean(data.recall)});
      journal('probe', {text: String(data.text || '').slice(-80), answer: answer.line, width: answer.recalled ? 'память текста' : answer.width});
      return send(response, 200, answer);
    }
    if (url.pathname === '/api/graph/word') {  // граф слова для карточки страницы
      if (!state.started) throw new Error('графа нет');
      const answer = await call({type: 'word', text: String(data.text || ''), leftText: typeof data.leftText === 'string' ? data.leftText : undefined, share: Number(data.share ?? 0.03), top: Number(data.top ?? 5), depth: Number(data.depth ?? 8), nodes: Number(data.nodes ?? 40), whole: Boolean(data.whole)});
      return send(response, 200, answer.result);
    }
    if (url.pathname === '/api/graph/hier') {  // иерархия (уровень 3): куски по слоям — для карточки страницы
      if (!state.started) throw new Error('графа нет');
      const answer = await call({type: 'hier', top: data.top || 12});
      return send(response, 200, {layers: answer.layers, symbols: answer.symbols});
    }
    if (url.pathname === '/api/graph/save') return send(response, 200, await save(data.name, Boolean(data.whole)));
    if (url.pathname === '/api/graph/autosave') return send(response, 200, (await autosave()) || {skipped: true});  // копия на диске — сейчас
    if (url.pathname === '/api/graph/load') return send(response, 200, await load(data.name, data.options));
    return send(response, 404, {error: 'нет такого'});
  } catch (error) {
    note('error', {message: error.message});
    return send(response, 400, {error: error.message});
  }
});
server.listen(PORT, '127.0.0.1', () => {
  journal('service_start', {port: PORT, workers: WORKERS, memoryGB: Math.round(os.totalmem() / 2 ** 30), autosave: AUTOSAVE_MINUTES, resume: RESUME});
  console.log(`сервис графа: http://127.0.0.1:${PORT}/api/graph/ping (потоков ${WORKERS}, памяти ${Math.round(os.totalmem() / 2 ** 30)} ГБ, копия на диске ${AUTOSAVE_MINUTES ? `раз в ${AUTOSAVE_MINUTES} мин` : 'выключена'})`);
  if (RESUME) resume().catch((error) => { console.error('подъём с копии не удался:', error.message); note('error', {message: `подъём с копии: ${error.message}`}); });
});
if (AUTOSAVE_MINUTES > 0) setInterval(() => { autosave().catch(() => {}); }, AUTOSAVE_MINUTES * 60000);
