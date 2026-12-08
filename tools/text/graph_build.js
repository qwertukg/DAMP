// Сборка графа откликов вне браузера, на нескольких ядрах (автор 2026-12-06: «делай всё, и на нескольких ядрах и
// ещё»). Ядро — то же, что у страницы (client/browser-graph/graph_core.js): граф, собранный здесь, загружается на
// страницу («Загрузить граф…» или с сервера tools/text/graph_server.py) и доливается дальше.
//
//   node tools/text/graph_build.js --out data/text/graph/имя.dgraph [--widths 1,3,5,7,9,11,13,15,17] [--tables 2] [--workers N]
//        [--hold 2] [--parallel 1] источник…
//   источник: путь к файлу .txt (UTF-8) или hf:владелец/название[:конфигурация[:раздел]][@миллионов символов]
//   (датасет читается из файлов Parquet через tools/text/hf_text.py; токен — HF_TOKEN из .env)
//   --parallel N — сколько источников читать сразу (куски вперемешку, у каждого свой хвост окон); 1 — по очереди
//   По умолчанию (автор 2026-12-06: «все лучшие настройки сделай по умолчанию») — очень большие таблицы (--tables 3),
//   сито 2^25 (--sieve 25), связи слоёв шире 3 по 8 байт (--packed), без таблиц узлов (--no-nodes). Как раньше (граф бит в
//   бит прежний): --tables 2 --sieve 0 --no-packed --nodes; --tables 4 — огромные.
//
// Как делится работа: каждый рабочий поток ведёт свои таблицы — связей или узлов какого-то слоя (у широкого слоя они
// у разных потоков); цепочку узлов поуже он считает сам — она дешёвая, дорогие — таблицы. Главный поток читает текст, нормализует (общий движок
// client/browser/engine.js), нумерует символы, откладывает holdShare % каждого куска для проверки и рассылает куски.
// В конце таблицы собираются в один граф, на отложенном меряется качество, граф сохраняется (.dgraph).
'use strict';
const path = require('path');
const fs = require('fs');
const os = require('os');
const {spawn} = require('child_process');
const {Worker, isMainThread, parentPort, workerData} = require('worker_threads');

const ROOT = path.resolve(__dirname, '..', '..');
const {graphEngine} = require(path.join(ROOT, 'client', 'browser-graph', 'graph_core.js'));
const E = graphEngine();

if (!isMainThread) {
  // Рабочий поток: свои слои. Хвост окон — у каждого источника свой (источники читаются и вперемешку).
  const g = E.create(workerData.options, workerData.owned);
  const tails = new Map();
  parentPort.on('message', (message) => {
    if (message.type === 'chunk') {
      const saved = message.reset ? null : tails.get(message.source);  // хвост окон и растущие куски иерархии — у источника свои
      g.tail = saved ? saved.tail : new Uint8Array(0);
      g.unitState = saved ? saved.units : null;
      E.train(g, new Uint8Array(message.buffer));
      tails.set(message.source, {tail: g.tail, units: g.unitState});
      parentPort.postMessage({type: 'done'});
    } else if (message.type === 'hier') {
      parentPort.postMessage({type: 'hier', layers: E.topUnits(g, 15), stats: E.hierarchyStats(g)});
    } else if (message.type === 'dump') {
      const tables = [], transfer = [];
      for (const id of workerData.owned) {
        const j = Math.floor(id / 2), kind = id % 2 ? 'nodes' : 'edges', table = g[kind][j], {keys, counts} = table.dump(1);
        tables.push({j, kind, info: {bits: table.bits, threshold: table.threshold, prunes: table.prunes, forgotten: table.forgotten}, keys, counts});
        transfer.push(keys.buffer, counts.buffer);
      }
      parentPort.postMessage({type: 'dump', tables}, transfer);
    }
  });
  return;
}

const engine = require(path.join(ROOT, 'client', 'browser', 'engine.js'));

function parse(argv) {
  const args = {widths: [1, 3, 5, 7, 9, 11, 13, 15, 17], tables: 3, workers: 0, hold: 2, parallel: 1, sieve: 25, packed: true, nodeTables: false, out: null, sources: []};
  for (let k = 0; k < argv.length; k++) {
    const value = argv[k];
    if (value === '--widths') args.widths = argv[++k].split(/[,\s]+/).map(Number);
    else if (value === '--tables') args.tables = Number(argv[++k]);
    else if (value === '--workers') args.workers = Number(argv[++k]);
    else if (value === '--hold') args.hold = Number(argv[++k]);
    else if (value === '--parallel') args.parallel = Number(argv[++k]);
    else if (value === '--sieve') args.sieve = Number(argv[++k]);
    else if (value === '--packed') args.packed = true;
    else if (value === '--no-packed') args.packed = false;
    else if (value === '--no-nodes') args.nodeTables = false;
    else if (value === '--nodes') args.nodeTables = true;
    else if (value === '--out') args.out = argv[++k];
    else if (value === '--code') args.code = true;
    else if (value === '--fill') args.fill = Number(argv[++k]);  // доля мест до забывания (по умолчанию 0.6)  // код: без нормализации текста, свой проверочный набор
    else if (value === '--testset') args.testset = argv[++k];
    else if (value === '--coder') args.coder = argv[++k];  // sides (по умолчанию), detectors или windows (прежние окна)
    else args.sources.push(value);
  }
  if (!args.out || !args.sources.length) {
    console.error('нужно: --out файл.dgraph и хотя бы один источник (файл .txt или hf:владелец/название[@млн])');
    process.exit(2);
  }
  return args;
}

// Текст источника кусками (строки): файл — потоком; датасет — из hf_text.py.
async function* readSource(source, g) {
  const decoder = new TextDecoder('utf-8');
  let stream;
  if (source.startsWith('hf:')) {
    const [spec, limit] = source.slice(3).split('@');
    const [dataset, config, split] = spec.split(':');
    const python = path.join(ROOT, '.venv', 'Scripts', 'python.exe');
    const args = ['-X', 'utf8', path.join(ROOT, 'tools', 'text', 'hf_text.py'), dataset, '--reserve-test'];  // проверочный хвост — не для обучения
    if (config) args.push('--config', config);
    if (split) args.push('--split', split);
    if (limit) args.push('--limit', limit);
    const child = spawn(fs.existsSync(python) ? python : 'python', args, {stdio: ['ignore', 'pipe', 'pipe']});
    // hf_text пишет в stderr строку сведений (точные конфигурация и раздел) и в конце — до какой строки дочитано: это
    // «прочитано» графа (sources), чтобы на странице датасет продолжился с этого места.
    let said = '';
    child.stderr.on('data', (data) => { said += data; process.stdout.write(`  ${source}: ${data}`); });
    const closed = new Promise((resolve) => child.on('close', resolve));
    stream = child.stdout;
    let pending = '';
    for await (const block of stream) {
      pending += decoder.decode(block, {stream: true});
      if (pending.length >= 1 << 20) { yield pending; pending = ''; }
    }
    pending += decoder.decode();
    if (pending) yield pending;
    await closed;
    const lines = said.split('\n').filter((line) => line.startsWith('{')).map((line) => { try { return JSON.parse(line); } catch (error) { return {}; } });
    const info = lines.find((line) => line.config), done = lines.find((line) => line.rows_done !== undefined);
    if (info && done) { const key = `${info.dataset}|${info.config}|${info.split}`; g.sources[key] = done.rows_done; g.charsRead[key] = (g.charsRead[key] || 0) + done.chars; }
    return;
  }
  stream = fs.createReadStream(source, {highWaterMark: 4 << 20});
  let pending = '';
  for await (const block of stream) {
    pending += decoder.decode(block, {stream: true});
    if (pending.length >= 1 << 20) { yield pending; pending = ''; }
  }
  pending += decoder.decode();
  if (pending) yield pending;
}

// Читать источник впрок (до depth кусков), пока граф учится на прежних: загрузка датасета не простаивает, когда
// рабочие заняты другим источником.
async function* ahead(source, depth) {
  const items = [];
  let finished = false, failure = null, wake = null, room = null;
  const notify = () => { if (wake) { wake(); wake = null; } };
  (async () => {
    try {
      for await (const item of source) {
        items.push(item);
        notify();
        while (items.length >= depth) await new Promise((resolve) => { room = resolve; });
      }
    } catch (error) { failure = error; }
    finished = true;
    notify();
  })();
  for (;;) {
    if (items.length) {
      const item = items.shift();
      if (room) { room(); room = null; }
      yield item;
    } else if (failure) throw failure;
    else if (finished) return;
    else await new Promise((resolve) => { wake = resolve; });
  }
}

async function main() {
  const args = parse(process.argv.slice(2));
  const options = {widths: args.widths, tables: args.tables, holdShare: args.hold, sieve: args.sieve, gate: 5, measureEvery: 3};
  if (args.packed) options.packed = true;  // только если заданы: без них заголовок графа — как раньше
  if (!args.nodeTables) options.nodeTables = false;
  if (args.code) options.text = 'code';
  if (args.fill) options.fill = args.fill;
  if (args.testset) options.testset = args.testset;
  // кодировщик: «стороны» по умолчанию (автор 2026-12-06: L, M, R у буквы на каждом слое, без узла места); --coder detectors
  // — прежний узел места; --coder windows — прежние окна (граф бит в бит прежний)
  if (args.coder !== 'windows') options.coder = args.coder || 'sides';
  const g = E.create(options, []);  // главный: алфавит, отложенное, итоги; таблицы — у рабочих
  g.owned = null;
  g.sources = {};  // что прочитано из датасетов (hf:…) — в файл графа: до какой строки и сколько символов
  g.charsRead = {};
  // Таблицы по потокам: таблица 2j — связи слоя j, 2j + 1 — узлы; цена — размер таблицы (промахи памяти) и цепочка
  // слоёв поуже; самая дорогая — потоку, у которого пока меньше всего.
  const L = g.radii.length, ids = Array.from({length: 2 * L}, (_, id) => id).filter((id) => id % 2 === 0 || E.hasNodes(options));
  const count = Math.max(1, Math.min(ids.length, args.workers || Math.min(ids.length, os.cpus().length - 2)));  // потоков не больше, чем таблиц
  const cost = (id) => E.layerCost(options, g.radii, id);
  const owned = Array.from({length: count}, () => []), load = new Float64Array(count);
  for (const id of ids.sort((x, y) => cost(y) - cost(x))) { const k = load.indexOf(Math.min(...load)); owned[k].push(id); load[k] += cost(id); }
  const workers = owned.map((tables) => new Worker(__filename, {workerData: {options, owned: tables.sort((a, b) => a - b)}}));
  const waiting = workers.map(() => []);
  workers.forEach((worker, n) => worker.on('message', (message) => { const resolve = waiting[n].shift(); if (resolve) resolve(message); }));
  const ask = (n, message, transfer) => new Promise((resolve) => { waiting[n].push(resolve); workers[n].postMessage(message, transfer); });
  const name = (id) => `${id % 2 ? 'у' : 'с'}${2 * g.radii[Math.floor(id / 2)] + 1}`;  // с9 — связи слоя 9, у9 — узлы
  console.log(`слои ${g.radii.map((r) => 2 * r + 1).join('·')}, таблицы ${args.tables}, потоков ${count}: ${owned.map((tables) => tables.map(name).join('+')).join(' | ')}`);

  const started = Date.now();
  let inFlight = Promise.resolve(), gate = Promise.resolve(), lastReport = started;
  // Куски уходят всем рабочим в одном порядке; впереди — не больше одного куска (gate — очередь отправок, когда
  // источников несколько).
  const send = (symbols, source, resetBefore) => (gate = gate.then(async () => {
    await inFlight;
    inFlight = Promise.all(workers.map((_, n) => { const copy = symbols.slice(); return ask(n, {type: 'chunk', buffer: copy.buffer, source, reset: resetBefore}, [copy.buffer]); }));
  }));
  // Один источник: читается впрок, кодируется, кусок за куском уходит рабочим (каждый — со своим хвостом окон).
  const readOne = async (source, id) => {
    console.log(`источник: ${source}`);
    let reset = true;  // новый источник — окна заново
    for await (const text of ahead(readSource(source, g), 4)) {
      const symbols = E.encode(g, engine.split(g.options.text === 'code' ? E.codeClean(text) : engine.clean(text)), true);
      g.symbols += symbols.length;
      g.chunks++;
      const hold = Math.floor(symbols.length * args.hold / 100);
      if (hold >= 200) {
        await send(symbols.subarray(0, symbols.length - hold), id, reset);
        E.sample(g, symbols.subarray(symbols.length - hold));
        g.held += hold;
        reset = true;  // за отложенным — окна заново
      } else {
        await send(symbols, id, reset);
        reset = false;
      }
      g.trained += symbols.length - (hold >= 200 ? hold : 0);
      if (Date.now() - lastReport > 5000) {
        lastReport = Date.now();
        const seconds = (Date.now() - started) / 1000;
        console.log(`  ${(g.symbols / 1e6).toFixed(0)} млн символов, ${(g.trained / seconds / 1e6).toFixed(2)} млн/с, ${seconds.toFixed(0)} с`);
      }
    }
    console.log(`источник прочитан: ${source}`);
  };
  // --parallel N: N источников читаются сразу (датасеты качаются медленнее, чем граф учится); кончился один — берётся
  // следующий. 1 — по очереди, как раньше (граф тот же бит в бит).
  let next = 0;
  const lane = async () => { while (next < args.sources.length) { const id = next++; await readOne(args.sources[id], id); } };
  await Promise.all(Array.from({length: Math.max(1, Math.min(args.parallel, args.sources.length))}, lane));
  await gate;
  await inFlight;
  const seconds = (Date.now() - started) / 1000;
  // Иерархия (уровень 3, куски по слоям) — сводка и самые сильные куски буквами.
  if (options.coder === 'detectors' || options.coder === 'sides') {
    const letter = (s) => (s === E.OTHER ? '¤' : g.alphabet[s] === '\n' ? '⏎' : g.alphabet[s]);
    for (let n = 0; n < count; n++) {
      const {layers, stats: hier} = await ask(n, {type: 'hier'});
      for (const layer of layers) {
        const h = hier.find((x) => x.j === layer.j) || {};
        console.log(`куски, ширина ${2 * g.radii[layer.j] + 1}: прошло ${(h.closed / 1e6).toFixed(2)} млн, средняя длина ${(h.letters / Math.max(1, h.closed)).toFixed(1)}, ` +
          `разных ${(h.units / 1e3).toFixed(0)} тыс.; сильнейшие от 3 букв: ${layer.long.slice(0, 12).map((u) => `«${u.letters.map(letter).join('')}${u.length > u.letters.length ? '…' : ''}» ${u.count}`).join(' · ')}`);
      }
    }
  }
  // Таблицы рабочих → один граф.
  for (let n = 0; n < count; n++) {
    const {tables} = await ask(n, {type: 'dump'});
    for (const table of tables) g[table.kind][table.j] = E.restoreTable(options, g.radii[table.j], table.kind, table.info, table.keys, table.counts);
  }
  workers.forEach((worker) => worker.terminate());
  g.busy = seconds * 1000;
  E.measure(g);
  const buffer = E.save(g, 2);
  fs.mkdirSync(path.dirname(path.resolve(args.out)), {recursive: true});
  fs.writeFileSync(args.out, Buffer.from(buffer));
  const stats = E.stats(g, null);
  console.log(`готово: ${(g.trained / 1e6).toFixed(1)} млн символов в граф за ${seconds.toFixed(0)} с (${(g.trained / seconds / 1e6).toFixed(2)} млн/с), память графа ${(stats.bytes / 1048576).toFixed(1)} МБ, файл ${(buffer.byteLength / 1048576).toFixed(1)} МБ → ${args.out}`);
  console.log(`отложенный текст (${g.quality.n} запросов): верный следующий ${g.quality.right.toFixed(1)} %, 4 подряд ${g.quality.four.toFixed(1)} %, молчит ${g.quality.silent.toFixed(1)} %`);
  console.log(`слои: ${stats.layers.map((layer) => `${layer.width}: связей ${layer.edges}, порог ${layer.threshold}`).join('; ')}`);
}

main().catch((error) => { console.error(error); process.exit(1); });
