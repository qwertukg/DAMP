// «Что прочитано» в файле графа (.dgraph): до какой строки и сколько символов из каждого датасета. Нужен для графов,
// сохранённых до того, как граф стал это помнить (автор 2026-12-06: «кажется, граф не помнит то, что уже прочитано»):
// вписать позиции — и кнопки страницы продолжат датасеты с них, без повтора текста.
//
//   node tools/text/graph_sources.js вход.dgraph выход.dgraph "датасет|конфигурация|раздел=строк[:символов]" …
//   node tools/text/graph_sources.js вход.dgraph                      — только показать, что записано
//
// Ключ — как в странице: точные конфигурация и раздел (их печатает tools/text/hf_text.py в stderr), например
// "deepvk/cultura_ru_edu|default|train=15753:100011887".
'use strict';
const fs = require('fs');
const path = require('path');
const ROOT = path.resolve(__dirname, '..', '..');
const {graphEngine} = require(path.join(ROOT, 'client', 'browser-graph', 'graph_core.js'));
const E = graphEngine();

const [input, output, ...pairs] = process.argv.slice(2);
if (!input) { console.error('нужно: вход.dgraph [выход.dgraph "ключ=строк[:символов]" …]'); process.exit(2); }
const file = fs.readFileSync(input);
const g = E.load(file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength));
g.sources = g.sources || {};
g.charsRead = g.charsRead || {};
const show = () => {
  const keys = [...new Set([...Object.keys(g.sources), ...Object.keys(g.charsRead)])];
  if (!keys.length) console.log('  ничего не записано');
  for (const key of keys) console.log(`  ${key}: до строки ${g.sources[key] ?? '—'}, символов ${g.charsRead[key] ?? '—'}`);
};
console.log(`${input}: ${(g.symbols / 1e6).toFixed(1)} млн символов, слои ${g.radii.map((r) => 2 * r + 1).join('·')}; прочитано:`);
show();
if (!output) process.exit(0);
for (const pair of pairs) {
  const [key, value] = pair.split('=');
  const [rows, chars] = value.split(':').map(Number);
  if (!key.split('|')[2] || !Number.isFinite(rows)) { console.error(`не понял «${pair}»: нужно "датасет|конфигурация|раздел=строк[:символов]"`); process.exit(2); }
  g.sources[key] = rows;
  if (Number.isFinite(chars)) g.charsRead[key] = chars;
}
const buffer = E.save(g, 1);  // в файле уже только записи не реже двух раз — сохраняются все
fs.writeFileSync(output, Buffer.from(buffer));
console.log(`записано в ${output}:`);
show();
