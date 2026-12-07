// Файл графа откликов (.dgraph) по частям — для Node, где больше 4 ГБ одним куском не собрать и не прочитать
// (Node 20: Uint8Array до 4 ГБ, readFileSync до 2 ГБ). Формат тот же, что у E.saveParts / E.readFile
// (client/browser-graph/graph_core.js): «DGRAPH1\n», длина заголовка (uint32), заголовок JSON {…meta, layers},
// выравнивание до 8, затем по слоям связи (ключи Float64, счёты Uint32) и узлы, каждая часть выровнена до 8.
'use strict';
const fs = require('fs');

const MAGIC = 'DGRAPH1\n';
const EMPTY_INFO = {bits: 0, threshold: 1, prunes: 0, forgotten: 0};  // как E.emptyPart()
const KINDS = ['edges', 'nodes'];
const STEP = 1 << 28;  // байт за одно чтение или запись (fs — не больше 2 ГБ за вызов)

const pad8 = (offset) => offset + (8 - offset % 8) % 8;
function readExact(fd, bytes, position) {
  for (let done = 0; done < bytes.length;) {
    const n = fs.readSync(fd, bytes, done, Math.min(STEP, bytes.length - done), position + done);
    if (n <= 0) throw new Error('файл графа обрывается');
    done += n;
  }
}

// Заголовок и чтение частей по одной: part(j, kind) → {info, keys, counts} (свои буферы — можно отдать потоку).
function openGraph(file) {
  const fd = fs.openSync(file, 'r'), first = Buffer.alloc(12);
  readExact(fd, first, 0);
  if (first.toString('latin1', 0, 8) !== MAGIC) { fs.closeSync(fd); throw new Error(`${file}: это не файл графа (.dgraph)`); }
  const length = first.readUInt32LE(8), text = Buffer.alloc(length);
  readExact(fd, text, 12);
  const header = JSON.parse(text.toString('utf8'));
  const places = {};
  let offset = pad8(12 + length);
  header.layers.forEach((info, j) => {
    for (const kind of KINDS) {
      const used = info[kind].used;
      places[`${j}:${kind}`] = {keys: offset, counts: pad8(offset + used * 8), used};
      offset = pad8(pad8(offset + used * 8) + used * 4);
    }
  });
  const size = fs.fstatSync(fd).size;
  if (size !== offset) { fs.closeSync(fd); throw new Error(`${file}: ${size} байт, по заголовку должно быть ${offset}`); }
  const part = (j, kind) => {
    const place = places[`${j}:${kind}`], keys = new Float64Array(place.used), counts = new Uint32Array(place.used);
    readExact(fd, new Uint8Array(keys.buffer), place.keys);
    readExact(fd, new Uint8Array(counts.buffer), place.counts);
    return {info: header.layers[j][kind], keys, counts};
  };
  return {header, part, size, close: () => fs.closeSync(fd)};
}

// Запись частями: head — E.meta(g), parts — [{j, kind, info, used}], table(j, kind) → Promise<{keys, counts}>
// (по одной таблице в памяти). Файл пишется под временным именем и переименовывается в конце.
async function writeGraph(file, head, parts, table) {
  const find = (j, kind) => parts.find((p) => p.j === j && p.kind === kind);
  const layers = head.radii.map((_, j) => {
    const info = {};
    for (const kind of KINDS) { const p = find(j, kind); info[kind] = Object.assign({}, p ? p.info : EMPTY_INFO, {used: p ? p.used : 0}); }
    return info;
  });
  const header = Buffer.from(JSON.stringify(Object.assign({}, head, {layers})), 'utf8');
  const temporary = `${file}.part`, fd = fs.openSync(temporary, 'w');
  let offset = 0;
  const write = (bytes) => { for (let done = 0; done < bytes.length;) done += fs.writeSync(fd, bytes, done, Math.min(STEP, bytes.length - done)); offset += bytes.length; };
  const pad = () => { const k = (8 - offset % 8) % 8; if (k) write(new Uint8Array(k)); };
  try {
    const length = Buffer.alloc(4);
    length.writeUInt32LE(header.length, 0);
    write(Buffer.from(MAGIC, 'latin1')); write(length); write(header); pad();
    for (let j = 0; j < layers.length; j++) {
      for (const kind of KINDS) {
        const used = layers[j][kind].used;
        if (used) {
          const {keys, counts} = await table(j, kind);
          if (keys.length !== used || counts.length !== used) throw new Error(`слой ${j} (${kind}): ${keys.length} записей, в заголовке ${used}`);
          write(new Uint8Array(keys.buffer, keys.byteOffset, keys.byteLength)); pad();
          write(new Uint8Array(counts.buffer, counts.byteOffset, counts.byteLength)); pad();
        } else { pad(); pad(); }
      }
    }
    fs.closeSync(fd);
  } catch (error) {
    fs.closeSync(fd);
    fs.rmSync(temporary, {force: true});
    throw error;
  }
  fs.renameSync(temporary, file);
  return offset;
}

module.exports = {openGraph, writeGraph, MAGIC};
