'use strict';
// Таблицы результатов теста насыщения — всегда одного вида; лучшее значение в каждой колонке выделено жирным.
//   node tools/text/saturation/report.js основной.json половины.json [затухание.json затухание-половины.json]
// Если даны третий и четвёртый файлы, строка «Затухание» и таблица зон для неё берутся из них
// (прогон, где слабые узлы на самом деле удаляются по ходу чтения).
// Лучшее: узлов, рост и узлов на символ — чем меньше, тем лучше; остальное — чем больше, тем лучше.
const fs = require('fs');
const load = f => f && f !== '-' ? JSON.parse(fs.readFileSync(f, 'utf8')) : null;
const main = load(process.argv[2]), halves = load(process.argv[3]), decay = load(process.argv[4]), decayHalves = load(process.argv[5]);
const RULES = ['Всё', 'Повторилось', 'Частое', 'Затухание'], ZONES = ['Ближние (±2 буквы)', 'Средние (±8 букв)', 'Дальние (±32 буквы)'];
const ru = (v, d) => v.toFixed(d).replace('.', ',');
const count = v => v >= 1e6 ? ru(v / 1e6, v >= 1e7 ? 1 : 2) + ' млн' : v >= 1000 ? ru(v / 1000, v >= 1e5 ? 0 : 1) + ' тыс.' : String(v);
const cell = (text, value) => ({ text, value });
const none = cell('—', null);
const pct = v => v === null || v === undefined || Number.isNaN(v) ? none : cell(ru(100 * v, 1) + ' %', Math.round(1000 * v));
const growth = (a, b) => b ? cell('×' + ru(a / b, 2), Math.round(100 * a / b)) : none;
const source = rule => rule === 'Затухание' && decay ? [decay, decayHalves] : [main, halves];
const last = d => d.report[d.report.length - 1], prev = d => d.report[d.report.length - 2];
const repro = (h, rule, zone) => { if (!h) return null; const v = h.halves[rule]; if (zone === undefined) { const t = v.total.reduce((a, b) => a + b, 0); return t ? v.shared.reduce((a, b) => a + b, 0) / t : null; } return v.total[zone] ? v.shared[zone] / v.total[zone] : null; };
// печать таблицы: better[i] — 'min' или 'max' для колонки i; лучшие значения (и равные им) — жирным
function table(head, better, rows) {
  console.log('| ' + head.join(' | ') + ' |'); console.log('|' + head.map(() => '---').join('|') + '|');
  const best = better.map((dir, i) => { const vals = rows.map(r => r.cells[i].value).filter(v => v !== null); return vals.length ? (dir === 'min' ? Math.min(...vals) : Math.max(...vals)) : null; });
  for (const r of rows) console.log('| ' + [r.name, ...r.cells.map((c, i) => c.value !== null && c.value === best[i] ? '**' + c.text + '**' : c.text)].join(' | ') + ' |');
}
table(['Правило', 'Узлов', 'Рост при удвоении', 'Узлов на символ', 'Покрытие нового', 'Покрытие своего', 'Покрытие свежего своего', 'Воспроизводимость', 'Тот же путь: помеха за 3', 'Тот же путь: помеха рядом'],
  ['min', 'min', 'min', 'max', 'max', 'max', 'max', 'max', 'max'],
  RULES.map(rule => { const [d, h] = source(rule), r = last(d).rules[rule], p = prev(d).rules[rule];
    return { name: rule, cells: [cell(count(r.total), r.total), growth(r.total, p.total), cell(ru(r.total / last(d).mark, 2), Math.round(100 * r.total / last(d).mark)), pct(r.covNew), pct(r.covOwn), pct(r.covRecent), pct(repro(h, rule)), pct(r.sameFar), pct(r.sameNear)] }; }));
for (const rule of ['Всё', 'Затухание']) {
  const [d, h] = source(rule), r = last(d).rules[rule], p = prev(d).rules[rule], levels = r.perLevel.length;
  console.log('\nЗоны уровней, правило «' + rule + '»\n');
  table(['Зона', 'Узлов', 'Рост при удвоении', 'Новый текст знает узел: первый — последний уровень зоны', 'Воспроизводимость'], ['min', 'min', 'max', 'max'],
    ZONES.map((zone, z) => {
      const [first, lastLevel] = (d.zones || [[0, 3], [4, 7], [8, 11]])[z];
      if (first >= levels) return { name: zone, cells: [none, none, none, none] };
      const a = r.knownNew[first], b = r.knownNew[Math.min(lastLevel, levels - 1)];
      return { name: zone, cells: [cell(count(r.bands[z]), r.bands[z]), growth(r.bands[z], p.bands[z]), cell(ru(100 * a, 1) + ' — ' + ru(100 * b, 1) + ' %', Math.round(1000 * (a + b))), pct(repro(h, rule, z))] };
    }));
}
const m = last(main);
console.error('память ' + main.mem + ', уровней ' + main.levels + ', режим ' + main.mode + ', буфер ' + main.buffer + (decay ? ' | затухание по ходу: узлов в графе ' + last(decay).nodes + ', наибольшее ' + last(decay).peak + ', чисток ' + last(decay).sweeps : '') + ' | всего узлов ' + m.nodes + ', слито ' + m.merged);
