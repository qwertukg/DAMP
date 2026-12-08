'use strict';
// Сводная таблица по шагам: те же столбцы, что в report.js, строки — шаги по порядку; лучшее в колонке жирным.
//   node tools/text/saturation/steps.js <папка с результатами> <wp|cultura> <Всё|Повторилось|Частое|Затухание>
const fs = require('fs'), path = require('path');
const dir = process.argv[2], text = process.argv[3], rule = process.argv[4];
const load = f => JSON.parse(fs.readFileSync(path.join(dir, f), 'utf8'));
// для каждого шага: файлы полного прогона и прогона с настоящим забыванием (строка «Затухание» берётся из второго, если он есть)
const STEPS = [
  ['1. Исходный граф, 12 уровней', `step1-${text}`, null],
  ['2. Эпизоды в буфере, 8 уровней', `step2-${text}`, null],
  ['3. Забывание по ходу, рост по одному узлу', `step2-${text}`, [`step3-${text}-grow-tau250000`, `step3-${text}-grow-halves`]],
  ['4. Шесть уровней', `step4-${text}-lv6`, [`step4-${text}-lv6-tau250000`, `step4-${text}-lv6-grow-halves`]],
  ['5. Слияние плиток по общей части', `step5-${text}-3_1_5_2`, [`step5-${text}-3_1_5_2-grow`, `step5-${text}-3_1_5_2-grow-halves`]],
  ['6. Второй уровень над узлами (его узлы)', `step6-${text}-s2`, [`step6-${text}-s2-online`, `step6-${text}-s2-online-halves`]],
  ['7. Две боковые иерархии', `step7-${text}`, [`step7-${text}-grow`, `step7-${text}-grow-halves`]],
];
const ru = (v, d) => v.toFixed(d).replace('.', ',');
const count = v => v >= 1e6 ? ru(v / 1e6, v >= 1e7 ? 1 : 2) + ' млн' : v >= 1000 ? ru(v / 1000, v >= 1e5 ? 0 : 1) + ' тыс.' : String(v);
const cell = (t, v) => ({ text: t, value: v }), none = cell('—', null);
const pct = v => v === null || v === undefined || Number.isNaN(v) ? none : cell(ru(100 * v, 1) + ' %', Math.round(1000 * v));
const rows = STEPS.map(([name, base, decay]) => {
  const useDecay = rule === 'Затухание' && decay, d = load((useDecay ? decay[0] : base) + '.json'), h = load((useDecay ? decay[1] : base + '-halves') + '.json').halves[rule];
  const r = d.report[d.report.length - 1], p = d.report[d.report.length - 2], x = r.rules[rule], y = p.rules[rule];
  const total = h.total.reduce((a, b) => a + b, 0), shared = h.shared.reduce((a, b) => a + b, 0);
  return { name, cells: [cell(count(x.total), x.total), cell('×' + ru(x.total / y.total, 2), Math.round(100 * x.total / y.total)), cell(ru(x.total / r.mark, 2), Math.round(100 * x.total / r.mark)),
    pct(x.covNew), pct(x.covOwn), pct(x.covRecent), pct(total ? shared / total : null), pct(x.sameFar), pct(x.sameNear)] };
});
const head = ['Шаг', 'Узлов', 'Рост при удвоении', 'Узлов на символ', 'Покрытие нового', 'Покрытие своего', 'Покрытие свежего своего', 'Воспроизводимость', 'Тот же путь: помеха за 3', 'Тот же путь: помеха рядом'];
const better = ['min', 'min', 'min', 'max', 'max', 'max', 'max', 'max', 'max'];
console.log('| ' + head.join(' | ') + ' |'); console.log('|' + head.map(() => '---').join('|') + '|');
const best = better.map((dir2, i) => { const vals = rows.map(r => r.cells[i].value).filter(v => v !== null); return dir2 === 'min' ? Math.min(...vals) : Math.max(...vals); });
for (const r of rows) console.log('| ' + [r.name, ...r.cells.map((c, i) => c.value !== null && c.value === best[i] ? '**' + c.text + '**' : c.text)].join(' | ') + ' |');
