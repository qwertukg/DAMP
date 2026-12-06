"""Страница «нечёткий поиск в браузере» (client/browser/): её движок на JavaScript считает то же, что система на Python —
нормализацию, символы, коды уровней, отклик на набранный текст и близость двух текстов. Сверку ведёт node
(tools/text/browser_check.js); без node тест пропускается."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("RERUN", "off")

import numpy as np  # noqa: E402

from damp_api import Damp  # noqa: E402

from damp import settings  # noqa: E402
from damp.cycle.text_levels import BookMemory  # noqa: E402
from damp.logging import LOGGER  # noqa: E402
from damp.stimuli.text import TextSymbols  # noqa: E402

from tests.test_text_levels import BOOK  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
WIDTHS = (1, 2, 3, 4, 5, 6, 8, 9, 12, 16, 25, 27)  # слои вдвое и втрое, другие основания и ширины без основания
# Вёрстка, которую убирает нормализация: перенос слова, перевод строки посреди предложения, номер страницы перед разрывом,
# пробелы Юникода и табуляция, невидимые знаки, виды кавычек и тире, знак над буквой, буква формулы, заглавные.
MESSY = [
    "Огра-\nниченный  набор\tслов\r\nи  строк.\n\n\n12\n\n\fНовая страница — «ёлочки», “лапки” и ‘одиночные’.",
    "длина  кода\nне зависит от числа\nДетекторов – и это​ удобно; x̄ и ỹ — знаки над буквой, \U0001d465 — буква формулы\n\U0001d465 дальше",
    "строка без конца ",
    "Σ и ς; İstanbul; ǅ; 3-\nй день и 2²\nстепень",
    "",
]
QUERIES = ["детекторы ", "раскладка ", "Широкие детекторы ", "код ", "аа", "окно\n", "Широкие детекторы видят даль", "ко", "к", "окно вним", "ОКНО ВНИМ", "плоскости.\n", "漢字漢字 漢字", "", "абырвалг", "  ",
           "раскладка сводит", "код", "детектор ", "узкие детекторы различают ближний порядок", "x̄"]
PAIRS = [("проверка", "прверка"), ("раскладка", "раскладки"), ("проверка", "детектор"), ("Проверка", "проверка"), ("", "код"), ("проверка", "шум")]


class BrowserEngineTest(unittest.TestCase):
    def test_book_text_is_the_file_as_it_is(self) -> None:
        """Сырой текст книги для страницы в браузере — файл как есть, без нормализации."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "book.txt"
            path.write_text(MESSY[0], encoding="utf-8", newline="")
            self.assertEqual(Damp(log_file=False).cycle.book_text(path), MESSY[0])

    def _compare(self, rules: dict[str, object], windows: str = "cursor") -> dict:
        """Эталон Python на книге теста при настройках rules (поверх настроек проекта) и ответ сверки движка браузера."""
        raw = MESSY[0] + "\n" + BOOK
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "book.txt"
            path.write_text(raw, encoding="utf-8", newline="")
            with settings.overridden({"TEXT_DETECTORS": False, **rules}), LOGGER.quiet():
                memory = BookMemory.build(path, widths=WIDTHS, map_points=300, windows=windows)
                seen = [(query, memory.see(query)) for query in QUERIES]
                near = [(first, second, memory.closeness(first, second)) for first, second in PAIRS]
                options = {
                    "widths": list(WIDTHS), "codeLength": int(settings.TEXT_KEYHOLE_CODE_LENGTH), "lambda": float(settings.TEXT_ACTIVATION_LAMBDA),
                    "band": float(settings.TEXT_VOTE_BAND), "branches": int(settings.TEXT_COMPLETE_BRANCHES),
                    "reach": float(settings.TEXT_COMPLETE_REACH), "floor": float(settings.TEXT_COMPLETE_FLOOR),
                    "lowercase": bool(settings.TEXT_LOWERCASE), "blankBits": bool(settings.TEXT_BLANK_SYMBOL_BITS),
                    "unfilledExact": bool(settings.TEXT_UNFILLED_EXACT), "windows": windows,
                    "fitSymbols": int(settings.TEXT_FIT_SYMBOLS), "fitBudget": int(settings.TEXT_FIT_BUDGET),
                    # Правило ответа «узнанный отрезок» и правило молчания — в обеих версиях (этап вывода).
                    "stretch": bool(settings.TEXT_STRETCH), "known": float(settings.TEXT_KNOWN), "gate": int(settings.TEXT_GATE),
                    # Места на первом шаге — по указателю «бит → коды», как в Python; дерево книги (по умолчанию в
                    # браузере при окнах по центру) сверяется с ним отдельно (test_tree_index_answers_like_codes).
                    "index": "codes",
                }
            try:
                reference = {
                    "raw": raw,
                    "options": options,
                    "normalise": [{"raw": sample, "symbols": TextSymbols.split(TextSymbols.clean(sample))} for sample in MESSY],
                    "symbols": memory.line.symbols(),
                    "alphabet": list(memory.line.alphabet),
                    # С окнами на весь текст Python хранит код у каждой позиции, браузер — разные коды: числа не сверяются.
                    "distinct": {str(level.width): int(level.distinct) for level in memory.levels} if windows == "cursor" else None,
                    # Коды позиций бит в бит (у окон на весь текст и по центру код хранится у каждой позиции книги).
                    "codes": None if windows == "cursor" else [
                        {"width": level.width, "place": place,
                         "bits": np.flatnonzero(np.unpackbits(level.codes[place])[: level.coder.code_length]).tolist()}
                        for level in memory.levels
                        for place in sorted({0, 1, 2, 5, 17, 100, 301, memory.line.count - 2, memory.line.count - 1})
                    ],
                    "see": [
                        {"text": query, "levels": [
                            {"width": level.width, "best": level.best, "full": level.full, "voters": level.voters,
                             "continuations": [{"symbols": list(branch.symbols), "strength": list(branch.strength)} for branch in level.branches],
                             **({} if windows == "cursor" else {"span": level.span})}
                            for level in sight.levels],
                         **({} if windows == "cursor" else {"known": sight.known, "silent": sight.silent})}
                        for query, sight in seen
                    ],
                    "pairs": [
                        {"first": first, "second": second, "levels": [
                            {"width": level.width, "first": level.first_ones, "second": level.second_ones, "shared": level.shared,
                             "similarity": level.similarity} for level in levels]}
                        for first, second, levels in near
                    ],
                }
            finally:
                memory.release()
            target = Path(folder) / "reference.json"
            target.write_text(json.dumps(reference, ensure_ascii=False), encoding="utf-8")
            done = subprocess.run(["node", str(ROOT / "tools" / "text" / "browser_check.js"), str(target)], capture_output=True, check=False)
        self.assertEqual(done.returncode, 0, done.stderr.decode("utf-8", "replace")[-2000:])
        return json.loads(done.stdout.decode("utf-8"))

    @unittest.skipUnless(shutil.which("node"), "нет node: движок браузера сверить нечем")
    def test_engine_equals_python(self) -> None:
        """Движок браузера и Python дают одно и то же на книге теста: символы, алфавит, число разных кодов на окнах со
        слоями вдвое и втрое, отклики (сходство, число мест, продолжения и их сила) и близость пар текстов."""
        answer = self._compare({})
        self.assertEqual(answer["failures"], [])
        self.assertEqual(answer["checked"], {"see": len(QUERIES), "pairs": len(PAIRS), "normalise": len(MESSY), "levels": len(WIDTHS), "codes": 0})
        # Настройки движка по умолчанию — значения client/config.toml: страница в браузере конфиг не читает.
        defaults = answer["defaults"]
        self.assertEqual(defaults["widths"], sorted(int(width) for width in settings.TEXT_KEYHOLE_WIDTHS))
        self.assertEqual(
            (defaults["codeLength"], defaults["lambda"], defaults["band"], defaults["branches"], defaults["reach"], defaults["floor"], defaults["lowercase"]),
            (int(settings.TEXT_KEYHOLE_CODE_LENGTH), float(settings.TEXT_ACTIVATION_LAMBDA), float(settings.TEXT_VOTE_BAND),
             int(settings.TEXT_COMPLETE_BRANCHES), float(settings.TEXT_COMPLETE_REACH), float(settings.TEXT_COMPLETE_FLOOR), bool(settings.TEXT_LOWERCASE)),
        )
        self.assertEqual(defaults["blankBits"], bool(settings.TEXT_BLANK_SYMBOL_BITS))
        self.assertEqual(defaults["index"], "tree")  # в браузере при окнах по центру места ищет дерево книги
        self.assertEqual((defaults["stretch"], defaults["known"], defaults["gate"]),
                         (bool(settings.TEXT_STRETCH), float(settings.TEXT_KNOWN), int(settings.TEXT_GATE)))
        self.assertEqual(defaults["unfilledExact"], bool(settings.TEXT_UNFILLED_EXACT))
        self.assertEqual((defaults["fitSymbols"], defaults["fitBudget"]), (int(settings.TEXT_FIT_SYMBOLS), int(settings.TEXT_FIT_BUDGET)))
        # В браузере по умолчанию — окна на весь текст и сверка всего набранного (слово автора 2026-12-05: «сделай в
        # браузере это»); у страницы с картами настройка TEXT_WINDOWS прежняя.
        # С 2026-12-05 — окна по центру позиции со своими битами слева и справа (слово автора «включай»).
        self.assertEqual(defaults["windows"], "centre")

    @unittest.skipUnless(shutil.which("node"), "нет node: движок браузера проверить нечем")
    def test_centred_windows_find_the_typed_piece(self) -> None:
        """Окна по центру позиции (режим браузера по умолчанию): кусок книги находит ровно свои места, достраивается
        тем, что за ними стоит, и началом — тем, что стояло перед ним; опечатка в середине место не сбивает."""
        script = (
            "const engine = require(process.argv[1]); const text = process.argv[2];"
            "const memory = new engine.Memory({widths: [1, 2, 4, 16]}).build(text);"
            "const symbols = Array.from(memory.index, (n) => memory.alphabet[n]), joined = symbols.join('');"
            "const found = [];"
            "for (const at of [300, 700, 1100, 1500]) {"
            "  const typed = joined.slice(at - 24, at), level = memory.see(typed).levels[3];"
            "  let exact = 0; for (let k = joined.indexOf(typed); k >= 0; k = joined.indexOf(typed, k + 1)) exact++;"
            "  const broken = typed.slice(0, 12) + (typed[12] === 'ж' ? 'щ' : 'ж') + typed.slice(13);"
            "  found.push({best: level.best, voters: level.voters, exact, next: level.continuations[0].symbols[0], truth: joined[at],"
            "    back: level.before[0].symbols[0], truthBack: joined[at - 25], brokenNext: memory.see(broken).levels[3].continuations[0].symbols[0]});"
            "}"
            "process.stdout.write(JSON.stringify({windows: memory.options.windows, found}));"
        )
        done = subprocess.run(["node", "-e", script, str(ROOT / "client" / "browser" / "engine.js"), BOOK],
                              capture_output=True, check=False)
        self.assertEqual(done.returncode, 0, done.stderr.decode("utf-8", "replace")[-2000:])
        answer = json.loads(done.stdout.decode("utf-8"))
        self.assertEqual(answer["windows"], "centre")
        for item in answer["found"]:
            self.assertEqual(item["best"], 1.0)
            self.assertEqual(item["voters"], item["exact"])  # ровно те места, где кусок стоит
            self.assertEqual(item["next"], item["truth"])
            self.assertEqual(item["back"], item["truthBack"])
            self.assertEqual(item["brokenNext"], item["truth"])

    @unittest.skipUnless(shutil.which("node"), "нет node: движок браузера проверить нечем")
    def test_tree_index_answers_like_codes(self) -> None:
        """Без записей индекса (index: 'tree' — места ищет дерево книги, коды мест пересчитываются из книги) куски книги и
        они же с заменой в середине находят те же места и достраиваются так же, как по указателю «бит → коды»; памяти
        меньше; при окнах на сетке дерева нет — там всегда указатель."""
        script = (
            "const engine = require(process.argv[1]); const text = process.argv[2];"
            "const tree = new engine.Memory({widths: [1, 2, 4, 16]}).build(text);"
            "const codes = new engine.Memory({widths: [1, 2, 4, 16], index: 'codes'}).build(text);"
            "const grid = new engine.Memory({widths: [2, 4], windows: 'text'}).build(text);"
            "const symbols = Array.from(tree.index, (n) => tree.alphabet[n]), joined = symbols.join('');"
            "const pack = (sight) => JSON.stringify(sight.levels.map((level) => [level.width, level.voters, level.span,"
            "  level.continuations.map((b) => b.symbols.join('')), level.before.map((b) => b.symbols.join(''))]));"
            "let same = 0, all = 0;"
            "for (const at of [200, 450, 700, 950, 1200, 1450, 1700, 1900]) for (const length of [8, 16, 24]) {"
            "  const typed = joined.slice(at - length, at), broken = typed.slice(0, length >> 1) + (typed[length >> 1] === 'ж' ? 'щ' : 'ж') + typed.slice((length >> 1) + 1);"
            "  for (const query of [typed, broken]) { all++; if (pack(tree.see(query)) === pack(codes.see(query))) same++; }"
            "}"
            "process.stdout.write(JSON.stringify({same, all, tree: tree.summary(), codes: codes.summary().bytes, grid: grid.summary()}));"
        )
        done = subprocess.run(["node", "-e", script, str(ROOT / "client" / "browser" / "engine.js"), BOOK], capture_output=True, check=False)
        self.assertEqual(done.returncode, 0, done.stderr.decode("utf-8", "replace")[-2000:])
        found = json.loads(done.stdout.decode("utf-8"))
        self.assertEqual(found["same"], found["all"])
        self.assertIsNotNone(found["tree"]["tree"])
        self.assertTrue(all(level["tree"] and level["postings"] is None for level in found["tree"]["levels"]))
        self.assertLess(found["tree"]["bytes"], found["codes"])
        self.assertIsNone(found["grid"]["tree"])
        self.assertTrue(all(not level["tree"] for level in found["grid"]["levels"]))

    @unittest.skipUnless(shutil.which("node"), "нет node: движок браузера проверить нечем")
    def test_recognised_stretch_and_silence(self) -> None:
        """Правило ответа «узнанный отрезок» (движок страницы; этап вывода, шаг 4): знакомый кусок узнаётся целиком; при
        пропуске буквы и после незнакомого начала отвечает узнанный конец набранного, а начало достраивается своим
        отрезком от первой позиции; на бессмыслице память молчит на всех уровнях."""
        script = (
            "const engine = require(process.argv[1]); const text = process.argv[2];"
            "const memory = new engine.Memory({widths: [1, 2, 4, 16], stretch: true, known: 0.85, gate: 4}).build(text);"
            "const symbols = Array.from(memory.index, (n) => memory.alphabet[n]), joined = symbols.join('');"
            "const top = (sight, side) => sight.levels.map((level) => (level[side][0] ? level[side][0].symbols[0] : null));"
            "const at = 700, piece = joined.slice(at - 24, at), found = {truth: joined[at], truthBack: joined[at - 25]};"
            "const seen = (typed) => { const sight = memory.see(typed);"
            "  return {known: sight.known, next: top(sight, 'continuations'), back: top(sight, 'before'), spans: sight.levels.map((level) => level.span)}; };"
            "found.own = seen(piece);"
            "found.gap = seen(piece.slice(0, 12) + piece.slice(13));"
            "found.tail = seen('ъэюъэюъэ' + piece.slice(-14));"
            "found.noise = seen('ъэюъэюъэ');"
            "process.stdout.write(JSON.stringify(found));"
        )
        done = subprocess.run(["node", "-e", script, str(ROOT / "client" / "browser" / "engine.js"), BOOK],
                              capture_output=True, check=False)
        self.assertEqual(done.returncode, 0, done.stderr.decode("utf-8", "replace")[-2000:])
        found = json.loads(done.stdout.decode("utf-8"))
        truth, back = found["truth"], found["truthBack"]
        # Знакомый кусок: узнан весь, с обоих концов; широкие уровни достраивают верно в обе стороны.
        self.assertEqual((found["own"]["known"]["after"], found["own"]["known"]["before"]), (24, 24))
        self.assertEqual((found["own"]["next"][2:], found["own"]["back"][2:]), ([truth, truth], [back, back]))
        # Пропуск буквы в середине: узнан конец набранного (не всё), ответ тот же; начало — по своему отрезку от первой
        # позиции, поэтому тоже верно (место конца для него сдвинуто на символ).
        self.assertTrue(8 <= found["gap"]["known"]["after"] < 23, found["gap"])
        self.assertEqual((found["gap"]["next"][2], found["gap"]["back"][2]), (truth, back))
        # Незнакомое начало и знакомый конец: отвечает узнанный конец; начало незнакомо — слева память молчит.
        self.assertTrue(10 <= found["tail"]["known"]["after"] <= 18, found["tail"])
        self.assertEqual(found["tail"]["next"][2], truth)
        self.assertEqual(found["tail"]["back"], [None, None, None, None])
        # Бессмыслица: ни один уровень не узнал четырёх символов подряд — продолжений нет.
        self.assertLess(found["noise"]["known"]["after"], 4)
        self.assertEqual((found["noise"]["next"], found["noise"]["back"]), ([None] * 4, [None] * 4))

    @unittest.skipUnless(shutil.which("node"), "нет node: движок браузера сверить нечем")
    def test_engine_equals_python_with_windows_on_the_whole_text(self) -> None:
        """Окна на весь текст: набранное кодируется целиком и сверяется с книгой всеми позициями — движок браузера и
        Python дают те же сходство, число мест и продолжения; близость двух текстов — тоже."""
        answer = self._compare({}, windows="text")
        self.assertEqual(answer["failures"], [])
        # Малый запас пар «позиция × место»: сверяются только ближние к курсору позиции — правило то же в обеих версиях.
        answer = self._compare({"TEXT_FIT_BUDGET": 60}, windows="text")
        self.assertEqual(answer["failures"], [])

    @unittest.skipUnless(shutil.which("node"), "нет node: движок браузера сверить нечем")
    def test_engine_equals_python_with_centred_windows(self) -> None:
        """Окна по центру позиции (TEXT_WINDOWS = "centre"; режим страницы в браузере по умолчанию): коды позиций книги
        совпадают бит в бит, отклики на набранное (сходство, число мест, продолжения) и близость двух текстов — тоже;
        и с правилом «непечатаемые символы без бит», и при малом запасе пар «позиция × место»."""
        answer = self._compare({}, windows="centre")
        self.assertEqual(answer["failures"], [])
        self.assertEqual(answer["checked"]["codes"], 9 * len(WIDTHS))
        answer = self._compare({"TEXT_BLANK_SYMBOL_BITS": False, "TEXT_FIT_BUDGET": 60}, windows="centre")
        self.assertEqual(answer["failures"], [])
        # Без правила «узнанный отрезок» и без молчания — тоже одинаково.
        answer = self._compare({"TEXT_STRETCH": False, "TEXT_GATE": 0}, windows="centre")
        self.assertEqual(answer["failures"], [])

    @unittest.skipUnless(shutil.which("node"), "нет node: движок браузера сверить нечем")
    def test_engine_equals_python_with_recognised_stretch(self) -> None:
        """Правило ответа «узнанный отрезок» и правило молчания (этап вывода): Python и движок страницы узнают одинаковый
        отрезок, находят те же места и молчат на тех же запросах — при разных порогах молчания и узнавания."""
        for rules in ({"TEXT_GATE": 5}, {"TEXT_GATE": 3, "TEXT_KNOWN": 0.7}, {"TEXT_GATE": 6, "TEXT_FIT_BUDGET": 60}):
            for windows in ("centre", "text"):
                answer = self._compare(rules, windows=windows)
                self.assertEqual(answer["failures"], [], (rules, windows))

    @unittest.skipUnless(shutil.which("node"), "нет node: движок браузера сверить нечем")
    def test_engine_equals_python_with_switched_off_rules_on(self) -> None:
        """Правила, выключенные настройками (непечатаемые символы без бит символа; точное сравнение набранной части
        незаполненного окна), в движке браузера и в Python считают одинаково и включёнными."""
        answer = self._compare({"TEXT_BLANK_SYMBOL_BITS": False, "TEXT_UNFILLED_EXACT": True})
        self.assertEqual(answer["failures"], [])


if __name__ == "__main__":
    unittest.main()
