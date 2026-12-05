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

from damp_api import Damp  # noqa: E402

from damp import settings  # noqa: E402
from damp.cycle.text_levels import BookMemory  # noqa: E402
from damp.logging import LOGGER  # noqa: E402
from damp.stimuli.text import TextSymbols  # noqa: E402

from tests.test_text_levels import BOOK  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
WIDTHS = (1, 2, 3, 4, 8, 9, 16, 27)
# Вёрстка, которую убирает нормализация: перенос слова, перевод строки посреди предложения, номер страницы перед разрывом,
# пробелы Юникода и табуляция, невидимые знаки, виды кавычек и тире, знак над буквой, буква формулы, заглавные.
MESSY = [
    "Огра-\nниченный  набор\tслов\r\nи  строк.\n\n\n12\n\n\fНовая страница — «ёлочки», “лапки” и ‘одиночные’.",
    "длина  кода\nне зависит от числа\nДетекторов – и это​ удобно; x̄ и ỹ — знаки над буквой, \U0001d465 — буква формулы\n\U0001d465 дальше",
    "строка без конца ",
    "Σ и ς; İstanbul; ǅ; 3-\nй день и 2²\nстепень",
    "",
]
QUERIES = ["Широкие детекторы видят даль", "ко", "к", "окно вним", "ОКНО ВНИМ", "плоскости.\n", "漢字漢字 漢字", "", "абырвалг", "  ",
           "раскладка сводит", "код", "детектор ", "узкие детекторы различают ближний порядок", "x̄"]
PAIRS = [("проверка", "прверка"), ("раскладка", "раскладки"), ("проверка", "детектор"), ("Проверка", "проверка"), ("", "код"), ("проверка", "шум")]


class BrowserEngineTest(unittest.TestCase):
    def test_book_text_is_the_file_as_it_is(self) -> None:
        """Сырой текст книги для страницы в браузере — файл как есть, без нормализации."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "book.txt"
            path.write_text(MESSY[0], encoding="utf-8", newline="")
            self.assertEqual(Damp(log_file=False).cycle.book_text(path), MESSY[0])

    @unittest.skipUnless(shutil.which("node"), "нет node: движок браузера сверить нечем")
    def test_engine_equals_python(self) -> None:
        """Движок браузера и Python дают одно и то же на книге теста: символы, алфавит, число разных кодов на окнах со
        слоями вдвое и втрое, отклики (сходство, число мест, продолжения и их сила) и близость пар текстов."""
        raw = MESSY[0] + "\n" + BOOK
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "book.txt"
            path.write_text(raw, encoding="utf-8", newline="")
            with settings.overridden({"TEXT_DETECTORS": False}), LOGGER.quiet():
                memory = BookMemory.build(path, widths=WIDTHS, map_points=300)
            try:
                reference = {
                    "raw": raw,
                    "options": {
                        "widths": list(WIDTHS), "codeLength": int(settings.TEXT_KEYHOLE_CODE_LENGTH), "lambda": float(settings.TEXT_ACTIVATION_LAMBDA),
                        "band": float(settings.TEXT_VOTE_BAND), "branches": int(settings.TEXT_COMPLETE_BRANCHES),
                        "reach": float(settings.TEXT_COMPLETE_REACH), "floor": float(settings.TEXT_COMPLETE_FLOOR),
                        "lowercase": bool(settings.TEXT_LOWERCASE),
                    },
                    "normalise": [{"raw": sample, "symbols": TextSymbols.split(TextSymbols.clean(sample))} for sample in MESSY],
                    "symbols": memory.line.symbols(),
                    "alphabet": list(memory.line.alphabet),
                    "distinct": {str(level.width): int(level.distinct) for level in memory.levels},
                    "see": [
                        {"text": query, "levels": [
                            {"width": level.width, "best": level.best, "full": level.full, "voters": level.voters,
                             "continuations": [{"symbols": list(branch.symbols), "strength": list(branch.strength)} for branch in level.branches]}
                            for level in memory.see(query).levels]}
                        for query in QUERIES
                    ],
                    "pairs": [
                        {"first": first, "second": second, "levels": [
                            {"width": level.width, "first": level.first_ones, "second": level.second_ones, "shared": level.shared,
                             "similarity": level.similarity} for level in memory.closeness(first, second)]}
                        for first, second in PAIRS
                    ],
                }
            finally:
                memory.release()
            target = Path(folder) / "reference.json"
            target.write_text(json.dumps(reference, ensure_ascii=False), encoding="utf-8")
            done = subprocess.run(["node", str(ROOT / "tools" / "text" / "browser_check.js"), str(target)], capture_output=True, check=False)
        self.assertEqual(done.returncode, 0, done.stderr.decode("utf-8", "replace")[-2000:])
        answer = json.loads(done.stdout.decode("utf-8"))
        self.assertEqual(answer["failures"], [])
        self.assertEqual(answer["checked"], {"see": len(QUERIES), "pairs": len(PAIRS), "normalise": len(MESSY), "levels": len(WIDTHS)})
        # Настройки движка по умолчанию — значения client/config.toml: страница в браузере конфиг не читает.
        defaults = answer["defaults"]
        self.assertEqual(defaults["widths"], sorted(int(width) for width in settings.TEXT_KEYHOLE_WIDTHS))
        self.assertEqual(
            (defaults["codeLength"], defaults["lambda"], defaults["band"], defaults["branches"], defaults["reach"], defaults["floor"], defaults["lowercase"]),
            (int(settings.TEXT_KEYHOLE_CODE_LENGTH), float(settings.TEXT_ACTIVATION_LAMBDA), float(settings.TEXT_VOTE_BAND),
             int(settings.TEXT_COMPLETE_BRANCHES), float(settings.TEXT_COMPLETE_REACH), float(settings.TEXT_COMPLETE_FLOOR), bool(settings.TEXT_LOWERCASE)),
        )


if __name__ == "__main__":
    unittest.main()
