"""Страница кодирования текста детекторами версии 26 (text_detectors/reference/detectors-encoding-26.html; устройство —
text_detectors/docs/DETECTORS_ENCODING.md): куски текста с объединением похожих (как версия 25) и наборы букв широких окон
(как версия 20) в одном фоновом потоке. Это прежняя база и эталон: версия 27 (база) считает всё на сервере на Kotlin
(text_detectors/kotlin), а Kotlin без ссылок на близкие (--merge 0) сверяется с этой страницей побитно
(tests/test_kotlin_port.py).

Быстрые пути фонового потока страницы сверяются с прямым расчётом (правило проекта: на каждый быстрый путь — тест,
который сравнивает его с прямым):

- узел — кусок текста: без объединения — те же куски, что подсчёт «в лоб» (куски длины окон, встреченные не реже k раз, и
  их частоты; части сходятся с куском); поиск находит точно каждое окно, чей кусок в памяти;
- объединение похожих: поиск повторяет обучение (класс каждого окна тот же);
- память наборов широких окон и её ответы — те же, что у версии 20 на тех же слоях (reference/detectors-encoding-20.html);
- быстрая и компактная память кусков — побитно та же, что прямой код версии 25 (reference/chunks-direct.js) при тех же
  порогах: память, числа по слоям, классы окон обучения, ответы; «Авто» и ручные ширины;
- функции главного потока страницы — с перебором.

Сверку ведёт node (text_detectors/tools/detectors_encoding_check.js; она узнаёт правила страницы по её коду и годится и
для прежних страниц 20–25 в корне проекта); без node или без страницы тест пропускается. Кусков книги нет, если нет
книги: data/text/browser/warandpeace.txt проекта или путь в DAMP_DETECTORS_BOOK. Вся книга — DAMP_DETECTORS_FULL=1.

    python -m unittest discover -s text_detectors/tests      # из корня проекта, около минуты
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # папка text_detectors
PAGES = [ROOT / "reference" / "detectors-encoding-26.html"]
CHECK = ROOT / "tools" / "detectors_encoding_check.js"
BOOK = Path(os.environ.get("DAMP_DETECTORS_BOOK") or ROOT.parent / "data" / "text" / "browser" / "warandpeace.txt")


class DetectorsEncodingTest(unittest.TestCase):
    def test_fast_paths_match_direct_computation(self) -> None:
        """Каждая проверка сверки каждой страницы — верна; при ошибке в сообщении — что именно разошлось."""
        node = shutil.which("node")
        if node is None:
            self.skipTest("нет node")
        pages = [page for page in PAGES if page.exists()]
        if not pages:
            self.skipTest("нет страниц " + ", ".join(page.name for page in PAGES))
        for page in pages:
            command = [node, "--max-old-space-size=8000", str(CHECK), str(page)]
            if BOOK.exists():
                command.append(str(BOOK))
            if os.environ.get("DAMP_DETECTORS_FULL") == "1":
                command.append("--full")
            done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", timeout=1800, check=False)
            self.assertTrue(done.stdout.strip(), done.stderr)
            report = json.loads(done.stdout)
            self.assertGreaterEqual(len(report["checks"]), 20, f"{page.name}: сверка прошла не все разделы")
            for item in report["checks"]:
                with self.subTest(page=page.name, check=item["name"]):
                    self.assertTrue(item["ok"], json.dumps(item, ensure_ascii=False))


if __name__ == "__main__":
    unittest.main()
