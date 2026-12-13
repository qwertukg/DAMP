"""Страница 27: разметка и стили — от страницы 26 (reference/detectors-encoding-26.html), скрипт — tools/page27/script.js
(только рисунок и поле ввода; расчёты — сервер на Kotlin). python make27.py <выход.html>"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
src = (ROOT / "reference" / "detectors-encoding-26.html").read_text(encoding="utf-8")
head = src[: src.index("<script>")]
old = 'title="Чистка памяти: куски текста, встреченные реже k раз, забываются (k от 2: при k = 1 узлов — все разные куски текста)"'
assert head.count(old) == 1
head = head.replace(old, 'title="Чистка памяти: куски текста, встреченные реже k раз, забываются (k от 2). Память считает сервер."')
script = (HERE / "script.js").read_text(encoding="utf-8")
out = head + "<script>\n" + script + "</script>\n</html>\n"
Path(sys.argv[1]).write_text(out, encoding="utf-8", newline="\n")
print("ok", sys.argv[1], len(out))
