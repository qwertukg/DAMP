"""Страница 27: разметка и стили — от страницы 26 (reference/detectors-encoding-26.html), скрипт — tools/page27/script.js
(только рисунок и поле ввода; расчёты — сервер на Kotlin); текст по умолчанию — рассказ texts/rasskaz.txt, приведённый,
как текст из файла (строчные буквы, пробельные знаки подряд — один пробел). python make27.py <выход.html>"""
import html
import sys
from pathlib import Path

# Пробельные знаки — как \s в JavaScript (isJsSpace в Text.kt).
JS_SPACE = set("\t\n\x0b\x0c\r \xa0\u1680\u2028\u2029\u202f\u205f\u3000\ufeff") | {chr(c) for c in range(0x2000, 0x200B)}


def normalise(raw: str) -> str:
    """Как normalise() на сервере: буквы строчные, пробельные знаки подряд — один пробел."""
    out, space = [], False
    for ch in raw.lower():
        if ch in JS_SPACE:
            if not space:
                out.append(" ")
            space = True
        else:
            out.append(ch)
            space = False
    return "".join(out)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
src = (ROOT / "reference" / "detectors-encoding-26.html").read_text(encoding="utf-8")
head = src[: src.index("<script>")]
old = 'title="Чистка памяти: куски текста, встреченные реже k раз, забываются (k от 2: при k = 1 узлов — все разные куски текста)"'
assert head.count(old) == 1
head = head.replace(old, 'title="Чистка памяти: куски текста, встреченные реже k раз, забываются (k от 2). Память считает сервер."')
# Граф обновляется на месте; пока ответа на новую позицию нет — прежний граф бледнее (класс stale).
head = head.replace("</style>", "#graph{transition:opacity .12s}\n#graph.stale{opacity:.55}\n</style>", 1)
# Текст по умолчанию — рассказ (вместо панграмм страницы 26).
story = normalise((ROOT / "texts" / "rasskaz.txt").read_text(encoding="utf-8").strip())
start = head.index('aria-label="Текст">') + len('aria-label="Текст">')
end = head.index("</textarea>", start)
head = head[:start] + html.escape(story, quote=False) + head[end:]
script = (HERE / "script.js").read_text(encoding="utf-8")
out = head + "<script>\n" + script + "</script>\n</html>\n"
Path(sys.argv[1]).write_text(out, encoding="utf-8", newline="\n")
print("ok", sys.argv[1], len(out))
