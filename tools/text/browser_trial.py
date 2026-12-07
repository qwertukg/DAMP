"""Пробная страница «нечёткий поиск в браузере» (автор проекта 2026-12-05: «сделай пробный вариант в браузере»).

    python tools/text/browser_trial.py                    # http://127.0.0.1:8767/
    python tools/text/browser_trial.py --book книга.pdf   # положить ещё один текст рядом со страницей

Счёта здесь нет: программа только отдаёт файлы — страницу (client/browser/: index.html, page.js, engine.js) и тексты по
ссылке book/<имя>.txt из папки data/text/browser/; страница открывается со своей копией книги (?book=). Без программы
страница тоже работает: двойной щелчок по client/browser/index.html — книга грузится по ссылке из интернета (gist), а
если не загрузилась — кнопкой «файл с диска» или перетаскиванием в окно. Нормализацию, коды, индекс, достраивание и сравнение
двух текстов считает сам браузер (engine.js — перенос system/damp/stimuli/text.py, encoding/text_code.py,
cycle/text_levels.py и decode/text_votes.py). Раскладки и детекторов на этой странице нет.

Текст книги кладётся в папку как есть, до нормализации (PDF — через pdftotext): TEXT_BOOK_PATH — при первом запуске,
другой файл — ключом --book. Страницу можно выложить на любой раздатчик файлов; текст по чужой ссылке откроется, если
его сервер разрешает чтение со страницы (CORS). Сервер слушает только 127.0.0.1.
"""
from __future__ import annotations

import argparse
import sys
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "client"))

from damp_api import Damp  # noqa: E402

PAGE = ROOT / "client" / "browser"
BOOKS = ROOT / "data" / "text" / "browser"


class Files(SimpleHTTPRequestHandler):
    """Файлы страницы и тексты книг; вид файла задан здесь, а не реестром Windows (поток счёта требует text/javascript)."""

    extensions_map = {
        ".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".txt": "text/plain; charset=utf-8",
        "": "application/octet-stream",
    }

    def translate_path(self, path: str) -> str:
        """Ссылка book/<имя> — файл папки текстов (только её собственные файлы); остальное — файлы страницы."""
        name = path.split("?", 1)[0].split("#", 1)[0]
        if name.startswith("/book/"):
            return str(BOOKS / Path(name[len("/book/"):]).name)
        return super().translate_path(path)

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, *args) -> None:  # noqa: ANN002
        """Запросы файлов в консоль не пишутся."""


def put(damp: Damp, book: str | None) -> Path:
    """Текст книги как есть — в папку текстов (если его там ещё нет). book — файл; None — TEXT_BOOK_PATH."""
    source = Path(str(damp.settings["TEXT_BOOK_PATH"]) if book is None else book)
    target = BOOKS / f"{source.stem}.txt"
    if book is not None or not target.exists():
        BOOKS.mkdir(parents=True, exist_ok=True)
        target.write_bytes(damp.cycle.book_text(source).encode("utf-8"))
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="пробная страница: нечёткий поиск по тексту целиком в браузере")
    parser.add_argument("--book", default=None, help="файл книги (текст UTF-8 или PDF): положить его текст рядом со страницей")
    parser.add_argument("--port", type=int, default=8767, help="порт страницы (по умолчанию 8767)")
    parser.add_argument("--no-browser", action="store_true", help="не открывать страницу в браузере")
    args = parser.parse_args()
    target = put(Damp(), args.book)
    address = f"http://127.0.0.1:{args.port}/?book=book/{target.name}"
    server = ThreadingHTTPServer(("127.0.0.1", args.port), partial(Files, directory=str(PAGE)))
    server.daemon_threads = True
    print(f"страница: {address}\nтекст: {target} ({target.stat().st_size:,} байт)".replace(",", " "), flush=True)
    if not args.no_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
