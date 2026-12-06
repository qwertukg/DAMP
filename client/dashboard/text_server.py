"""Сервер дашборда текста: скармливаем книгу — набираем текст — видим достраивание и зажжённые точки карт уровней
(только через damp_api; опыт текстовой модальности, замысел автора проекта 2026-12-05).

    python client/run.py book                      # память книги TEXT_BOOK_PATH (карты — из кеша), http://127.0.0.1:8766/

Запросы страницы:

| Запрос | Что отдаёт |
|---|---|
| `GET /` | страница `static/text.html` |
| `GET /static/<файл>` | её код (только файлы папки `static/`) |
| `GET /api/model` | один раз: книга и карты уровней — ячейки точек, кусок текста каждой точки, цвет уровня, детекторы над картой (центры, радиусы, слои) |
| `POST /api/see` | набранный текст → по уровням: зажжённые точки карты с активацией (§6.1), сработавшие детекторы с уровнями (§6.5), сила совпадения и продолжения с силой каждого символа (§2.2.5, §8.2) |
| `POST /api/compare` | два текста → по уровням: число единиц в кодах, общие единицы и косинусное сходство (§2.2.4) |

Отклик на нажатие считается в этом же процессе (десятки миллисекунд). Массивы идут строкой base64 своих байтов
(little-endian); тип каждого поля задан здесь и на странице одинаково. Сервер слушает только 127.0.0.1.
"""
from __future__ import annotations

import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, urlparse

import numpy as np

from damp_api import Damp, TextLevelMap, TextSight, TrainedBook

STATIC = Path(__file__).resolve().parent / "static"
KINDS = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8"}
BODY_LIMIT = 65536
TAIL = 256  # символов набранного текста перед курсором, которые идут в память: шире самого широкого окна


def packed(values, dtype: str) -> str:  # noqa: ANN001
    """Массив строкой base64 его байтов в типе dtype."""
    return base64.b64encode(np.ascontiguousarray(np.asarray(values), dtype=dtype).tobytes()).decode("ascii")


class BookData:
    """Память книги и её отклики — в JSON для страницы."""

    @staticmethod
    def level_name(keyhole: int) -> str:
        """Название уровня по ширине окна — как их назвал автор: буквы, слоги, слова."""
        return "буквы" if keyhole <= 2 else "слоги" if keyhole <= 4 else "слова"

    @classmethod
    def model(cls, book: TrainedBook, maps: tuple[TextLevelMap, ...], settings) -> dict:  # noqa: ANN001
        return {
            "ok": True,
            "book": book.book,
            "symbols": book.symbols,
            "alphabet": len(book.alphabet),
            "lambda": float(settings["TEXT_ACTIVATION_LAMBDA"]),
            # С какого сходства точка карты зажжена (TextLevel.lit_floor): при своём пороге у слоя детекторов — самый
            # низкий порог слоёв, иначе λ_a. От него страница считает яркость зажжённой точки.
            "lit_floor": float(min(settings["TEXT_DETECTOR_THRESHOLDS"])) if settings["TEXT_LAYER_ACTIVATION"]
            and settings["TEXT_DETECTOR_THRESHOLDS"] else float(settings["TEXT_ACTIVATION_LAMBDA"]),
            "detector_threshold": float(settings["ACTIVATION_DETECTOR_THRESHOLD"]),
            "reach": float(settings["TEXT_COMPLETE_REACH"]),
            "floor": float(settings["TEXT_COMPLETE_FLOOR"]),
            "levels": [
                {
                    "keyhole": level.keyhole,
                    "name": cls.level_name(level.keyhole),
                    "colour": list(level.colour),
                    "rows": level.rows,
                    "columns": level.columns,
                    "points": level.points,
                    "distinct": level.distinct,
                    "covered": level.covered,
                    "same_symbol": level.same_symbol,
                    "y": packed(level.y, "<i2"),
                    "x": packed(level.x, "<i2"),
                    "labels": packed(level.labels, "<i2"),
                    "places": packed(level.places, "<i4"),
                    "tails": list(level.tails),
                    "detectors": level.detectors,
                    "detector_y": packed(level.detector_y if level.detectors else [], "<f4"),
                    "detector_x": packed(level.detector_x if level.detectors else [], "<f4"),
                    "detector_radius": packed(level.detector_radius if level.detectors else [], "<f4"),
                    "detector_layer": packed(level.detector_layer if level.detectors else [], "<i2"),
                    "detector_thresholds": list(level.detector_thresholds),
                }
                for level in maps
            ],
        }

    @staticmethod
    def sight(sight: TextSight) -> dict:
        return {
            "ok": True,
            "ms": 1000.0 * sight.seconds,
            "symbols": len(sight.symbols),
            # Правило «узнанный отрезок»: сколько символов узнано у курсора, сколько сверялось, молчит ли память.
            "known": {"after": sight.known, "typed": sight.compared, "silent": sight.silent} if sight.compared else None,
            "levels": [
                {
                    "keyhole": level.keyhole,
                    "best": level.best,
                    "activation": level.activation,
                    "full": level.full,
                    "voters": level.voters,
                    "lit": packed(level.lit_point, "<i4"),
                    "values": packed(level.lit_value, "<f4"),
                    "fired": packed(level.fired_detector, "<i4"),
                    "fired_levels": packed(level.fired_level, "<f4"),
                    "span": level.known,
                    "lit_back": level.lit_back,
                    "continuations": [{"symbols": list(branch.symbols), "strength": [round(value, 4) for value in branch.strength]}
                                      for branch in level.continuations],
                }
                for level in sight.levels
            ],
        }


def encoded(payload: dict) -> bytes:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


class BookServer:
    """Память книги и сервер страницы на этом компьютере (адрес 127.0.0.1: снаружи недоступен)."""

    def __init__(self, damp: Damp, *, book: str | None = None, widths: tuple[int, ...] | None = None,
                 map_points: int | None = None, port: int | None = None, windows: str | None = None) -> None:
        self._damp = damp
        self._path = book
        self._widths = widths
        self._map_points = map_points
        self._windows = windows
        self._host = str(damp.settings["DASHBOARD_HOST"])
        self._port = int(damp.settings["TEXT_DASHBOARD_PORT"] if port is None else port)
        self._book: TrainedBook | None = None
        self._model: bytes = b""
        self._lock = threading.Lock()

    @property
    def address(self) -> str:
        return f"http://{self._host}:{self._port}/"

    def prepare(self) -> TrainedBook:
        """Построить память книги (карты — из кеша шагов, если такая книга уже раскладывалась) и собрать карты для страницы."""
        self._book = self._damp.cycle.book(self._path, widths=self._widths, map_points=self._map_points, windows=self._windows)
        self._model = encoded(BookData.model(self._book, self._book.maps(), self._damp.settings))
        return self._book

    def see(self, body: dict) -> bytes:
        """Отклик памяти на набранный текст (последние TAIL символов перед курсором); final — записать итог в журнал."""
        text = str(body.get("text", ""))[-TAIL:]
        with self._lock:
            sight = self._book.see(text, log=bool(body.get("final", False)))
        return encoded(BookData.sight(sight))

    def compare(self, body: dict) -> bytes:
        """Близость двух текстов по уровням (у каждого идут в счёт последние TAIL символов)."""
        first, second = str(body.get("first", ""))[-TAIL:], str(body.get("second", ""))[-TAIL:]
        with self._lock:
            found = self._book.compare(first, second)
        return encoded({
            "ok": True,
            "levels": [{"keyhole": level.keyhole, "first": level.first_ones, "second": level.second_ones,
                        "shared": level.shared, "similarity": round(level.similarity, 6)} for level in found],
        })

    def serve(self) -> None:
        """Обслуживать страницу, пока процесс не остановят (Ctrl+C)."""
        http = self._http()
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            http.server_close()

    def snapshot(self, path: str, *, text: str | None = None, width: int = 1920, height: int = 1080) -> str:
        """Снимок страницы с набранным текстом text (None — TEXT_DASHBOARD_EXAMPLE). Сервер поднимается на время снимка;
        браузер — Chrome через playwright (без окна; необязательная зависимость)."""
        import importlib

        sync_playwright = importlib.import_module("playwright.sync_api").sync_playwright
        typed = str(self._damp.settings["TEXT_DASHBOARD_EXAMPLE"]) if text is None else str(text)
        http = self._http()
        worker = threading.Thread(target=http.serve_forever, daemon=True)
        worker.start()
        try:
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(channel="chrome", headless=True)
                page = browser.new_page(viewport={"width": int(width), "height": int(height)})
                page.goto(f"{self.address}?text={quote(typed)}")
                page.wait_for_function("document.body.dataset.ready === '1'", timeout=60000)
                page.wait_for_timeout(600)
                Path(path).parent.mkdir(parents=True, exist_ok=True)
                page.screenshot(path=str(path))
                browser.close()
        finally:
            http.shutdown()
            http.server_close()
        return str(path)

    def _http(self) -> ThreadingHTTPServer:
        """HTTP-сервер страницы на адресе DASHBOARD_HOST:порт."""
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:  # noqa: ANN002
                """Запрос идёт на каждое нажатие — в консоль они не пишутся."""

            def _send(self, status: int, body: bytes, kind: str) -> None:
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def _json(self, payload: dict, status: int = 200) -> None:
                self._send(status, encoded(payload), "application/json; charset=utf-8")

            def do_GET(self) -> None:  # noqa: N802
                path = urlparse(self.path).path
                if path == "/api/model":
                    self._send(200, server._model, "application/json; charset=utf-8")
                    return
                if path == "/favicon.ico":
                    self._send(204, b"", "image/x-icon")
                    return
                name = "text.html" if path == "/" else path[len("/static/"):] if path.startswith("/static/") else ""
                file = STATIC / Path(name).name if name else None
                kind = KINDS.get(file.suffix) if file is not None else None
                if kind is None or Path(name).name != name or not file.is_file():
                    self._send(404, "нет такой страницы".encode("utf-8"), "text/plain; charset=utf-8")
                    return
                self._send(200, file.read_bytes(), kind)

            def do_POST(self) -> None:  # noqa: N802
                answer = {"/api/see": server.see, "/api/compare": server.compare}.get(urlparse(self.path).path)
                if answer is None:
                    self._send(404, b"", "text/plain")
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    length = 0
                if length <= 0 or length > BODY_LIMIT:
                    self._json({"ok": False, "error": "пустой или слишком большой запрос"}, 400)
                    return
                try:
                    self._send(200, answer(json.loads(self.rfile.read(length).decode("utf-8"))), "application/json; charset=utf-8")
                except Exception as error:  # noqa: BLE001 — странице нужна причина, а не оборванное соединение
                    self._json({"ok": False, "error": f"{type(error).__name__}: {error}"}, 500)

        http = ThreadingHTTPServer((self._host, self._port), Handler)
        http.daemon_threads = True
        return http
