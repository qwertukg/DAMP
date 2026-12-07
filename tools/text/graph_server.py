"""Локальный сервер страницы графа (client/browser-graph): страница, текст датасетов Hugging Face из их файлов Parquet и
готовые графы. Слушает только этот компьютер (127.0.0.1).

    .venv/Scripts/python.exe tools/text/graph_server.py          → http://127.0.0.1:8770/browser-graph/

Страница, открытая через сервер, сама видит его и читает датасеты через /api/feed — файлами, без пауз сервиса
просмотра Hugging Face (тот без пауз отдаёт ~25 млн символов, потом 1–3 минуты отказа): упор только в скорость самого
графа (~40–45 млн символов в минуту в браузере).

    /api/ping                          → {"ok": true, "token": есть ли HF_TOKEN в .env}
    /api/describe?dataset=…[&config=…&split=…]
                                       → конфигурация, раздел, столбец, сколько файлов (точный ключ датасета для
                                         «прочитано до строки»)
    /api/feed?dataset=…[&config=…&split=…&column=…&offset=строка&limit=символов]
                                       → текст потоком (документы через пустую строку; файлы подкачиваются в запас);
                                         в заголовке X-Feed-Info — конфигурация, раздел, столбец; после каждого блока —
                                         «\\x01{"rows_done": N}\\x02», в конце — «\\0» и {"rows_done": …, "chars": …}
    /api/testset                       → постоянный проверочный набор data/text/graph/testset.json
                                         (tools/text/graph_testset.py)
    /api/graphs                        → графы (.dgraph) из data/text/graph — собранные tools/text/graph_build.js
    /graphs/<имя>.dgraph               → сам граф
    POST /api/log                      ← события страницы (массив JSON) → журнал
    остальное                          → файлы из client/ (страница, общий движок ../browser/engine.js)

Журнал наблюдения (автор 2026-12-06: «добавь в логи всё, что тебе нужно в реальном времени»): data/text/graph/log/
journal.jsonl — по строке JSON на событие: страницы (src «page»: действия, статусы, очередь, сводка графа с разбором
проверки) и сервера (src «server»: запуск, ленты — открыта, дочитана или оборвалась, сколько страница ждала сервер и
сервер страницу).
"""
from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
from datetime import datetime
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hf_text  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CLIENT = ROOT / "client"
GRAPHS = ROOT / "data" / "text" / "graph"
PREFETCH = 16  # блоков текста (~1 МБ каждый) впереди страницы
MARKS = {0: " ", 1: " ", 2: " "}  # служебные знаки ленты — в тексте их заменяет пробел
JOURNAL = GRAPHS / "log" / "journal.jsonl"
JOURNAL_LOCK = threading.Lock()


def journal(source: str, events: list[dict]) -> None:
    """Дописать события в журнал: к каждому — время сервера (t) и источник (src)."""
    stamp = datetime.now().isoformat(timespec="milliseconds")
    lines = "".join(json.dumps({"t": stamp, "src": source} | event, ensure_ascii=False) + "\n" for event in events)
    with JOURNAL_LOCK:
        JOURNAL.parent.mkdir(parents=True, exist_ok=True)
        with open(JOURNAL, "a", encoding="utf-8") as file:
            file.write(lines)


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(CLIENT), **kwargs)

    def log_message(self, format, *args):  # noqa: A002 — тише: только ленты и ошибки
        if "/api/feed" in self.path or (args and str(args[1])[:1] in "45"):
            sys.stderr.write("%s %s\n" % (self.log_date_time_string(), format % args))

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def send_json(self, value, status=200):
        body = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        url = urlparse(self.path)
        query = {key: values[0] for key, values in parse_qs(url.query).items()}
        if url.path in ("", "/"):
            self.send_response(302)
            self.send_header("Location", "/browser-graph/")
            self.end_headers()
        elif url.path == "/api/ping":
            self.send_json({"ok": True, "token": bool(hf_text.token())})
        elif url.path == "/api/graphs":
            files = sorted(GRAPHS.glob("*.dgraph"), key=lambda f: f.stat().st_mtime, reverse=True) if GRAPHS.exists() else []
            self.send_json([{"name": f.name, "bytes": f.stat().st_size} for f in files])
        elif url.path.startswith("/graphs/"):
            path = (GRAPHS / Path(url.path).name).resolve()
            if path.parent != GRAPHS.resolve() or not path.exists() or path.suffix != ".dgraph":
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(path.stat().st_size))
            self.end_headers()
            with open(path, "rb") as source:
                while block := source.read(8 << 20):
                    self.wfile.write(block)
        elif url.path == "/api/describe":  # конфигурация, раздел, столбец — чтобы страница знала точный ключ датасета
            try:
                info = hf_text.describe(query["dataset"], query.get("config") or None, query.get("split") or None, query.get("column") or None)
                self.send_json({key: info[key] for key in ("dataset", "config", "split", "column", "partial", "bytes")} | {"files": len(info["files"])})
            except Exception as error:
                self.send_json({"error": str(error)}, 502)
        elif url.path == "/api/feed":
            self.feed(query)
        elif url.path == "/api/testset":  # постоянный проверочный набор (tools/text/graph_testset.py)
            path = GRAPHS / "testset.json"
            if not path.exists():
                self.send_error(404)
                return
            body = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            super().do_GET()

    def do_POST(self):  # noqa: N802 — журнал страницы
        if urlparse(self.path).path != "/api/log":
            self.send_error(404)
            return
        try:
            events = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)).decode("utf-8"))
            journal("page", [event for event in (events if isinstance(events, list) else [events]) if isinstance(event, dict)])
            self.send_response(204)
            self.end_headers()
        except (ValueError, OSError) as error:
            self.send_json({"error": str(error)}, 400)

    def feed(self, query: dict):
        try:
            info = hf_text.describe(query["dataset"], query.get("config") or None, query.get("split") or None, query.get("column") or None)
        except Exception as error:  # нет датасета, закрыт, нет просмотра — текстом
            journal("server", [{"k": "feed_error", "dataset": query.get("dataset"), "error": str(error)[:500]}])
            body = str(error).encode("utf-8")
            self.send_response(502)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        offset, limit = int(query.get("offset") or 0), int(float(query.get("limit") or 0))
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("X-Feed-Info", json.dumps({key: info[key] for key in ("dataset", "config", "split", "column", "partial", "bytes")} | {"files": len(info["files"])}))
        self.end_headers()
        # Подкачка в запас: файлы читает и распаковывает отдельный поток, впереди — до PREFETCH блоков по ~1 МБ текста;
        # пока страница переваривает кусок, следующие уже скачиваются (раньше сервер и граф ждали друг друга). После
        # каждого блока — метка «\x01{"rows_done": N}\x02», в конце — «\0{"rows_done": N, "chars": …}».
        blocks: queue.Queue = queue.Queue(maxsize=PREFETCH)
        stop = threading.Event()
        # Для журнала: сколько текста, до какой строки, сколько сервер ждал места в очереди (страница не успевала — упор в
        # граф) и сколько страница ждала текст (очередь пуста — упор в сеть и распаковку).
        where = {"dataset": info["dataset"], "config": info["config"], "split": info["split"], "offset": offset, "limit": limit}
        tally = {"chars": 0, "rows_done": offset, "server_waited": 0.0, "page_waited": 0.0, "blocks": 0, "error": None, "finished": False}
        journal("server", [{"k": "feed_open", **where, "files": len(info["files"]), "bytes": info["bytes"], "partial": info["partial"]}])
        started = time.perf_counter()

        def put(block: str) -> None:
            moment = time.perf_counter()
            blocks.put(block)
            tally["server_waited"] += time.perf_counter() - moment

        def produce():
            chars, last, block, size = 0, offset - 1, [], 0
            try:
                for text, row in hf_text.texts(info, offset, reserve=True):  # проверочный хвост — не для обучения
                    if stop.is_set():
                        return
                    text = text.translate(MARKS)  # служебных знаков ленты в тексте быть не должно
                    block.append(text + "\n\n")
                    size += len(text) + 2
                    chars += len(text) + 2
                    last = row
                    tally["chars"], tally["rows_done"] = chars, last + 1
                    if size >= 1 << 20:
                        put("".join(block) + "\x01" + json.dumps({"rows_done": last + 1}) + "\x02")
                        block, size = [], 0
                    if limit and chars >= limit:
                        break
                put("".join(block) + "\0" + json.dumps({"rows_done": last + 1, "chars": chars}))
                tally["finished"] = True
            except Exception as error:  # сеть, Hugging Face — лента обрывается, страница продолжит с метки
                tally["error"] = str(error)[:500]
                sys.stderr.write(f"лента {info['dataset']}: {error}\n")
            finally:
                blocks.put(None)

        worker = threading.Thread(target=produce, daemon=True)
        worker.start()
        broken = False
        try:
            while True:
                moment = time.perf_counter()
                block = blocks.get()
                tally["page_waited"] += time.perf_counter() - moment
                if block is None:
                    break
                self.wfile.write(block.encode("utf-8"))
                tally["blocks"] += 1
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            broken = True  # страница перестала читать (закрыта, обновлена, сервер нужен другим)
        finally:
            stop.set()
            while worker.is_alive():  # освободить поток, если он ждёт места в очереди
                try:
                    blocks.get(timeout=0.1)
                except queue.Empty:
                    pass
            seconds = time.perf_counter() - started
            journal("server", [{"k": "feed_end", **where, "seconds": round(seconds, 1), "chars": tally["chars"], "rows_done": tally["rows_done"],
                                "rate_m_per_min": round(tally["chars"] / max(seconds, 1e-9) * 60 / 1e6, 1), "blocks": tally["blocks"],
                                "page_waited": round(tally["page_waited"], 1), "server_waited": round(tally["server_waited"], 1),
                                "finished": tally["finished"], "broken": broken, "error": tally["error"]}])


def main() -> None:
    parser = argparse.ArgumentParser(description="Локальный сервер страницы графа.")
    parser.add_argument("--port", type=int, default=8770)
    args = parser.parse_args()
    global JOURNAL  # noqa: PLW0603 — проверочный сервер на другом порту пишет свой журнал
    if args.port != 8770:
        JOURNAL = JOURNAL.with_name(f"journal-{args.port}.jsonl")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    journal("server", [{"k": "server_start", "port": args.port, "token": bool(hf_text.token())}])
    print(f"страница графа: http://127.0.0.1:{args.port}/browser-graph/  (вход Hugging Face: {'есть' if hf_text.token() else 'нет'})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
