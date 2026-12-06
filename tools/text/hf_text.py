"""Текст датасета Hugging Face потоком — из его файлов Parquet, а не через сервис просмотра (тот без пауз отдаёт около
40 запросов подряд, ~25 млн символов, потом 1–3 минуты отказа). Файлы читаются по сети постранично (запросы Range):
в памяти — одна страница, по сети — только прочитанное (на cultura_ru_edu ~4 млн символов в секунду). Токен — HF_TOKEN
из .env, если есть (тогда читаются и закрытые датасеты, к которым у учётной записи есть доступ).

Используют: tools/text/graph_server.py (страница графа берёт текст датасетов через него) и tools/text/graph_build.js
(сборка графа вне браузера). Из командной строки:

    .venv/Scripts/python.exe tools/text/hf_text.py deepvk/cultura_ru_edu --limit 50 > cultura.txt
    .venv/Scripts/python.exe tools/text/hf_text.py wikimedia/wikipedia --config 20231101.ru --offset 1000 --limit 20

--limit — миллионы символов (0 — всё); документы — через пустую строку; сведения (конфигурация, раздел, столбец, сколько
строк прочитано) — в stderr строкой JSON.
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Iterator

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
API = "https://datasets-server.huggingface.co"
AGENT = "damp-text/1.0"


def token() -> str:
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.startswith("HF_TOKEN="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def headers(extra: dict | None = None) -> dict:
    result = {"User-Agent": AGENT}
    if token():
        result["Authorization"] = f"Bearer {token()}"
    result.update(extra or {})
    return result


def request(url: str, extra: dict | None = None, method: str = "GET") -> urllib.request.addinfourl:
    """Запрос с повтором: 429, 5xx и сбой сети — пауза 5 → 10 → 20 → 40 → 60 с и снова (до 12 раз)."""
    for attempt in range(12):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=headers(extra), method=method), timeout=120)
        except urllib.error.HTTPError as error:
            if error.code != 429 and error.code < 500:
                detail = ""
                try:
                    detail = json.load(error).get("error", "")
                except Exception:
                    pass
                raise RuntimeError(f"Hugging Face: ответ {error.code} {detail}".strip()) from None
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(min(60, 5 * 2 ** attempt))
    raise RuntimeError(f"Hugging Face не отвечает: {url}")


def get_json(path: str) -> dict:
    with request(API + path) as response:
        return json.load(response)


class HttpRangeFile(io.RawIOBase):
    """Файл по сети: seek/read — запросы Range; читается блоками по block байт."""

    def __init__(self, url: str, block: int = 8 << 20):
        with request(url, method="HEAD") as response:
            self.url = response.geturl()
            self.size = int(response.headers["Content-Length"])
        self.pos = 0
        self.block = block
        self.cache_start = -1
        self.cache = b""

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self.pos = offset if whence == io.SEEK_SET else self.pos + offset if whence == io.SEEK_CUR else self.size + offset
        return self.pos

    def _get(self, start: int, end: int) -> bytes:
        with request(self.url, {"Range": f"bytes={start}-{end - 1}"}) as response:
            return response.read()

    def readinto(self, buffer) -> int:
        want = min(len(buffer), self.size - self.pos)
        if want <= 0:
            return 0
        start, end = self.pos, self.pos + want
        if not (self.cache_start <= start and end <= self.cache_start + len(self.cache)):
            if want >= self.block:
                buffer[:want] = self._get(start, end)
                self.pos = end
                return want
            self.cache_start = start
            self.cache = self._get(start, min(self.size, start + self.block))
        offset = start - self.cache_start
        buffer[:want] = self.cache[offset:offset + want]
        self.pos = end
        return want


def describe(dataset: str, config: str | None = None, split: str | None = None, column: str | None = None) -> dict:
    """Конфигурация (default или первая), раздел (train или первый), текстовый столбец (text или самый длинный строковый)
    и файлы Parquet этого раздела."""
    base = "dataset=" + urllib.parse.quote(dataset, safe="")
    splits = get_json("/splits?" + base).get("splits") or []
    if not splits:
        raise RuntimeError("у датасета нет разделов для чтения")
    configs = [s["config"] for s in splits]
    config = config or ("default" if "default" in configs else configs[0])
    names = [s["split"] for s in splits if s["config"] == config]
    if not names:
        raise RuntimeError(f"у датасета нет конфигурации «{config}»")
    split = split or ("train" if "train" in names else names[0])
    where = f"{base}&config={urllib.parse.quote(config, safe='')}&split={urllib.parse.quote(split, safe='')}"
    if not column:
        first = get_json("/first-rows?" + where)
        strings = [f["name"] for f in first.get("features", []) if f.get("type", {}).get("dtype") == "string"]
        if not strings:
            raise RuntimeError("в датасете нет текстового столбца")
        column = "text" if "text" in strings else max(strings, key=lambda name: sum(len(str(r["row"].get(name) or "")) for r in first.get("rows", [])))
    listing = get_json("/parquet?" + where)
    files = [f for f in listing.get("parquet_files", []) if f.get("config") == config and f.get("split") == split]
    if not files:
        raise RuntimeError("у раздела нет файлов Parquet")
    return {"dataset": dataset, "config": config, "split": split, "column": column, "files": [{"url": f["url"], "size": f.get("size", 0)} for f in files],
            "partial": bool(listing.get("partial")), "bytes": sum(f.get("size", 0) for f in files)}


REPLY = re.compile(r">>\d+\s*")  # ссылка-ответ форума («>>128») — разметка, не текст


def pluck(value, parts: list[str]) -> list[str]:
    """Строки вложенного столбца по пути листа Parquet («posts.list.element.comment.text» → тексты всех постов строки)."""
    if not parts:
        return [value] if isinstance(value, str) else []
    head, rest = parts[0], parts[1:]
    if head == "list" and rest[:1] == ["element"]:
        return [s for item in (value or []) for s in pluck(item, rest[1:])]
    return pluck((value or {}).get(head) if isinstance(value, dict) else None, rest)


def texts(info: dict, offset: int = 0, reserve: bool = False) -> Iterator[tuple[str, int]]:
    """Тексты раздела по порядку строк, начиная со строки offset: (текст, номер строки). Целые файлы и группы строк до
    offset пропускаются по их сведениям, не скачиваясь. reserve — не отдавать последнюю группу строк последнего файла:
    оттуда постоянный проверочный набор (tools/text/graph_testset.py), обучение его видеть не должно (2026-12-06: сервер
    со сверхбольшими таблицами дочитал субтитры и Lenta.ru до конца и прочёл их проверочные строки)."""
    row = 0
    reserve_url = info.get("reserve_url") or info["files"][-1]["url"]  # последний файл всего раздела (--files берёт часть)
    for entry in info["files"]:
        shard = pq.ParquetFile(HttpRangeFile(entry["url"]), buffer_size=4 << 20, pre_buffer=False)
        meta = shard.metadata
        if row + meta.num_rows <= offset:
            row += meta.num_rows
            continue
        for group in range(meta.num_row_groups):
            if reserve and entry["url"] == reserve_url and group == meta.num_row_groups - 1:
                return  # проверочный хвост — не для обучения
            rows = meta.row_group(group).num_rows
            if row + rows <= offset:
                row += rows
                continue
            for batch in shard.iter_batches(row_groups=[group], columns=[info["column"]], batch_size=256, use_threads=False):
                nested = info["column"].split(".")[1:]  # вложенный столбец (2ch: посты треда) — строки склеиваются построчно
                for value in batch.column(0).to_pylist():
                    if nested:
                        parts = [t.strip() for t in pluck(value, nested) if isinstance(t, str)]
                        if info.get("drop_replies"):
                            parts = [REPLY.sub("", t).strip() for t in parts]
                        value = "\n".join(t for t in parts if t)
                    if row >= offset and isinstance(value, str) and value.strip():
                        yield value.strip(), row
                    row += 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Текст датасета Hugging Face потоком (из файлов Parquet).")
    parser.add_argument("dataset")
    parser.add_argument("--config")
    parser.add_argument("--split")
    parser.add_argument("--column")
    parser.add_argument("--offset", type=int, default=0, help="с какой строки")
    parser.add_argument("--limit", type=float, default=0, help="миллионов символов (0 — всё)")
    parser.add_argument("--out", help="файл (по умолчанию — stdout)")
    parser.add_argument("--marks", action="store_true", help="по ходу ленты — в stderr {mark: строка, chars} раз в ~1 млн символов")
    parser.add_argument("--reserve-test", action="store_true", help="не отдавать последнюю группу строк последнего файла (там постоянный проверочный набор)")
    parser.add_argument("--drop-replies", action="store_true", help="вырезать ссылки-ответы форума «>>число» (2ch)")
    parser.add_argument("--files", help="часть файлов раздела «начало:конец» (как срез Python): большой раздел — в несколько полос, строки считаются внутри части")
    args = parser.parse_args()
    info = describe(args.dataset, args.config, args.split, args.column)
    info["reserve_url"] = info["files"][-1]["url"]
    info["drop_replies"] = args.drop_replies
    if args.files:
        start, _, stop = args.files.partition(":")
        info["files"] = info["files"][int(start) if start else None:int(stop) if stop else None]
        if not info["files"]:
            raise SystemExit(f"в части {args.files} нет файлов")
    print(json.dumps({key: info[key] for key in ("dataset", "config", "split", "column", "partial", "bytes")} | {"files": len(info["files"])}, ensure_ascii=False), file=sys.stderr, flush=True)
    limit = int(args.limit * 1e6)
    out = open(args.out, "w", encoding="utf-8", newline="\n") if args.out else io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", newline="\n")
    chars, last, marked = 0, args.offset - 1, 0
    try:
        for text, row in texts(info, args.offset, reserve=args.reserve_test or args.marks):  # --marks — только у сервиса графа (обучение)
            out.write(text + "\n\n")
            chars += len(text) + 2
            last = row
            if args.marks and chars - marked >= 1 << 20:  # сервис графа помнит, до какой строки дочитано (при обрыве — с неё)
                out.flush()
                print(json.dumps({"mark": last + 1, "chars": chars}), file=sys.stderr, flush=True)
                marked = chars
            if limit and chars >= limit:
                break
        out.flush()
    except BrokenPipeError:
        pass
    print(json.dumps({"rows_done": last + 1, "chars": chars}), file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
