"""Постоянный проверочный набор графа откликов (автор 2026-12-06, «делай всё, что точно»: проверочные из отложенного
менялись вместе с последним датасетом, и график качества прыгал 57–65 % не из-за графа). По ~300 тыс. символов из
каждого датасета «Под завязку» — из начала ПОСЛЕДНЕЙ группы строк последнего файла раздела (граф читает датасеты с
начала, туда он не доходит; внутри группы строк hf_text читает с её начала, поэтому не самый конец), плюс середина
«Войны и мира» как чужая книга. Пишет data/text/graph/testset.json ({"about": …, "texts": {имя: текст}}); страница берёт
его у сервера (/api/testset), tools/text/graph_eval.js меряет на нём сохранённые графы.

    .venv/Scripts/python.exe -X utf8 tools/text/graph_testset.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hf_text  # noqa: E402

SETS = [  # как в PRESETS (mix) страницы
    ("cultura", "deepvk/cultura_ru_edu", None, None),
    ("Википедия", "wikimedia/wikipedia", "20231101.ru", None),
    ("Викитека", "wikimedia/wikisource", "20231201.ru", None),
    ("Тайга: проза", "cointegrated/taiga_stripped_proza", None, None),
    ("Тайга: журналы", "cointegrated/taiga_stripped_rest", None, "Magazines"),
    ("Газета.ру", "IlyaGusev/gazeta", None, None),
    ("Lenta.ru", "zloelias/lenta-ru", None, None),
    ("Тайга: Фонтанка", "cointegrated/taiga_stripped_rest", None, "Fontanka"),
    ("FineWeb-2", "HuggingFaceFW/fineweb-2", "rus_Cyrl", None),
    ("Тайга: субтитры", "cointegrated/taiga_stripped_rest", None, "Subtitles"),
    ("Тайга: соцсети", "cointegrated/taiga_stripped_rest", None, "social"),
]
WANT = 300_000


def tail(dataset: str, config: str | None, split: str | None) -> tuple[str, dict]:
    """~WANT символов с начала ПОСЛЕДНЕЙ группы строк последнего файла раздела. Внутри группы hf_text читает с её
    начала (у cultura группа — весь файл ~1.9 ГБ), поэтому не «самый конец», а начало последней группы: группы до неё
    пропускаются по сведениям, без скачивания. unseen — граф до неё не дочитывает (если файлов больше одного — точно;
    если один — сравнить first_row с «прочитано» графа)."""
    info = hf_text.describe(dataset, config, split, None)
    last = info["files"][-1]
    meta = pq.ParquetFile(hf_text.HttpRangeFile(last["url"]), buffer_size=4 << 20, pre_buffer=False).metadata
    first_row = sum(meta.row_group(k).num_rows for k in range(meta.num_row_groups - 1))
    out, size = [], 0
    for text, _ in hf_text.texts(dict(info, files=[last]), first_row):
        out.append(text)
        size += len(text) + 2
        if size >= WANT:
            break
    return "\n\n".join(out), {"config": info["config"], "split": info["split"], "files": len(info["files"]), "groups_in_last_file": meta.num_row_groups,
                              "first_row_in_last_file": first_row, "rows_in_last_file": meta.num_rows, "taken_rows": len(out)}


def kotlin() -> None:
    """Набор графа кода Kotlin (автор 2026-12-06: «пробуй теперь учить котлин»): последняя группа строк последнего файла
    JetBrains/KStack (200 файлов кода; обучение её не читает — hf_text --reserve-test) двумя половинами, плюс
    JetBrains/Kotlin_HumanEval как чужой код (условие, решение, проверка). Пишет data/text/graph/testset-kotlin.json."""
    import ast
    info = hf_text.describe("JetBrains/KStack")
    last = info["files"][-1]
    meta = pq.ParquetFile(hf_text.HttpRangeFile(last["url"]), buffer_size=4 << 20, pre_buffer=False).metadata
    first_row = sum(meta.row_group(k).num_rows for k in range(meta.num_row_groups - 1))
    files = [text for text, _ in hf_text.texts(dict(info, files=[last]), first_row)]
    half = len(files) // 2
    result = {"KStack: конец, 1-я половина": "\n\n".join(files[:half]), "KStack: конец, 2-я половина": "\n\n".join(files[half:])}
    about = {name: {"dataset": "JetBrains/KStack", "files": len(info["files"]), "first_row_in_last_file": first_row, "rows": n, "chars": len(result[name])}
             for name, n in zip(result, (half, len(files) - half))}
    table = pq.read_table(hf_text.HttpRangeFile(hf_text.describe("JetBrains/Kotlin_HumanEval")["files"][0]["url"]), columns=["prompt", "canonical_solution", "test"])
    tasks = []
    for row in table.to_pylist():
        solution = row["canonical_solution"]
        if isinstance(solution, str):
            try:
                solution = ast.literal_eval(solution)
            except (ValueError, SyntaxError):
                solution = [solution]
        prompt, solution = row["prompt"].rstrip(), list(solution or [])
        if solution and prompt.splitlines() and solution[0].strip() == prompt.splitlines()[-1].strip():
            solution = solution[1:]  # подпись функции — уже в условии
        tasks.append(f"{prompt}\n" + "\n".join(solution) + f"\n\n{(row['test'] or '').strip()}")  # решение — списком строк
    result["HumanEval (чужой)"] = "\n\n".join(tasks)
    about["HumanEval (чужой)"] = {"dataset": "JetBrains/Kotlin_HumanEval", "tasks": len(tasks), "chars": len(result["HumanEval (чужой)"])}
    for name in result:
        print(name, json.dumps(about[name], ensure_ascii=False), flush=True)
    out = ROOT / "data" / "text" / "graph" / "testset-kotlin.json"
    out.write_text(json.dumps({"about": about, "texts": result}, ensure_ascii=False), encoding="utf-8")
    print("→", out, flush=True)


def twoch() -> None:
    """Набор графа на корпусе 2ch (vladlinv/2ch, автор 2026-12-06: «давай теперь попробуем обучаться на копусе 2ch»): по
    ~WANT символов из начала последней группы строк последнего файла самых больших досок (тексты постов треда построчно,
    без ссылок-ответов «>>число»; обучение туда не доходит — hf_text --reserve-test) и «Война и мир» как чужой текст.
    Пишет data/text/graph/testset-2ch.json."""
    column = "posts.list.element.comment.text"
    result, about = {}, {}
    for board in ("b", "po", "fag", "news", "dev"):
        info = dict(hf_text.describe("vladlinv/2ch", board, "train", column), drop_replies=True)
        last = info["files"][-1]
        meta = pq.ParquetFile(hf_text.HttpRangeFile(last["url"]), buffer_size=4 << 20, pre_buffer=False).metadata
        first_row = sum(meta.row_group(k).num_rows for k in range(meta.num_row_groups - 1))
        out, size = [], 0
        for text, _ in hf_text.texts(dict(info, files=[last]), first_row):
            out.append(text)
            size += len(text) + 2
            if size >= WANT:
                break
        name = f"2ch /{board}/"
        result[name] = "\n\n".join(out)
        about[name] = {"dataset": "vladlinv/2ch", "config": board, "files": len(info["files"]), "first_row_in_last_file": first_row, "threads": len(out), "chars": len(result[name])}
        print(name, json.dumps(about[name], ensure_ascii=False), flush=True)
    book = (ROOT / "data" / "text" / "browser" / "warandpeace.txt").read_text(encoding="utf-8")
    middle = len(book) // 2
    result["«Война и мир» (чужая)"] = book[middle:middle + WANT]
    about["«Война и мир» (чужая)"] = {"chars": WANT, "from": middle}
    out = ROOT / "data" / "text" / "graph" / "testset-2ch.json"
    out.write_text(json.dumps({"about": about, "texts": result}, ensure_ascii=False), encoding="utf-8")
    print("→", out, flush=True)


def main() -> None:
    if "--kotlin" in sys.argv:
        kotlin()
        return
    if "--2ch" in sys.argv:
        twoch()
        return
    result, about = {}, {}
    for name, dataset, config, split in SETS:
        text, meta = tail(dataset, config, split)
        result[name] = text
        about[name] = {"dataset": dataset, **meta, "chars": len(text)}
        print(name, json.dumps(about[name], ensure_ascii=False), flush=True)
    book = (ROOT / "data" / "text" / "browser" / "warandpeace.txt").read_text(encoding="utf-8")
    middle = len(book) // 2
    result["«Война и мир» (чужая)"] = book[middle:middle + WANT]
    about["«Война и мир» (чужая)"] = {"chars": WANT, "from": middle}
    out = ROOT / "data" / "text" / "graph" / "testset.json"
    out.write_text(json.dumps({"about": about, "texts": result}, ensure_ascii=False), encoding="utf-8")
    print("→", out, flush=True)


if __name__ == "__main__":
    main()
