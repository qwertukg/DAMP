"""Kotlin (text_detectors/kotlin) — база, версия 27: версия 26 + ссылки вместо близких узлов (порог 0.8); страница
text_detectors/detectors-encoding-27.html — только рисунок, всё считает сервер на Kotlin. Сверки:

- Kotlin без ссылок на близкие (--merge 0) = страница версии 26 (text_detectors/reference/detectors-encoding-26.html,
  JavaScript) — побитно (поля merge / merged у страницы 26 нет — не сверяются):

- отчёт «report»: символы и текст, ширины, числа обучения (куски по слоям и наборы), массивы обеих памятей (куски — длины,
  used, слои, части, классы окон обучения; наборы — маски, размеры, used, слои, стороны, переходы, нижний, входы), окна
  позиций с наборами букв и ответы на них (узлы, близость, число проверок, узлы для рисунка) — сверяется с тем же отчётом
  кода страницы (text_detectors/kotlin/compare/js_report.js); «Авто» и ручные ширины, k = 2 и 3, пороги 0.75/32 и 0.8/64;
- мера нечёткого поиска (команда eval) — с text_detectors/tools/search_eval.js: те же места, опечатки и числа до знака;
- потоковое обучение проходами (команда stream-check: текст → файл номеров → куски проходами по слоям блоками в несколько
  потоков, наборы — одним проходом; в том числе с классами окон слоёв в файлах между проходами, --store, и с ситом кусков,
  --sieve) — с обычным обучением: числа (с ситом — кроме числа разных кусков), массивы обеих памятей, ответы; блоки малые;
  файл номеров из исходного текста — с normalise() всего текста;
- сжатая без потерь память кусков (команда compact-check: узлы перенумерованы, части — номером внутри слоя ниже в нужное
  число бит, без индексов по первой части и точного, used отдельно) — с обычной: каждый узел (слой, C, части, used) и
  ответы (с прежними номерами); мера поиска по сжатой памяти — та же, что у страницы;
- сервер (merge=0) = страница 26: окна позиций, наборы букв с числом повторов, скрытые повторы, биты символов, сколько окон
  зажгли символ, ответ двух памятей в одном виде (kotlin/compare/server_check.js);
- версия 27 (порог 0.8): потоковое обучение = обычное, сжатая память = обычная, класс окна при поиске = класс при обучении
  (classes-check), сервер отвечает (текст → память → ответ на позицию);
- быстрое обучение (классы окон — в несколько потоков, близкие — пачками по таблице частей с упакованными буквами, наборы —
  одновременно с кусками) = прямое (один поток, близкие — по строковым ключам, наборы — после кусков): числа, массивы обеих
  памятей с классами окон обучения, ответы (speed-check); в том числе на тексте с длинными почти-повторами (long_repeats:
  ссылки на слоях, где кандидаты — уже и по совпавшей половине куска);
- поиск близких по устройству узлов (DETECTORS_TREE=1, без хранения букв) = поиск по буквам — побайтно;
- ленивые классы окон поиска (только нужные ответу; с готовыми классами окон обучения — так ищет мера поиска) = расчёт
  всех окон контекста (lazy-check);
- граф страницы 27 обновляется на месте, без мигания (tools/page27/graph_check.py в Chrome: узлы, оставшиеся в ответе, —
  те же элементы; при 30 сдвигах подряд граф не пустеет; узлов и связей — сколько в ответе; без Chrome и playwright —
  пропускается).

Нужны java, node и собранный jar (text_detectors/kotlin/build/libs/text-detectors.jar; нет — тест собирает его сам:
gradlew --offline jar). Без них тест пропускается. Кусков книги нет без data/text/browser/warandpeace.txt (или пути в
DAMP_DETECTORS_BOOK). Вся книга — DAMP_DETECTORS_FULL=1 (ещё около двух минут).

    python -m unittest discover -s text_detectors/tests -p "test_kotlin_port.py"
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # папка text_detectors
PAGE = ROOT / "reference" / "detectors-encoding-26.html"

KOTLIN = ROOT / "kotlin"
JAR = KOTLIN / "build" / "libs" / "text-detectors.jar"
JS_REPORT = KOTLIN / "compare" / "js_report.js"
SERVER_CHECK = KOTLIN / "compare" / "server_check.js"
SEARCH_EVAL = ROOT / "tools" / "search_eval.js"
BOOK = Path(os.environ.get("DAMP_DETECTORS_BOOK") or ROOT.parent / "data" / "text" / "browser" / "warandpeace.txt")
sys.path.insert(0, str(KOTLIN / "compare"))
from compare import differences  # noqa: E402


def stop(process: subprocess.Popen) -> None:
    """Остановить сервер вместе с дочерними процессами: в Windows `java` из javapath — оболочка, настоящая Java — её дочерний
    процесс, и kill() оболочки оставил бы сервер работать."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True, check=False)
    else:
        process.kill()
    process.wait()


def run(command: list[str], timeout: int = 1800, env: dict[str, str] | None = None) -> None:
    done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, check=False,
                          env={**os.environ, **env} if env else None)
    if done.returncode != 0:
        raise AssertionError(f"{' '.join(command[:3])} …: код {done.returncode}\n{done.stderr[-3000:]}")



def long_repeats(book: str) -> str:
    """Текст с длинными почти-повторами: кусок книги в 12 000 символов и его варианты с заменой каждой 20-й, 10-й и
    3-й буквы, каждый дважды. Так на слоях шире 65 (куски длиннее 66 букв) есть и ссылки на близкие, и узлы."""
    piece = book[400000:412000]

    def variant(rate: float, seed: int) -> str:
        out = list(piece)
        step = round(1 / rate)
        for i in range(seed % step, len(out), step):
            out[i] = piece[(i * 31 + seed) % len(piece)]
        return "".join(out)

    return "".join(v + v for v in [piece, variant(0.05, 1), variant(0.1, 2), variant(0.3, 3)])

class KotlinPortTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.java = shutil.which("java")
        cls.node = shutil.which("node")
        if cls.java is None or cls.node is None:
            raise unittest.SkipTest("нужны java и node")
        if not PAGE.exists():
            raise unittest.SkipTest("нет страницы " + PAGE.name)
        if not JAR.exists():
            wrapper = KOTLIN / ("gradlew.bat" if os.name == "nt" else "gradlew")
            done = subprocess.run([str(wrapper), "--offline", "-q", "jar"], cwd=KOTLIN, capture_output=True, text=True,
                                  encoding="utf-8", errors="replace", timeout=900, check=False, shell=os.name == "nt")
            if done.returncode != 0 or not JAR.exists():
                raise unittest.SkipTest("jar не собрался: " + done.stderr[-500:])
        cls.work = Path(tempfile.mkdtemp(prefix="kotlin-port-"))
        page = PAGE.read_text(encoding="utf-8")
        start = page.index('aria-label="Текст">') + len('aria-label="Текст">')
        cls.pangrams = cls.work / "pangrams.txt"
        cls.pangrams.write_text(page[start:page.index("</textarea>", start)], encoding="utf-8")
        if BOOK.exists():
            cls.long = cls.work / "long.txt"
            cls.long.write_text(long_repeats(BOOK.read_text(encoding="utf-8")), encoding="utf-8")

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "work"):
            shutil.rmtree(cls.work, ignore_errors=True)

    def report(self, name: str, *args: str) -> None:
        js, kt = self.work / f"{name}-js.json", self.work / f"{name}-kt.json"
        run([self.node, "--max-old-space-size=8000", str(JS_REPORT), str(PAGE), *args, "--out", str(js)])
        run([self.java, "-Xss64m", "-Xmx12g", "-jar", str(JAR), "report", *args, "--merge", "0", "--out", str(kt)])
        a = json.loads(js.read_text(encoding="utf-8"))
        b = json.loads(kt.read_text(encoding="utf-8"))
        self.assertGreater(len(a["positions"]), 0)
        found = differences(a, b, ignore=frozenset({"merge", "merged"}))
        self.assertEqual(found, [], f"{name}: Kotlin ≠ JavaScript")

    def test_pangrams(self) -> None:
        """Панграммы: «Авто» (наборов нет — текст короче 1025), k = 2 и 3, ручные ширины."""
        self.report("pangrams", "--file", str(self.pangrams), "--keep-classes", "--dump", "--positions", "40")
        self.report("pangrams-k3", "--file", str(self.pangrams), "--k", "3", "--keep-classes", "--dump", "--positions", "40")
        self.report("pangrams-w", "--file", str(self.pangrams), "--widths", "1 3 65", "--keep-classes", "--dump", "--positions", "40")

    def test_book_slices(self) -> None:
        """30 000 символов книги: обе памяти, пороги 0.75/32 и 0.8/64, k = 3 (наборы — двумя проходами), ручные ширины."""
        if not BOOK.exists():
            self.skipTest("нет книги")
        piece = ["--file", str(BOOK), "--normalise", "--from", "400000", "--to", "430000", "--keep-classes", "--dump", "--positions", "60"]
        self.report("b30", *piece)
        self.report("b30-08-64", *piece, "--tau", "0.8", "--near", "64")
        self.report("b30-k3", *piece, "--k", "3")
        for widths in ["1 5 17", "3 9", "1 9 11"]:
            self.report("b30-" + widths.replace(" ", "_"), *piece, "--widths", widths)

    def test_whole_book(self) -> None:
        """Вся «Война и мир» (DAMP_DETECTORS_FULL=1): массивы обеих памятей и ответы на 200 позициях."""
        if os.environ.get("DAMP_DETECTORS_FULL") != "1":
            self.skipTest("вся книга — DAMP_DETECTORS_FULL=1")
        if not BOOK.exists():
            self.skipTest("нет книги")
        self.report("book", "--file", str(BOOK), "--normalise", "--dump", "--positions", "200")

    def stream_check(self, name: str, *args: str, env: dict[str, str] | None = None) -> None:
        out = self.work / f"{name}-stream.json"
        run([self.java, "-Xss64m", "-Xmx12g", "-jar", str(JAR), "stream-check", *args, "--out", str(out)], env=env)
        result = json.loads(out.read_text(encoding="utf-8"))
        self.assertGreater(result["answers"], 0)
        self.assertTrue(result["ok"], f"{name}: поток ≠ обычное обучение: {result['problems']}")
        if "encoder" in result:
            self.assertTrue(result["encoder"], f"{name}: файл номеров ≠ normalise()")

    def test_stream_matches_direct(self) -> None:
        """Потоковое обучение проходами (через файл номеров, блоками в несколько потоков) = обычное: числа, массивы
        обеих памятей, ответы. Блоки малые — стыков много."""
        self.stream_check("pangrams", "--file", str(self.pangrams), "--threads", "4", "--block", "16", "--positions", "40")
        self.stream_check("pangrams-w", "--file", str(self.pangrams), "--widths", "1 3 65", "--k", "3", "--threads", "4", "--block", "7",
                          "--positions", "40")
        if not BOOK.exists():
            return
        piece = ["--file", str(BOOK), "--normalise", "--from", "400000", "--to", "430000", "--positions", "100"]
        self.stream_check("b30", *piece, "--block", "1000")
        self.stream_check("long", "--file", str(self.long), "--normalise", "--positions", "60", "--block", "4096")
        # Классы окон слоёв хранятся в файлах между проходами (--store): тот же итог.
        self.stream_check("pangrams-store", "--file", str(self.pangrams), "--threads", "4", "--block", "16", "--positions", "40", "--store")
        self.stream_check("b30-store", *piece, "--block", "1000", "--store")
        self.stream_check("b30-k3-store", *piece, "--k", "3", "--block", "777", "--store")
        self.stream_check("b30-08-store", *piece, "--tau", "0.8", "--near", "64", "--block", "4096", "--store")
        self.stream_check("long-store", "--file", str(self.long), "--normalise", "--positions", "60", "--block", "4096", "--store")
        # Сито (--sieve <биты>): в таблицу слоя — только куски, чьи счётчики дошли до k; тот же итог (кроме числа разных
        # кусков — сито его не знает), даже при крошечном сите, где проходит почти всё.
        self.stream_check("pangrams-sieve", "--file", str(self.pangrams), "--threads", "4", "--block", "16", "--positions", "40", "--sieve", "8")
        self.stream_check("b30-sieve", *piece, "--block", "1000", "--sieve", "12")
        self.stream_check("b30-k3-sieve", *piece, "--k", "3", "--block", "777", "--sieve", "14")
        self.stream_check("long-sieve", "--file", str(self.long), "--normalise", "--positions", "60", "--block", "4096", "--sieve", "16")
        # Таблица потока вливается в общую по ходу прохода (здесь — каждые 50 кусков, обычно — 2^18): тот же итог.
        flush = {"DETECTORS_TABLE_FLUSH": "50"}
        self.stream_check("b30-flush", *piece, "--block", "1000", env=flush)
        self.stream_check("b30-store-flush", *piece, "--block", "1000", "--store", env=flush)
        self.stream_check("b30-sieve-flush", *piece, "--k", "3", "--block", "777", "--sieve", "12", env=flush)
        # Бюджет ёмкости (--budget): самые частые куски слоя; с ситом — порог допуска по оценкам и повтор при нехватке
        # (запас 0.2 — повторы почти на каждом слое). Тот же итог, что у обычного обучения с тем же бюджетом.
        self.stream_check("b30-budget", *piece, "--block", "1000", "--budget", "500")
        self.stream_check("b30-budget-sieve", *piece, "--block", "1000", "--budget", "500", "--sieve", "10")
        self.stream_check("b30-budget-retry", *piece, "--block", "1000", "--budget", "500", "--sieve", "10",
                          env={"DETECTORS_BUDGET_MARGIN": "0.2"})
        self.stream_check("b30-k3-budget-sieve", *piece, "--k", "3", "--block", "777", "--budget", "300", "--sieve", "12")
        self.stream_check("long-budget-sieve", "--file", str(self.long), "--normalise", "--positions", "60", "--block", "4096",
                          "--budget", "3000", "--sieve", "14")
        self.stream_check("b30-08-64", *piece, "--tau", "0.8", "--near", "64", "--block", "4096")
        self.stream_check("b30-k3", *piece, "--k", "3", "--block", "1000")
        for widths in ["1 5 17", "3 9"]:
            self.stream_check("b30-" + widths.replace(" ", "_"), *piece, "--widths", widths, "--block", "777")

    def test_stream_whole_book(self) -> None:
        """Вся «Война и мир» (DAMP_DETECTORS_FULL=1): файл номеров = normalise(), поток блоками по 4096 = обычное."""
        if os.environ.get("DAMP_DETECTORS_FULL") != "1":
            self.skipTest("вся книга — DAMP_DETECTORS_FULL=1")
        if not BOOK.exists():
            self.skipTest("нет книги")
        self.stream_check("book", "--file", str(BOOK), "--normalise", "--block", "4096", "--positions", "200")

    def compact_check(self, name: str, *args: str) -> None:
        out = self.work / f"{name}-compact.json"
        run([self.java, "-Xss64m", "-Xmx12g", "-jar", str(JAR), "compact-check", *args, "--out", str(out)])
        result = json.loads(out.read_text(encoding="utf-8"))
        self.assertGreater(result["answers"], 0)
        self.assertTrue(result["ok"], f"{name}: сжатая память ≠ обычной: {result['problems']}")

    def test_compact_matches_plain(self) -> None:
        """Сжатая без потерь память кусков = обычная: каждый узел и ответы (номера — прежние)."""
        self.compact_check("pangrams", "--file", str(self.pangrams), "--positions", "40")
        self.compact_check("pangrams-w", "--file", str(self.pangrams), "--widths", "1 3 65", "--k", "3", "--positions", "40")
        if not BOOK.exists():
            return
        piece = ["--file", str(BOOK), "--normalise", "--from", "400000", "--to", "430000", "--positions", "200"]
        self.compact_check("b30", *piece)
        self.compact_check("b30-08-64", *piece, "--tau", "0.8", "--near", "64")
        self.compact_check("b30-k3", *piece, "--k", "3")
        for widths in ["1 5 17", "3 9", "1 9 11"]:
            self.compact_check("b30-" + widths.replace(" ", "_"), *piece, "--widths", widths)
        if os.environ.get("DAMP_DETECTORS_FULL") == "1":
            self.compact_check("book", "--file", str(BOOK), "--normalise", "--positions", "300")

    def test_classes_agree(self) -> None:
        """Версия 27 (порог 0.8): класс окна L при поиске = класс этого окна при обучении (ссылки на близкие — согласованы)."""
        cases = [("pangrams", ["--file", str(self.pangrams)])]
        if BOOK.exists():
            piece = ["--file", str(BOOK), "--normalise", "--from", "400000", "--to", "430000"]
            cases += [("b30", piece), ("b30-k3", piece + ["--k", "3"]), ("b30-w", piece + ["--widths", "1 5 17"])]
            if os.environ.get("DAMP_DETECTORS_FULL") == "1":
                cases.append(("book", ["--file", str(BOOK), "--normalise"]))
        for name, args in cases:
            out = self.work / f"{name}-classes.json"
            run([self.java, "-Xss64m", "-Xmx12g", "-jar", str(JAR), "classes-check", *args, "--out", str(out)])
            result = json.loads(out.read_text(encoding="utf-8"))
            self.assertTrue(result["ok"], f"{name}: класс при поиске ≠ класс при обучении: {result}")

    def test_server(self) -> None:
        """Сервер страницы 27: с merge=0 — то же, что считала страница 26; по умолчанию (0.8) — текст → память → ответ."""
        import socket
        import time
        import urllib.request
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        server = subprocess.Popen([self.java, "-Xss64m", "-Xmx12g", "-jar", str(JAR), "serve", "--port", str(port)],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        base = f"http://127.0.0.1:{port}"
        try:
            for _ in range(100):
                try:
                    urllib.request.urlopen(base + "/", timeout=1).read()
                    break
                except OSError:
                    time.sleep(0.2)
            cases = [("pangrams", [str(self.pangrams)])]
            if BOOK.exists():
                cases.append(("b30", [str(BOOK), "--normalise", "--from", "400000", "--to", "430000", "--positions", "40"]))
                cases.append(("b30-w", [str(BOOK), "--normalise", "--from", "400000", "--to", "430000", "--widths", "1 5 17", "--k", "3",
                                        "--positions", "30"]))
                if os.environ.get("DAMP_DETECTORS_FULL") == "1":
                    cases.append(("book", [str(BOOK), "--normalise", "--positions", "40"]))
            for name, args in cases:
                done = subprocess.run([self.node, "--max-old-space-size=8000", str(SERVER_CHECK), str(PAGE), base, *args], capture_output=True,
                                      text=True, encoding="utf-8", timeout=1800, check=False)
                self.assertEqual(done.returncode, 0, done.stderr[-2000:])
                result = json.loads(done.stdout)
                self.assertGreater(result["positions"], 0)
                self.assertTrue(result["ok"], f"сервер ≠ страница 26 ({name}): {result['problems']}")
            # Версия 27: панграммы → память готова → ответ на позицию с окнами и узлами.
            post = json.loads(urllib.request.urlopen(urllib.request.Request(base + "/api/text?k=2&widths=auto",
                                                                             data=self.pangrams.read_bytes(), method="POST")).read())
            for _ in range(200):
                status = json.loads(urllib.request.urlopen(f"{base}/api/status?version={post['version']}").read())
                if status["state"] != "building":
                    break
                time.sleep(0.1)
            self.assertEqual(status["state"], "ready")
            self.assertEqual(status["stats"]["merge"], 80)
            view = json.loads(urllib.request.urlopen(f"{base}/api/view?version={post['version']}&pos=20&half=10").read())
            self.assertEqual(len(view["windows"]), 3 * len(post["widths"]))
            self.assertIsNotNone(view["answer"])
            self.assertGreater(len(view["answer"]["nodes"]), 0)
            self.assertEqual(urllib.request.urlopen(base + "/").status, 200)
        finally:
            stop(server)

    def test_fast_training_matches_direct(self) -> None:
        """Быстрое обучение = прямое (speed-check): «Авто», k = 3, ручные ширины, пороги 0.75/32 и 0.8/64, без правила 0.8,
        опытные пороги, длинные почти-повторы (ссылки на слоях длиннее 66 букв); вся книга — DAMP_DETECTORS_FULL=1."""
        cases = [("pangrams", ["--file", str(self.pangrams)]), ("pangrams-w", ["--file", str(self.pangrams), "--widths", "1 3 65", "--k", "3"])]
        if BOOK.exists():
            piece = ["--file", str(BOOK), "--normalise", "--from", "400000", "--to", "430000"]
            cases += [("long", ["--file", str(self.long), "--normalise", "--positions", "60"]),
                      ("b30", piece), ("b30-k3", piece + ["--k", "3"]), ("b30-w", piece + ["--widths", "1 5 17"]),
                      ("b30-w2", piece + ["--widths", "3 9"]), ("b30-08", piece + ["--tau", "0.8", "--near", "64"]),
                      ("b30-m0", piece + ["--merge", "0"]), ("b30-m1", piece + ["--merge", "1"]), ("b30-m75", piece + ["--merge", "75"]),
                      ("b30-budget", piece + ["--budget", "500"]),
                      ("b200", ["--file", str(BOOK), "--normalise", "--from", "500000", "--to", "700000"])]
            if os.environ.get("DAMP_DETECTORS_FULL") == "1":
                cases.append(("book", ["--file", str(BOOK), "--normalise", "--positions", "200"]))
        for name, args in cases:
            out = self.work / f"{name}-speed.json"
            run([self.java, "-Xss64m", "-Xmx12g", "-jar", str(JAR), "speed-check", *args, "--out", str(out)])
            result = json.loads(out.read_text(encoding="utf-8"))
            self.assertTrue(result["ok"], f"{name}: быстрое обучение ≠ прямого: {result['problems']}")

    def test_tree_matches_letters(self) -> None:
        """Поиск близких по устройству узлов (DETECTORS_TREE=1 — на всех слоях) = поиск по буквам: массивы обеих памятей с
        классами окон обучения и ответы — побайтно; быстрый путь по узлам = прямой."""
        if not BOOK.exists():
            self.skipTest("нет книги")
        piece = ["--file", str(BOOK), "--normalise", "--from", "400000", "--to", "430000"]
        long = ["--file", str(self.long), "--normalise"]
        for name, args in [("b30", piece), ("b30-m75", piece + ["--merge", "75"]), ("long", long)]:
            outs = []
            for tree in ("0", "1"):
                out = self.work / f"{name}-tree{tree}.json"
                run([self.java, "-Xss64m", "-Xmx12g", "-jar", str(JAR), "report", *args, "--keep-classes", "--dump", "--positions", "60",
                     "--out", str(out)], env={"DETECTORS_TREE": tree})
                outs.append(out.read_bytes())
            self.assertEqual(outs[0], outs[1], f"{name}: поиск по узлам ≠ поиску по буквам")
        for name, args in [("b30", piece), ("long", long)]:
            out = self.work / f"{name}-tree-speed.json"
            run([self.java, "-Xss64m", "-Xmx12g", "-jar", str(JAR), "speed-check", *args, "--positions", "60", "--out", str(out)],
                env={"DETECTORS_TREE": "1"})
            result = json.loads(out.read_text(encoding="utf-8"))
            self.assertTrue(result["ok"], f"{name}: по узлам быстрое ≠ прямого: {result['problems']}")

    def test_lazy_query_matches_all(self) -> None:
        """Ленивые классы окон поиска (только те, от которых зависит ответ; с --trained — ещё и готовые классы окон обучения)
        = расчёт всех окон контекста по слоям: ответ каждого места (узлы, близость, точное ли, проверки окна, узлы рисунка,
        наборы) — тот же (lazy-check); вся книга — DAMP_DETECTORS_FULL=1. Мера поиска (готовые классы для окон, не задетых
        опечаткой) = search_eval.js до знака — в test_search_measure."""
        cases = [("pangrams", ["--file", str(self.pangrams)]), ("pangrams-w", ["--file", str(self.pangrams), "--widths", "1 3 65", "--k", "3"])]
        if BOOK.exists():
            piece = ["--file", str(BOOK), "--normalise", "--from", "400000", "--to", "430000"]
            cases += [("b30", piece), ("b30-k3", piece + ["--k", "3"]), ("b30-08", piece + ["--tau", "0.8", "--near", "64"]),
                      ("b30-m0", piece + ["--merge", "0"]), ("long", ["--file", str(self.long), "--normalise"])]
            if os.environ.get("DAMP_DETECTORS_FULL") == "1":
                cases.append(("book", ["--file", str(BOOK), "--normalise", "--positions", "300"]))
        for name, args in cases:
            for trained in ([], ["--trained"]):
                out = self.work / f"{name}-lazy{len(trained)}.json"
                run([self.java, "-Xss64m", "-Xmx12g", "-jar", str(JAR), "lazy-check", *args, *trained, "--out", str(out)])
                result = json.loads(out.read_text(encoding="utf-8"))
                self.assertGreater(result["answers"], 0)
                self.assertTrue(result["ok"], f"{name} {trained}: ленивый поиск ≠ расчёту всех окон: {result['differ']} из {result['answers']}")

    def test_page_graph_in_place(self) -> None:
        """Граф страницы 27 обновляется на месте (Chrome через сервер, «Война и мир»)."""
        import importlib.util
        import socket
        import time
        import urllib.request
        if importlib.util.find_spec("playwright") is None or not Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe").exists():
            self.skipTest("нужны playwright и Chrome")
        if not BOOK.exists():
            self.skipTest("нет книги")
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        server = subprocess.Popen([self.java, "-Xss64m", "-Xmx12g", "-jar", str(JAR), "serve", "--port", str(port)],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(100):
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=1).read()
                    break
                except OSError:
                    time.sleep(0.2)
            done = subprocess.run([sys.executable, str(ROOT / "tools" / "page27" / "graph_check.py"), f"http://127.0.0.1:{port}"],
                                  capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600, check=False,
                                  env=dict(os.environ, PYTHONIOENCODING="utf-8"))
            self.assertEqual(done.returncode, 0, done.stdout[-3000:] + done.stderr[-2000:])
        finally:
            stop(server)

    def test_search_measure(self) -> None:
        """Мера нечёткого поиска: 30 мест, 300 случайных — те же числа до знака (время не сверяется): ленивый поиск с готовыми
        классами окон обучения (по умолчанию), расчёт всех окон (--plain), сжатая память (--compact)."""
        if not BOOK.exists():
            self.skipTest("нет книги")
        config = self.work / "eval.json"
        config.write_text(json.dumps({"name": "v26", "parts": [{"file": str(PAGE), "kind": "combo"}]}), encoding="utf-8")
        js, kt = self.work / "eval-js.json", self.work / "eval-kt.json"
        env = dict(os.environ, D="32", R="300")
        with js.open("w", encoding="utf-8") as out:
            done = subprocess.run([self.node, "--expose-gc", "--max-old-space-size=8000", str(SEARCH_EVAL), str(config), str(BOOK), "30"],
                                  stdout=out, stderr=subprocess.PIPE, text=True, encoding="utf-8", env=env, timeout=1800, check=False)
        self.assertEqual(done.returncode, 0, done.stderr)
        a = json.loads(js.read_text(encoding="utf-8"))
        for flags in ([], ["--plain"], ["--compact"]):
            run([self.java, "-Xss64m", "-Xmx12g", "-jar", str(JAR), "eval", "--book", str(BOOK), "--places", "30", "--R", "300", "--merge", "0", *flags,
                 "--out", str(kt)])
            b = json.loads(kt.read_text(encoding="utf-8"))
            found = differences(a, b, ignore=frozenset({"name", "file", "mb", "seconds", "msPerQuery", "merge", "merged", "chunkNodes", "MB", "compactMB"}))
            self.assertEqual(found, [], f"мера поиска {' '.join(flags)}: Kotlin ≠ JavaScript")


if __name__ == "__main__":
    unittest.main()
