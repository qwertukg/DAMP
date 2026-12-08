"""Выбор карты в дашборде (client/dashboard/server.py): снимки из папки загруженного снимка, смена обученного цикла
без перезапуска, сверка только при первой загрузке снимка в этом запуске; после возврата на прежнюю карту ответ на
рисунок и модель страницы — те же до бита."""
import base64
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("RERUN", "off")

import numpy as np  # noqa: E402

from damp_api import Damp  # noqa: E402


class DashboardSnapshotsTest(unittest.TestCase):
    """Два снимка малого цикла в одной папке (копии) и папка без снимка: что предлагается, как меняется карта."""

    TRAIN = 30
    CONTROL = 4

    @classmethod
    def setUpClass(cls) -> None:
        from torchvision.datasets import MNIST

        cls.folder = tempfile.TemporaryDirectory()
        root = Path(cls.folder.name)
        damp = Damp(log_file=False, changes={"LADDER_TRAIN_VIEWS": (), "DASHBOARD_FILE_PREFIX": str(root / "ladder")})
        ladder = damp.cycle.trained(cls.TRAIN)
        cls.root = root / "snapshots"
        ladder.save(str(cls.root / "a"), label="тест", control=cls.CONTROL)
        shutil.copytree(cls.root / "a", cls.root / "b")
        (cls.root / "не снимок").mkdir()
        # Снимок другой версии, который этот код прочитать не может: описание целое, граф оборван.
        shutil.copytree(cls.root / "a", cls.root / "c")
        meta = json.loads((cls.root / "c" / "snapshot.json").read_text(encoding="utf-8"))
        (cls.root / "c" / "snapshot.json").write_text(json.dumps({**meta, "version": "0.0.1"}, ensure_ascii=False), encoding="utf-8")
        graph = (cls.root / "c" / "graph.json").read_bytes()
        (cls.root / "c" / "graph.json").write_bytes(graph[: len(graph) // 2])
        image = MNIST(root="./data", train=False, download=True).data[0].numpy().astype(np.uint8)
        cls.body = {"image": base64.b64encode(image.tobytes()).decode("ascii"), "final": False}

    @classmethod
    def tearDownClass(cls) -> None:
        cls.folder.cleanup()

    def _server(self, name: str, *, workers: int = 0, notes: "list[str] | None" = None):  # noqa: ANN202
        from dashboard.server import DashboardServer

        path = str(self.root / name)
        damp = Damp.from_snapshot(path, log_file=False, changes={"CACHE_ENABLED": False})
        return DashboardServer(damp, load=path, workers=workers, notify=None if notes is None else notes.append)

    @staticmethod
    def _answer(raw: bytes) -> dict:
        answer = json.loads(raw.decode("utf-8"))
        answer.pop("ms", None)  # время пути рисунка
        return answer

    def test_switch_checks_only_on_first_load_and_returns_the_same(self) -> None:
        notes: list[str] = []
        server = self._server("a", notes=notes)
        server.prepare()
        going = server.snapshots()["checking"]  # сверка снимка идёт в фоне: страница уже отвечает
        self.assertEqual((going["name"], going["total"]), ("a", self.CONTROL))
        first, model = self._answer(server.see(self.body)), server.model  # рисунок — между картинками сверки
        self.assertTrue(server.wait_background(120))
        offered = server.snapshots()
        self.assertEqual(offered["checking"], {"name": "a", "done": self.CONTROL, "total": self.CONTROL, "same": self.CONTROL,
                                               "running": False})
        self.assertTrue(offered["enabled"], offered["reason"])
        self.assertEqual([item["name"] for item in offered["items"]], ["a", "b", "c"])  # папка без снимка не предлагается
        self.assertEqual(offered["current"], "a")
        checks = {item["name"]: item["check"] for item in offered["items"]}
        self.assertEqual(checks, {"a": {"same": self.CONTROL, "control": self.CONTROL}, "b": None, "c": None})

        to_b = server.switch("b")
        self.assertTrue(to_b["fresh"])  # снимок b в этом запуске ещё не грузился — сверка, в фоне
        self.assertEqual(to_b["current"], "b")
        self.assertTrue(server.wait_background(120))
        checked = {item["name"]: item["check"] for item in server.snapshots()["items"]}
        self.assertEqual(checked["b"], {"same": self.CONTROL, "control": self.CONTROL})
        back = server.switch("a")
        self.assertFalse(back["fresh"])  # a сверен при запуске — повторно без сверки
        self.assertEqual(back["current"], "a")
        self.assertFalse(server.switch("a")["fresh"])  # та же карта — ничего не меняется
        self.assertEqual(self._answer(server.see(self.body)), first)
        self.assertEqual(server.model, model)
        self.assertTrue(server.wait_background(120))
        self.assertFalse(server.snapshots()["checking"]["running"])
        self.assertEqual(len(notes), 4)
        self.assertIn(f"сверка снимка a на {self.CONTROL} картинках t10k — совпало {self.CONTROL} из {self.CONTROL}", notes[0])
        self.assertIn("сверка идёт в фоне", notes[1])
        self.assertIn(f"сверка снимка b на {self.CONTROL} картинках t10k — совпало {self.CONTROL} из {self.CONTROL}", notes[2])
        self.assertIn("без сверки", notes[3])
        with self.assertRaises(ValueError):
            server.switch("не снимок")

    def test_unreadable_snapshot_keeps_the_current_map(self) -> None:
        notes: list[str] = []
        server = self._server("a", notes=notes)
        server.prepare()
        self.assertTrue(server.wait_background(120))
        first, model = self._answer(server.see(self.body)), server.model
        with self.assertRaises(RuntimeError) as failure:
            server.switch("c")
        self.assertIn("записан версией 0.0.1", str(failure.exception))
        offered = server.snapshots()
        self.assertEqual((offered["current"], offered["loading"]), ("a", ""))
        self.assertIsNone({item["name"]: item["check"] for item in offered["items"]}["c"])
        self.assertEqual(self._answer(server.see(self.body)), first)  # прежний цикл отвечает так же, до бита
        self.assertEqual(server.model, model)
        self.assertTrue(server.wait_background(120))
        self.assertEqual(len(notes), 2)
        self.assertIn("сверка снимка a", notes[0])
        self.assertIn("карта не сменилась", notes[1])
        self.assertIn("осталась a", notes[1])

    def test_answer_from_summary_equals_answer_from_pairs(self) -> None:
        """Ответ сервера по сводке зажжённых точек (LitSummary, с видеокарты) — тот же до байта, что по парам
        «окно — точка» с сортировками на процессоре; кусочки выбранной точки карты — те же."""
        import dataclasses

        from dashboard.server import DashboardData

        server = self._server("a")
        ladder = server.prepare()
        self.assertTrue(server.wait_background(120))
        maps = ladder.maps()
        image = np.frombuffer(base64.b64decode(self.body["image"]), dtype=np.uint8).reshape(28, 28)
        sight = ladder.see(image)
        self.assertTrue(sight.levels and all(level.lit is not None for level in sight.levels))
        self.assertTrue(sight.primary is None or sight.primary.lit is not None)
        plain = dataclasses.replace(
            sight, levels=tuple(dataclasses.replace(level, lit=None) for level in sight.levels),
            primary=None if sight.primary is None else dataclasses.replace(sight.primary, lit=None),
        )
        fast, slow = DashboardData.sight(sight, maps, 40), DashboardData.sight(plain, maps, 40)
        self.assertEqual(json.dumps(fast, sort_keys=True), json.dumps(slow, sort_keys=True))
        checked = 0
        for number, level in enumerate(sight.levels):
            for point in np.unique(np.asarray(level.lit_point))[:6]:
                self.assertEqual(DashboardData.point(sight, number, int(point)), DashboardData.point(plain, number, int(point)))
                checked += 1
        self.assertGreater(checked, 0)

    def test_last_frame_of_a_stroke_is_logged_without_recounting(self) -> None:
        server = self._server("a")
        ladder = server.prepare()
        self.assertTrue(server.wait_background(120))
        seen, logged = [], []
        see, log = ladder.see, ladder.log
        ladder.see = lambda *args, **kwargs: (seen.append(kwargs.get("log", False)), see(*args, **kwargs))[1]
        ladder.log = lambda sight: (logged.append(1), log(sight))[1]
        moving = self._answer(server.see({**self.body, "final": False}))  # кадр, пока кисть ведут
        final = self._answer(server.see({**self.body, "final": True}))  # тот же кадр — штрих закончен
        self.assertEqual(final, moving)
        self.assertEqual((seen, len(logged)), ([False], 1))  # путь посчитан один раз, итог записан в журнал
        other = dict(self.body, image=base64.b64encode(bytes(784)).decode("ascii"), final=True)
        server.see(other)  # другой рисунок, сразу последним кадром: считается с записью в журнал
        self.assertEqual((seen, len(logged)), ([False, True], 1))

    def test_examples_of_any_digit_and_by_number(self) -> None:
        """Пример — любая цифра и картинка MNIST t10k по номеру; без уточнений — цифра рисунков проекта."""
        from torchvision.datasets import MNIST

        server = self._server("a")
        server.prepare()
        self.assertTrue(server.wait_background(120))
        plain = server.example()
        self.assertEqual(plain["digit"], int(Damp(log_file=False).settings["LADDER_FIGURE_DIGIT"]))
        self.assertEqual(plain["pictures"], 10000)
        for digit in (0, 7, 9):
            found = server.example(digit=digit)
            self.assertEqual(found["digit"], digit)
            self.assertLess(found["mnist"], int(Damp(log_file=False).settings["DASHBOARD_EXAMPLES"]))
        numbered = server.example(mnist=1234)
        data = MNIST(root="./data", train=False, download=True)
        self.assertEqual((numbered["mnist"], numbered["digit"]), (1234, int(data.targets[1234])))
        self.assertEqual(base64.b64decode(numbered["image"]), data.data[1234].numpy().astype(np.uint8).tobytes())
        with self.assertRaises(ValueError):
            server.example(mnist=10000)
        images, digits = Damp(log_file=False).stimuli.pictures("test")
        self.assertEqual((images.shape, digits.shape, int(digits[1234])), ((10000, 28, 28), (10000,), numbered["digit"]))
        with self.assertRaises(ValueError):
            Damp(log_file=False).stimuli.pictures("validation")

    def test_settings_of_the_map_with_notes_from_the_config_file(self) -> None:
        """/api/settings: значение карты (из снимка), значение своего файла настроек, раздел, тег и пояснение."""
        from dashboard.server import DashboardServer

        own = bool(Damp(log_file=False).settings["LADDER_SAVE_MAPS"])
        with tempfile.TemporaryDirectory() as folder:
            # Снимок, у которого одна настройка счёта не та, что в своём файле настроек (на путь рисунка она не влияет).
            path = Path(folder) / "other"
            shutil.copytree(self.root / "a", path)
            meta = json.loads((path / "snapshot.json").read_text(encoding="utf-8"))
            meta["settings"]["LADDER_SAVE_MAPS"] = not own
            (path / "snapshot.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
            damp = Damp.from_snapshot(str(path), log_file=False, changes={"CACHE_ENABLED": False})
            server = DashboardServer(damp, load=str(path), workers=0)
            server.prepare()
            payload = json.loads(server.settings().decode("utf-8"))  # сверка ещё идёт в фоне: запрос встаёт в очередь
            self.assertTrue(server.wait_background(120))
            self.assertEqual(json.loads(server.settings().decode("utf-8")), payload)  # второй запрос — тот же ответ
            server.ladder.release()
        self.assertEqual(payload["snapshot"]["name"], "other")
        self.assertEqual(payload["snapshot"]["pictures"], self.TRAIN)
        rows = {row["name"]: row for row in payload["settings"]}
        self.assertGreater(len(rows), 300)
        growth = rows["LADDER_KEYHOLE_GROWTH"]
        self.assertEqual(growth["value"], growth["own"])
        self.assertIn(growth["tag"], ("КАНОН", "РАСШИРЕНИЕ", "НЕ КАНОН"))
        self.assertTrue(growth["section"] and growth["note"])
        self.assertFalse(growth["local"])
        maps = rows["LADDER_SAVE_MAPS"]  # значение карты — из снимка, «своё» — из файла настроек, даже пока идёт сверка
        self.assertEqual((maps["value"], maps["own"]), (not own, own))
        self.assertTrue(rows["DASHBOARD_PORT"]["local"])

    def test_config_notes_read_sections_tags_and_shared_comments(self) -> None:
        from dashboard.server import ConfigNotes

        lines = (
            "# Шапка файла.", "", "# ====", "# 1. Первый раздел: что мерить", "# ====", "[run]", "# Пояснение к первой", "# настройке.",
            "FIRST_KEY = 600  # [РАСШИРЕНИЕ]", 'SECOND_KEY = "none"  # [КАНОН]', "", "LONELY_KEY = [1, 2]",
            "# ====", "# 2. Второй раздел", "# ====", "# Про третью.", "THIRD_KEY = { smooth = 1, article = 2 }  # [НЕ КАНОН] хвост",
        )
        text = chr(10).join(lines) + chr(10)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.toml"
            path.write_text(text, encoding="utf-8")
            notes = ConfigNotes.read(path)
        self.assertEqual(list(notes), ["FIRST_KEY", "SECOND_KEY", "LONELY_KEY", "THIRD_KEY"])
        self.assertEqual(notes["FIRST_KEY"], {"section": "1. Первый раздел: что мерить", "tag": "РАСШИРЕНИЕ", "note": "Пояснение к первой настройке."})
        self.assertEqual((notes["SECOND_KEY"]["tag"], notes["SECOND_KEY"]["note"]), ("КАНОН", "Пояснение к первой настройке."))
        self.assertEqual(notes["LONELY_KEY"], {"section": "1. Первый раздел: что мерить", "tag": "", "note": ""})
        self.assertEqual(notes["THIRD_KEY"], {"section": "2. Второй раздел", "tag": "НЕ КАНОН", "note": "Про третью."})

    def test_switch_is_off_with_workers_and_without_snapshot(self) -> None:
        from dashboard.server import DashboardServer

        with_workers = self._server("a", workers=2)  # процессы не поднимаются: serve не зовётся
        offered = with_workers.snapshots()
        self.assertFalse(offered["enabled"])
        self.assertIn("--workers 0", offered["reason"])
        with self.assertRaises(ValueError):
            with_workers.switch("b")
        trained = DashboardServer(Damp(log_file=False))
        offered = trained.snapshots()
        self.assertFalse(offered["enabled"])
        self.assertEqual(offered["items"], [])
        self.assertIn("--load", offered["reason"])

    def test_snapshots_of_missing_folder_are_empty(self) -> None:
        self.assertEqual(Damp(log_file=False).cycle.snapshots(str(self.root / "нет такой")), ())


if __name__ == "__main__":
    unittest.main()
