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
        first, model = self._answer(server.see(self.body)), server.model
        offered = server.snapshots()
        self.assertTrue(offered["enabled"], offered["reason"])
        self.assertEqual([item["name"] for item in offered["items"]], ["a", "b", "c"])  # папка без снимка не предлагается
        self.assertEqual(offered["current"], "a")
        checks = {item["name"]: item["check"] for item in offered["items"]}
        self.assertEqual(checks, {"a": {"same": self.CONTROL, "control": self.CONTROL}, "b": None, "c": None})

        to_b = server.switch("b")
        self.assertTrue(to_b["fresh"])  # снимок b в этом запуске ещё не грузился — сверка
        self.assertEqual(to_b["current"], "b")
        self.assertEqual({item["name"]: item["check"] for item in to_b["items"]}["b"], {"same": self.CONTROL, "control": self.CONTROL})
        back = server.switch("a")
        self.assertFalse(back["fresh"])  # a сверен при запуске — повторно без сверки
        self.assertEqual(back["current"], "a")
        self.assertFalse(server.switch("a")["fresh"])  # та же карта — ничего не меняется
        self.assertEqual(self._answer(server.see(self.body)), first)
        self.assertEqual(server.model, model)
        self.assertEqual(len(notes), 2)
        self.assertIn(f"сверка на {self.CONTROL} картинках", notes[0])
        self.assertIn("без сверки", notes[1])
        with self.assertRaises(ValueError):
            server.switch("не снимок")

    def test_unreadable_snapshot_keeps_the_current_map(self) -> None:
        notes: list[str] = []
        server = self._server("a", notes=notes)
        server.prepare()
        first, model = self._answer(server.see(self.body)), server.model
        with self.assertRaises(RuntimeError) as failure:
            server.switch("c")
        self.assertIn("записан версией 0.0.1", str(failure.exception))
        offered = server.snapshots()
        self.assertEqual((offered["current"], offered["loading"]), ("a", ""))
        self.assertIsNone({item["name"]: item["check"] for item in offered["items"]}["c"])
        self.assertEqual(self._answer(server.see(self.body)), first)  # прежний цикл отвечает так же, до бита
        self.assertEqual(server.model, model)
        self.assertEqual(len(notes), 1)
        self.assertIn("карта не сменилась", notes[0])
        self.assertIn("осталась a", notes[0])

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
