"""Граф иерархии обученного цикла (system/damp/cycle/ladder_graph.py, страница дашборда graph3d): сборка по нескольким
обучающим картинкам снимка fav-l0 — биты детекторов кругов дают ровно код точки уровня 0, окна находят свои точки,
связи целы, файл графа читается тем же графом, ответ сервера `GET /api/graph` раскладывается обратно в те же связи."""
import base64
import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("RERUN", "off")

import numpy as np  # noqa: E402

from damp_api import Damp  # noqa: E402

SNAPSHOT = Path(__file__).resolve().parents[1] / "data" / "dashboard" / "trained-0.13.11-600-fav-l0"


@unittest.skipUnless((SNAPSHOT / "snapshot.json").is_file(), "нет снимка fav-l0")
class LadderGraphTest(unittest.TestCase):
    PICTURES = 3

    @classmethod
    def setUpClass(cls) -> None:
        cls.damp = Damp.from_snapshot(str(SNAPSHOT), log_file=False, changes={"CACHE_ENABLED": False})
        cls.ladder = cls.damp.cycle.load(str(SNAPSHOT), check=0)
        cls.folder = tempfile.TemporaryDirectory()
        cls.path = str(Path(cls.folder.name) / "graph.npz")
        build = cls.ladder.graph_build()
        cls.total = build.pictures
        for index in range(cls.PICTURES):
            build.add(index)  # биты детекторов, не давшие код штриха, — RuntimeError
        cls.graph = build.finish(cls.path, source="проба")
        cls.maps = cls.ladder.maps()
        cls.primary = cls.ladder.primary_map()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.folder.cleanup()
        cls.ladder.release()

    def test_tiers_are_the_maps(self) -> None:
        graph = self.graph
        self.assertEqual(self.total, 600)
        self.assertEqual(graph.tiers, ("bits", "level0", *(f"level{level.number}" for level in self.maps), "classes"))
        self.assertEqual(graph.counts[1], int(np.asarray(self.primary.labels).shape[0]))
        for count, level in zip(graph.counts[2:-1], self.maps):
            self.assertEqual(count, int(np.asarray(level.labels).shape[0]))
        self.assertEqual(list(graph.classes), list(range(10)))

    def test_links_are_whole(self) -> None:
        graph = self.graph
        for number, (offsets, children) in enumerate(zip(graph.offsets, graph.children)):
            offsets, children = np.asarray(offsets), np.asarray(children)
            self.assertEqual(offsets.shape[0], graph.counts[number + 1] + 1)
            self.assertEqual(int(offsets[0]), 0)
            self.assertEqual(int(offsets[-1]), children.shape[0])
            self.assertTrue(np.all(np.diff(offsets) >= 0))
            if children.size:
                self.assertLess(int(children.max()), graph.counts[number])
                self.assertGreaterEqual(int(children.min()), 0)
        # Классы сводят все точки верхнего уровня, каждую — к её цифре.
        top = np.asarray(self.maps[-1].labels)
        offsets, children = np.asarray(graph.offsets[-1]), np.asarray(graph.children[-1])
        self.assertEqual(sorted(children.tolist()), list(range(top.shape[0])))
        for node, digit in enumerate(graph.classes):
            self.assertTrue(np.all(top[children[offsets[node]:offsets[node + 1]]] == digit))

    def test_strokes_and_windows_find_their_points(self) -> None:
        stats = self.graph.stats
        level0 = stats["level0"]
        self.assertEqual(level0["code_mismatch"], 0)  # код штриха-образца — код его точки
        self.assertEqual(level0["own"] + level0["same_code"] + level0["strongest"] + level0["silent"], level0["atoms"])
        self.assertGreater(level0["own"], 0.95 * level0["atoms"])
        offsets = [np.asarray(value) for value in self.graph.offsets]
        # Связи вниз есть у точек, чей образец встретился (у точки уровня 0 — ещё у точки штриха с тем же кодом).
        linked = int(np.count_nonzero(np.diff(offsets[0])))
        self.assertGreaterEqual(linked, level0["own"])
        self.assertLessEqual(linked, level0["own"] + level0["same_code"])
        for number, level in enumerate(self.maps):
            found = stats["levels"][f"level{level.number}"]
            self.assertEqual(found["own"] + found["strongest"] + found["silent"], found["windows"])
            self.assertEqual(found["repeated"], 0)  # у точки один образец
            self.assertLessEqual(int(np.count_nonzero(np.diff(offsets[number + 1]))), found["own"])
            self.assertGreater(found["own"], 0)

    def test_bits_are_detector_bits(self) -> None:
        graph = self.graph
        kind, layer = np.asarray(graph.bit_kind), np.asarray(graph.bit_layer)
        self.assertEqual(graph.counts[0], kind.shape[0])
        self.assertTrue(set(kind.tolist()) <= {0, 1})
        self.assertTrue(np.all(layer[kind == 0] < graph.circle_layers))
        self.assertTrue(np.all(layer[kind == 1] < graph.angle_layers))
        self.assertTrue(np.all(np.isfinite(np.asarray(graph.bit_y)[kind == 0])))
        self.assertTrue(np.all(np.isfinite(np.asarray(graph.bit_angle)[kind == 1])))
        # Пара «детектор — бит» не повторяется.
        pairs = np.stack([kind, layer, np.asarray(graph.bit_detector), np.asarray(graph.bit_index)], axis=1)
        self.assertEqual(np.unique(pairs, axis=0).shape[0], pairs.shape[0])

    def test_file_gives_the_same_graph(self) -> None:
        loaded, source = self.damp.cycle.graph(self.path)
        self.assertEqual(source, "проба")
        self.assertEqual(loaded.tiers, self.graph.tiers)
        self.assertEqual(loaded.counts, self.graph.counts)
        for mine, theirs in zip((*self.graph.offsets, *self.graph.children), (*loaded.offsets, *loaded.children)):
            np.testing.assert_array_equal(np.asarray(mine), np.asarray(theirs))
        np.testing.assert_array_equal(np.asarray(self.graph.bit_index), np.asarray(loaded.bit_index))

    def test_page_answer_keeps_the_links(self) -> None:
        from dashboard.server import DashboardData

        answer = DashboardData.graph(self.graph, self.maps, self.primary, self.ladder.sticks())
        self.assertTrue(answer["ready"])
        self.assertEqual([tier["name"] for tier in answer["tiers"]], list(self.graph.tiers))
        for number, tier in enumerate(answer["tiers"][1:]):
            offsets = np.frombuffer(base64.b64decode(tier["offsets"]), dtype="<u4")
            children = np.frombuffer(base64.b64decode(tier["children"]), dtype="<u4")
            np.testing.assert_array_equal(offsets, np.asarray(self.graph.offsets[number]))
            np.testing.assert_array_equal(children, np.asarray(self.graph.children[number]))
        for tier in answer["tiers"][1:-1]:
            cells = np.frombuffer(base64.b64decode(tier["cells"]), dtype="<i2")
            self.assertEqual(cells.shape[0], 2 * tier["count"])


if __name__ == "__main__":
    unittest.main()
