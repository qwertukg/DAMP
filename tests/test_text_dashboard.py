"""Дашборд текста через damp_api (client/dashboard/text_server.py, кубик damp.cycle.book, часть TrainedBook): карты
уровней, отклик на набранный текст и то, что получает страница, — те же значения, что у системы напрямую."""
import base64
import json
import os
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

os.environ.setdefault("RERUN", "off")

import numpy as np  # noqa: E402

from damp_api import Damp, TextLevelMap, TextSight, TrainedBook  # noqa: E402

from tests.test_text_levels import BOOK  # noqa: E402


class BookDashboardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.folder = tempfile.TemporaryDirectory()
        cls.path = Path(cls.folder.name) / "book.txt"
        cls.path.write_text(BOOK, encoding="utf-8", newline="")
        cls.damp = Damp(log_file=False)
        cls.book = cls.damp.cycle.book(cls.path, widths=(2, 4), map_points=300)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.folder.cleanup()

    def test_part_and_maps(self) -> None:
        book = self.book
        self.assertIsInstance(book, TrainedBook)
        self.assertEqual((book.book, book.symbols, book.keyholes), ("book.txt", len(BOOK), (2, 4)))
        self.assertEqual(book.text(0, 7), "кодовое")
        self.assertIn("\n", book.alphabet)
        maps = book.maps()
        self.assertTrue(all(isinstance(level, TextLevelMap) for level in maps))
        self.assertEqual([level.keyhole for level in maps], [2, 4])
        self.assertEqual([level.colour for level in maps], [(226, 43, 43), (137, 43, 226)])  # красный — узкое, фиолетовый — широкое
        for level in maps:
            self.assertEqual(level.points, len(level.y))
            self.assertLessEqual(level.points, 300)
            self.assertEqual(len({(int(y), int(x)) for y, x in zip(level.y, level.x)}), level.points)
            self.assertTrue(all(0 <= int(y) < level.rows and 0 <= int(x) < level.columns for y, x in zip(level.y, level.x)))
            self.assertTrue(all(1 <= len(tail) <= level.keyhole for tail in level.tails))
            self.assertGreaterEqual(int(np.min(level.places)), 1)
            # Детекторы над картой (§6.4): центры внутри карты, слои идут по порядку порогов.
            self.assertGreater(level.detectors, 0)
            self.assertEqual({len(level.detector_y), len(level.detector_x), len(level.detector_layer)}, {level.detectors})
            self.assertTrue(np.all((level.detector_y >= 0) & (level.detector_y < level.rows)))
            self.assertTrue(np.all((level.detector_x >= 0) & (level.detector_x < level.columns)))
            self.assertEqual(int(np.max(level.detector_layer)) + 1, len(level.detector_thresholds))
            self.assertEqual(list(level.detector_thresholds), sorted(level.detector_thresholds))
        self.assertEqual(maps[0].covered, 1.0)
        self.assertTrue(any("␣" in tail for tail in maps[0].tails))  # пробел показан видимым знаком

    def test_see_matches_system(self) -> None:
        sight = self.book.see("Окно вним")
        self.assertIsInstance(sight, TextSight)
        self.assertEqual("".join(sight.symbols), "окно вним")
        direct = self.book._memory.see("Окно вним")
        for mine, theirs, level in zip(sight.levels, direct.levels, self.book.maps()):
            self.assertEqual(mine.keyhole, theirs.width)
            np.testing.assert_array_equal(mine.lit_point, theirs.lit_point)
            np.testing.assert_array_equal(mine.fired_detector, theirs.fired_detector)
            np.testing.assert_allclose(mine.fired_level, theirs.fired_level)
            self.assertTrue(np.all(mine.fired_detector < level.detectors))
            self.assertEqual([branch.symbols for branch in mine.continuations], [branch.symbols for branch in theirs.branches])
            self.assertTrue(np.all(mine.lit_point < level.points))
        self.assertEqual(sight.levels[-1].continuations[0].text, "ания")
        pair = self.book.compare("проверка", "прверка")
        self.assertEqual([(level.keyhole, level.first_ones, level.second_ones, level.shared) for level in pair], [(2, 3, 3, 3), (4, 7, 7, 7)])
        self.assertEqual([level.similarity for level in pair], [1.0, 1.0])

    def test_page_data_and_server(self) -> None:
        from dashboard.text_server import BookData, BookServer

        self.assertEqual([BookData.level_name(width) for width in (1, 2, 4, 8, 16)], ["буквы", "буквы", "слоги", "слова", "слова"])
        server = BookServer(self.damp, book=str(self.path), widths=(2, 4), map_points=300, port=0)
        server.prepare()
        http = server._http()
        port = http.server_address[1]
        worker = threading.Thread(target=http.serve_forever, daemon=True)
        worker.start()
        try:
            base = f"http://127.0.0.1:{port}"
            page = urllib.request.urlopen(f"{base}/").read().decode("utf-8")
            self.assertIn("/static/text.js", page)
            model = json.loads(urllib.request.urlopen(f"{base}/api/model").read().decode("utf-8"))
            self.assertEqual((model["book"], model["symbols"], len(model["levels"])), ("book.txt", len(BOOK), 2))
            level = model["levels"][-1]
            self.assertEqual(len(np.frombuffer(base64.b64decode(level["y"]), dtype="<i2")), level["points"])
            self.assertEqual(len(level["tails"]), level["points"])
            self.assertEqual(len(np.frombuffer(base64.b64decode(level["detector_radius"]), dtype="<f4")), level["detectors"])
            self.assertEqual(len(np.frombuffer(base64.b64decode(level["detector_layer"]), dtype="<i2")), level["detectors"])
            self.assertEqual(model["detector_threshold"], 0.5)
            request = urllib.request.Request(f"{base}/api/see", data=json.dumps({"text": "Окно вним"}).encode("utf-8"),
                                             headers={"Content-Type": "application/json"})
            answer = json.loads(urllib.request.urlopen(request).read().decode("utf-8"))
            self.assertTrue(answer["ok"])
            top = answer["levels"][-1]
            self.assertEqual("".join(top["continuations"][0]["symbols"]), "ания")
            lit = np.frombuffer(base64.b64decode(top["lit"]), dtype="<i4")
            values = np.frombuffer(base64.b64decode(top["values"]), dtype="<f4")
            self.assertEqual(lit.shape, values.shape)
            self.assertGreater(lit.shape[0], 0)
            self.assertAlmostEqual(float(values.max()), 1.0, places=6)
            fired = np.frombuffer(base64.b64decode(top["fired"]), dtype="<i4")
            fired_levels = np.frombuffer(base64.b64decode(top["fired_levels"]), dtype="<f4")
            self.assertEqual(fired.shape, fired_levels.shape)
            self.assertTrue(np.all(fired_levels >= model["detector_threshold"]))
            request = urllib.request.Request(f"{base}/api/compare", data=json.dumps({"first": "раскладка", "second": "раскладки"}).encode("utf-8"),
                                             headers={"Content-Type": "application/json"})
            pair = json.loads(urllib.request.urlopen(request).read().decode("utf-8"))
            self.assertTrue(pair["ok"])
            self.assertEqual([level["keyhole"] for level in pair["levels"]], [2, 4])
            self.assertTrue(all(0.0 < level["similarity"] < 1.0 and level["shared"] < level["first"] for level in pair["levels"]))
        finally:
            http.shutdown()
            http.server_close()


if __name__ == "__main__":
    unittest.main()
