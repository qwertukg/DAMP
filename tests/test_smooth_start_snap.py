"""Расстановка точек плоскости гладкого старта по клеткам (layout/smooth_start.py; вне статьи): прежняя snap и новая
snap_nearest (LADDER_LAYOUT_SMOOTH_START_SNAP = "nearest") — по точке в клетке, место точки сохраняется, промежутки между
сгустками не пропадают; значение по умолчанию — прежняя расстановка; настройка действует только на уровнях с гладким стартом.
Один механизм гладкого старта — список карт LADDER_LAYOUT_SMOOTH_START_MAPS: "levelN", "levelN+", "classes"."""
import os
import unittest

import numpy as np

os.environ.setdefault("RERUN", "off")

from damp import settings  # noqa: E402
from damp.layout import smooth_start  # noqa: E402
from damp.layout.level_memory import MemoryMap  # noqa: E402


def clusters(seed: int, per_cluster: int, centres: "np.ndarray", spread: float = 0.6) -> "np.ndarray":
    """Точки плоскости сгустками вокруг centres."""
    rng = np.random.default_rng(seed)
    return np.concatenate([centre + rng.normal(0.0, spread, size=(per_cluster, 2)) for centre in np.asarray(centres, dtype=np.float64)])


class SnapNearestTest(unittest.TestCase):
    def test_one_point_per_cell_inside_the_grid(self) -> None:
        xy = clusters(0, 120, [[0, 0], [10, 3], [4, 12], [15, 15]])
        cells = smooth_start.snap_nearest(xy, 40, 36)
        self.assertEqual(cells.shape, (xy.shape[0], 2))
        self.assertTrue(np.all((cells[:, 0] >= 0) & (cells[:, 0] < 40) & (cells[:, 1] >= 0) & (cells[:, 1] < 36)))
        self.assertEqual(np.unique(cells[:, 0] * 36 + cells[:, 1]).shape[0], xy.shape[0])  # клетки не повторяются

    def test_lonely_points_keep_their_places(self) -> None:
        # Точки далеко друг от друга: каждая садится в клетку своего места на растянутой плоскости.
        xy = np.asarray([[0.0, 0.0], [0.0, 9.0], [9.0, 0.0], [9.0, 9.0], [4.5, 4.5]])
        cells = smooth_start.snap_nearest(xy, 20, 20)
        place = (xy - xy.min(axis=0)) / (xy.max(axis=0) - xy.min(axis=0)) * (20 - 2.0) + 0.5
        self.assertTrue(np.all(np.abs(cells - place) <= 0.5 + 1e-9))

    def test_points_of_one_place_spread_to_the_nearest_free_cells(self) -> None:
        # Три точки в одном месте: первая берёт клетку места, остальные — ближайшие свободные, по порядку точек.
        cells = smooth_start.snap_nearest(np.zeros((3, 2)), 3, 3)
        self.assertEqual(cells.tolist(), [[0, 0], [0, 1], [1, 0]])

    def test_gap_between_clusters_survives_unlike_bisect(self) -> None:
        # Два сгустка в противоположных углах, занята седьмая часть карты: у новой расстановки середина карты пуста,
        # прежняя разносит пустые клетки равномерно — середина занята.
        xy = clusters(1, 60, [[0, 0], [30, 30]], spread=1.5)
        side = 30
        middle = slice(side // 2 - 3, side // 2 + 3)
        for name, snap, empty in (("nearest", smooth_start.snap_nearest, True), ("bisect", smooth_start.snap, False)):
            with self.subTest(snap=name):
                cells = np.asarray(snap(xy, side, side), dtype=np.int64)
                taken = np.zeros((side, side), dtype=bool)
                taken[cells[:, 0], cells[:, 1]] = True
                self.assertEqual(int(taken.sum()), xy.shape[0])
                self.assertEqual(not taken[middle, :].any() and not taken[:, middle].any(), empty)

    def test_same_points_same_cells(self) -> None:
        xy = clusters(2, 200, [[0, 0], [6, 1], [2, 7]])
        first, second = smooth_start.snap_nearest(xy, 40, 40), smooth_start.snap_nearest(xy.copy(), 40, 40)
        self.assertTrue(np.array_equal(first, second))

    def test_full_grid_and_too_many_points(self) -> None:
        xy = clusters(3, 9, [[0, 0]])
        cells = smooth_start.snap_nearest(xy, 3, 3)  # точек ровно столько, сколько клеток: заняты все
        self.assertEqual(np.unique(cells[:, 0] * 3 + cells[:, 1]).shape[0], 9)
        with self.assertRaises(ValueError):
            smooth_start.snap_nearest(clusters(3, 10, [[0, 0]]), 3, 3)
        self.assertEqual(smooth_start.snap_nearest(np.zeros((0, 2)), 3, 3).shape, (0, 2))
        self.assertEqual(smooth_start.snap_nearest(np.zeros((1, 2)), 3, 3).tolist(), [[0, 0]])


class SmoothCellsPlacementTest(unittest.TestCase):
    @staticmethod
    def codes(seed: int, count: int, length: int = 256, groups: int = 4) -> "np.ndarray":
        rng = np.random.default_rng(seed)
        centres = rng.random((groups, length)) < 0.12
        return (centres[rng.integers(0, groups, size=count)] ^ (rng.random((count, length)) < 0.03)).astype(np.uint8)

    def test_default_is_the_former_placement(self) -> None:
        bits = self.codes(0, 120)
        plain = smooth_start.smooth_cells(bits, 20, 20, perplexity=10.0, seed=0, use_gpu=False)
        named = smooth_start.smooth_cells(bits, 20, 20, perplexity=10.0, seed=0, use_gpu=False, placement="bisect")
        self.assertTrue(np.array_equal(plain, named))

    def test_nearest_places_the_same_plane_differently_and_validly(self) -> None:
        bits = self.codes(1, 120)
        former = np.asarray(smooth_start.smooth_cells(bits, 20, 20, perplexity=10.0, seed=0, use_gpu=False))
        nearest = np.asarray(smooth_start.smooth_cells(bits, 20, 20, perplexity=10.0, seed=0, use_gpu=False, placement="nearest"))
        self.assertEqual(nearest.shape, former.shape)
        self.assertEqual(np.unique(nearest[:, 0] * 20 + nearest[:, 1]).shape[0], bits.shape[0])
        self.assertFalse(np.array_equal(nearest, former))

    def test_unknown_placement_is_an_error(self) -> None:
        with self.assertRaises(ValueError):
            smooth_start.smooth_cells(self.codes(2, 20), 8, 8, perplexity=5.0, seed=0, use_gpu=False, placement="grid")


class LevelSettingTest(unittest.TestCase):
    def test_config_default_is_bisect(self) -> None:
        self.assertEqual(str(settings.LADDER_LAYOUT_SMOOTH_START_SNAP), "bisect")

    def test_setting_acts_only_on_levels_with_smooth_start(self) -> None:
        with settings.overridden({"LADDER_LAYOUT_SMOOTH_START_MAPS": ["level4+"], "LADDER_LAYOUT_SMOOTH_START_SNAP": "nearest"}):
            self.assertIsNone(MemoryMap.level_settings(3)["LADDER_LAYOUT_SMOOTH_START_SNAP"])  # карта уровня 3 от неё не зависит
            self.assertEqual(MemoryMap.level_settings(4)["LADDER_LAYOUT_SMOOTH_START_SNAP"], "nearest")
            lower, upper = MemoryMap.level_settings(3), MemoryMap.level_settings(4)
        with settings.overridden({"LADDER_LAYOUT_SMOOTH_START_MAPS": ["level4+"], "LADDER_LAYOUT_SMOOTH_START_SNAP": "bisect"}):
            self.assertEqual(MemoryMap.level_settings(3), lower)  # ключ кеша карты уровня 3 не меняется
            self.assertNotEqual(MemoryMap.level_settings(4), upper)  # а уровня 4 — меняется
        with settings.overridden({"LADDER_LAYOUT_SMOOTH_START_MAPS": [], "LADDER_LAYOUT_SMOOTH_START_SNAP": "nearest"}):
            self.assertIsNone(MemoryMap.level_settings(7)["LADDER_LAYOUT_SMOOTH_START_SNAP"])  # гладкого старта нет — настройки нет


class SmoothStartMapsTest(unittest.TestCase):
    """Один механизм гладкого старта — список карт LADDER_LAYOUT_SMOOTH_START_MAPS: "levelN", "levelN+", "classes"."""

    MAPS = ((0, "level0"), (1, "level1"), (2, "level2"), (3, "level3"), (4, "level4"), (5, "level5"), (7, "level7"), (0, "classes"))

    def smooth(self, maps: list) -> list[str]:
        """Имена карт из MAPS, которые при таком списке раскладываются с гладкого старта."""
        with settings.overridden({"LADDER_LAYOUT_SMOOTH_START_MAPS": maps}):
            return [name for level, name in self.MAPS if MemoryMap.level_settings(level, name)["LADDER_LAYOUT_SMOOTH_START"]]

    def test_config_default_is_from_level_four(self) -> None:
        self.assertEqual(tuple(settings.LADDER_LAYOUT_SMOOTH_START_MAPS), ("level4+",))
        self.assertFalse(hasattr(settings, "LADDER_LAYOUT_SMOOTH_START_FROM"))  # прежней настройки «с уровня N» нет
        self.assertEqual(self.smooth(list(settings.LADDER_LAYOUT_SMOOTH_START_MAPS)), ["level4", "level5", "level7"])

    def test_any_set_of_maps(self) -> None:
        self.assertEqual(self.smooth([]), [])
        self.assertEqual(self.smooth(["level0", "level4+"]), ["level0", "level4", "level5", "level7"])
        self.assertEqual(self.smooth(["level2"]), ["level2"])  # один уровень, без верхних
        self.assertEqual(self.smooth(["level1", "level5"]), ["level1", "level5"])  # уровни не подряд
        self.assertEqual(self.smooth(["level0", "level2", "level5+", "classes"]), ["level0", "level2", "level5", "level7", "classes"])
        self.assertEqual(self.smooth(["classes"]), ["classes"])
        self.assertEqual(self.smooth(["level3+", "level5+"]), ["level3", "level4", "level5", "level7"])  # действует нижний порог

    def test_level_zero_is_only_the_stroke_map(self) -> None:
        self.assertEqual(self.smooth(["level0+"]), ["level0", "level1", "level2", "level3", "level4", "level5", "level7"])
        with settings.overridden({"LADDER_LAYOUT_SMOOTH_START_MAPS": ["level0+"]}):
            # Карты без номера уровня (первичная, перекладки стенда) и вызов без имени — уровень 0, но не карта штрихов.
            self.assertFalse(MemoryMap.level_settings(0)["LADDER_LAYOUT_SMOOTH_START"])
            self.assertFalse(MemoryMap.level_settings(0, "primary")["LADDER_LAYOUT_SMOOTH_START"])
            self.assertFalse(MemoryMap.level_settings(0, "classes")["LADDER_LAYOUT_SMOOTH_START"])
            self.assertTrue(MemoryMap.level_settings(3)["LADDER_LAYOUT_SMOOTH_START"])  # по номеру уровня — и без имени

    def test_named_map_gets_the_common_radius_perplexity_and_placement(self) -> None:
        changes = {"LADDER_LAYOUT_SMOOTH_START_MAPS": ["level0", "level4+"], "LADDER_LAYOUT_SMOOTH_START_RADIUS": 0.05,
                   "LADDER_LAYOUT_SMOOTH_START_PERPLEXITY": 10, "LADDER_LAYOUT_SMOOTH_START_SNAP": "nearest"}
        with settings.overridden(changes):
            stroke, fourth, third = (MemoryMap.level_settings(level, name) for level, name in ((0, "level0"), (4, "level4"), (3, "level3")))
        self.assertEqual((stroke["LADDER_LAYOUT_SMOOTH_START_RADIUS"], stroke["LADDER_LAYOUT_SMOOTH_START_PERPLEXITY"],
                          stroke["LADDER_LAYOUT_SMOOTH_START_SNAP"]), (0.05, 10.0, "nearest"))
        self.assertEqual(stroke, fourth)  # действующие значения карты штрихов — те же, что у уровня 4
        self.assertIsNone(third["LADDER_LAYOUT_SMOOTH_START_RADIUS"])  # уровень 3 не в списке — от радиуса не зависит
        self.assertIsNone(stroke["LADDER_LAYOUT_SMOOTH_START_MAPS"])  # в ключ кеша идёт действие, а не весь список

    def test_cache_key_of_a_map_follows_its_own_state_only(self) -> None:
        with settings.overridden({"LADDER_LAYOUT_SMOOTH_START_MAPS": ["level4+"]}):
            before = {name: MemoryMap.level_settings(level, name) for level, name in self.MAPS}
        with settings.overridden({"LADDER_LAYOUT_SMOOTH_START_MAPS": ["level0", "level4", "level5+"]}):  # то же для уровней 1–7
            after = {name: MemoryMap.level_settings(level, name) for level, name in self.MAPS}
        self.assertNotEqual(before["level0"], after["level0"])  # карта штрихов стала с гладким стартом
        for name in ("level1", "level2", "level3", "level4", "level5", "level7", "classes"):
            self.assertEqual(before[name], after[name])  # остальные карты — те же действующие значения, тот же ключ

    def test_unknown_entry_is_an_error(self) -> None:
        for entry in ("level", "level2-4", "top", "4+", "Level4"):
            with self.subTest(entry=entry), settings.overridden({"LADDER_LAYOUT_SMOOTH_START_MAPS": [entry]}):
                with self.assertRaises(ValueError):
                    MemoryMap.level_settings(4, "level4")


class NamedMapsCycleTest(unittest.TestCase):
    """В самом прогоне цикла карта штрихов уровня 0 раскладывается с гладкого старта, когда названа в настройке."""

    def smooth_maps(self, folder: str, maps: list) -> tuple[list, object]:
        from unittest import mock

        from damp.cycle.ladder import MnistLadderRunner
        from damp.layout import smooth_start as module
        from tests.test_cache import cache_in

        sizes: list[int] = []
        original = module.smooth_cells

        def spy(bits, height, width, **options):  # noqa: ANN001, ANN003, ANN202
            sizes.append(int(np.asarray(bits).shape[0]))
            return original(bits, height, width, **options)

        changes = {"LADDER_SAVE_MAPS": False, "LADDER_LAYOUT_SMOOTH_START_MAPS": maps}
        with settings.overridden(changes), cache_in(os.path.join(folder, f"cache-{len(maps)}")), mock.patch.object(module, "smooth_cells", spy):
            runner = MnistLadderRunner(count=30, evaluate_limit=0, map_max_points=None, shifts=(),
                                       file_prefix=os.path.join(folder, f"ladder-{len(maps)}"))
            runner.run()
        return sizes, runner

    def test_level0_map_starts_smooth_only_when_named(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as folder:
            plain, first = self.smooth_maps(folder, ["level4+"])
            named, second = self.smooth_maps(folder, ["level0", "level4+"])
            stroke_points = next(item["points"] for item in second.map_pictures.maps if item["level"] == 0 and not item["top"])
            self.assertNotIn(stroke_points, plain)  # по умолчанию карта штрихов — со случайного старта
            self.assertEqual(named[0], stroke_points)  # названа — первой с гладкого старта раскладывается она
            self.assertEqual(len(named), len(plain) + 1)  # остальные уровни — как были: гладкий старт с уровня 4
            self.assertTrue(plain)  # с уровня 4 гладкий старт идёт и без карты штрихов
            self.assertEqual(first.map_pictures.maps[0]["points"], stroke_points)  # сама карта штрихов — тех же точек


if __name__ == "__main__":
    unittest.main()
