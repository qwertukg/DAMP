"""Карты уровней картинками (figures/map_pictures.py): те же точки и цвета, что цикл шлёт в Rerun; файл на каждый уровень
и карта верхних деталей; пишутся и без окна Rerun (RERUN=off), каждый прогон — в свою папку; большие карты рисуются мельче;
в конце прогона — коллаж всех карт с подписями и паспортом прогона."""
import os
import tempfile
import unittest
from pathlib import Path

from types import SimpleNamespace

import numpy as np

os.environ.setdefault("RERUN", "off")

from damp import settings  # noqa: E402
from damp.cycle.ladder_trace import LadderTopTrace  # noqa: E402
from damp.figures.map_pictures import MapPictures  # noqa: E402
from damp.figures.rerun_cycle import hue_colour  # noqa: E402
from damp.logging import LOGGER  # noqa: E402


class RenderTest(unittest.TestCase):
    def test_point_is_a_disc_of_its_colour_in_its_cell(self) -> None:
        cells = np.asarray([[0, 0], [1, 3], [2, 1]], dtype=np.int64)
        colours = np.asarray([[255, 0, 0], [0, 255, 0], [0, 0, 255]], dtype=np.uint8)
        cell = 7
        image = MapPictures.render(cells, colours, (3, 4), cell)
        self.assertEqual(image.shape, (3 * cell, 4 * cell, 3))
        self.assertEqual(image.dtype, np.uint8)
        for (row, column), colour in zip(cells, colours):
            centre = image[row * cell + cell // 2, column * cell + cell // 2]
            self.assertEqual(tuple(centre), tuple(colour))  # центр клетки — цвет точки
            corner = image[row * cell, column * cell]
            self.assertEqual(tuple(corner), MapPictures.BACKGROUND)  # угол клетки — вне кружка радиуса 0.45
        self.assertEqual(tuple(image[0 * cell + cell // 2, 2 * cell + cell // 2]), MapPictures.BACKGROUND)  # пустая клетка
        # Кружок радиуса 0.45 клетки: закрашена доля клетки около π · 0.45² ≈ 0.64.
        block = image[0:cell, 0:cell]
        share = float(np.mean(np.all(block == colours[0], axis=2)))
        self.assertAlmostEqual(share, np.pi * MapPictures.RADIUS ** 2, delta=0.12)

    def test_one_pixel_cell_keeps_every_point(self) -> None:
        cells = np.asarray([[0, 0], [4, 4]], dtype=np.int64)
        image = MapPictures.render(cells, np.asarray([[9, 9, 9], [7, 7, 7]], dtype=np.uint8), (5, 5), 1)
        self.assertEqual(image.shape, (5, 5, 3))
        self.assertEqual(tuple(image[0, 0]), (9, 9, 9))
        self.assertEqual(tuple(image[4, 4]), (7, 7, 7))

    def test_cell_shrinks_for_large_maps(self) -> None:
        with settings.overridden({"LADDER_MAP_PICTURE_CELL": 6, "LADDER_MAP_PICTURE_MAX_SIDE": 1200}):
            self.assertEqual(MapPictures.cell_size(100, 100), 6)
            self.assertEqual(MapPictures.cell_size(300, 250), 4)
            self.assertEqual(MapPictures.cell_size(5000, 5000), 1)

    def test_class_colours_are_those_of_rerun(self) -> None:
        step = float(settings.LADDER_CLASS_HUE_STEP)
        colours = MapPictures.class_colours(np.asarray([0, 3, 9, 3]))
        self.assertEqual([tuple(int(v) for v in c) for c in colours], [hue_colour(0), hue_colour(3 * step), hue_colour(9 * step), hue_colour(3 * step)])


class ObserverTest(unittest.TestCase):
    def setUp(self) -> None:
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        changes = settings.overridden({"LADDER_MAP_PICTURE_CELL": 5})
        changes.__enter__()
        self.addCleanup(changes.__exit__, None, None, None)

    def part(self, **extra: object) -> dict:
        return {"map_cells": np.asarray([[0, 1], [2, 2]], dtype=np.int64), "map_size": (3, 4),
                "map_labels": np.asarray([5, 7], dtype=np.int64), "energies": np.asarray([0.1, 0.9]), **extra}

    def test_level_map_and_top_map_are_written_without_rerun(self) -> None:
        from PIL import Image

        self.assertFalse(LOGGER.visuals_enabled())  # окна Rerun нет (RERUN=off) — картинки всё равно пишутся
        pictures = MapPictures(12, self.folder.name)
        pictures.part(2, "codes", {"keyhole_codes": None})  # другие части карту не пишут
        self.assertEqual(pictures.saved, [])
        pictures.part(2, "memory", self.part())
        pictures.part(3, "memory", self.part())
        trace = LadderTopTrace(level=3, picture=np.zeros(1, dtype=np.int64), y=np.zeros(1), x=np.zeros(1),
                               codes=np.zeros((1, 8), dtype=np.uint8), code_length=8,
                               map_cells=np.asarray([[1, 1]], dtype=np.int64), map_size=(2, 2), map_labels=np.asarray([4]))
        pictures.top(trace)
        names = [Path(path).name for path in pictures.saved]
        self.assertEqual(names, ["level2-map.png", "level3-map.png", "top-map.png"])
        folders = {Path(path).parent for path in pictures.saved}
        self.assertEqual(len(folders), 1)  # один прогон — одна папка
        folder = folders.pop()
        self.assertEqual(folder.parent, Path(self.folder.name))
        self.assertIn("-12-", folder.name)  # в имени папки — число обучающих цифр
        self.assertTrue(folder.name.endswith(Path(settings.CONFIG_PATH).stem))  # и имя файла настроек
        with Image.open(pictures.saved[0]) as image:
            self.assertEqual(image.size, (4 * 5, 3 * 5))
            pixels = np.asarray(image.convert("RGB"))
        step = float(settings.LADDER_CLASS_HUE_STEP)
        self.assertEqual(tuple(int(v) for v in pixels[0 * 5 + 2, 1 * 5 + 2]), hue_colour(5 * step))  # цвет — цифра, как в Rerun
        self.assertEqual(tuple(int(v) for v in pixels[2 * 5 + 2, 2 * 5 + 2]), hue_colour(7 * step))

    def test_top_without_map_writes_nothing(self) -> None:
        pictures = MapPictures(3, self.folder.name)
        pictures.top(LadderTopTrace(level=1, picture=np.zeros(1, dtype=np.int64), y=np.zeros(1), x=np.zeros(1),
                                    codes=np.zeros((1, 8), dtype=np.uint8), code_length=8))
        self.assertEqual(pictures.saved, [])
        self.assertEqual(list(Path(self.folder.name).iterdir()), [])  # папка прогона без картинок не создаётся

    def test_level0_map_is_coloured_by_stroke_angle(self) -> None:
        from PIL import Image

        from damp.figures.style import stick_hue

        pictures = MapPictures(3, self.folder.name)
        pictures.part(0, "memory", self.part(map_angle=np.asarray([10.0, 100.0])))
        with Image.open(pictures.saved[0]) as image:
            pixels = np.asarray(image.convert("RGB"))
        self.assertEqual(Path(pictures.saved[0]).name, "level0-map.png")
        self.assertEqual(tuple(int(v) for v in pixels[0 * 5 + 2, 1 * 5 + 2]), hue_colour(stick_hue(10.0)))
        self.assertEqual(tuple(int(v) for v in pixels[2 * 5 + 2, 2 * 5 + 2]), hue_colour(stick_hue(100.0)))

    def top_trace(self) -> LadderTopTrace:
        return LadderTopTrace(level=3, picture=np.zeros(1, dtype=np.int64), y=np.zeros(1), x=np.zeros(1),
                              codes=np.zeros((1, 8), dtype=np.uint8), code_length=8,
                              map_cells=np.asarray([[1, 1]], dtype=np.int64), map_size=(2, 2), map_labels=np.asarray([4]))

    def test_same_label_counts_neighbour_pairs_of_one_digit(self) -> None:
        # Клетки 2 × 3: [5 5 7] / [. 5 .] — пары соседей: (5,5) по горизонтали, (5,7) по горизонтали, (5,5) по вертикали.
        cells = np.asarray([[0, 0], [0, 1], [0, 2], [1, 1]], dtype=np.int64)
        self.assertAlmostEqual(MapPictures.same_label(cells, np.asarray([5, 5, 7, 5]), (2, 3)), 2.0 / 3.0)
        self.assertEqual(MapPictures.same_label(np.asarray([[0, 0]]), np.asarray([1]), (2, 2)), 0.0)  # соседей нет

    def test_collage_holds_every_map_with_captions_and_run_passport(self) -> None:
        from PIL import Image

        names = ["LAYOUT_RANDOM_SEED", "LADDER_LAYOUT_SMOOTH_START_SNAP", "LADDER_KEYHOLE_GROWTH"]
        with settings.overridden({"LADDER_MAP_COLLAGE_TILE": 200, "LADDER_MAP_COLLAGE_COLUMNS": 2, "LADDER_MAP_COLLAGE_SETTINGS": names}):
            pictures = MapPictures(12, self.folder.name)
            pictures.start(SimpleNamespace(ranges={"train": (0, 12), "test": (12, 20)}))
            pictures.part(0, "memory", self.part(map_angle=np.asarray([10.0, 100.0])))
            pictures.part(2, "memory", self.part())
            pictures.top(self.top_trace())
            reports = [SimpleNamespace(number=2, alone={1: 0.75, 5: 0.5})]
            pictures.finish(reports, {1: 0.6})
            title, parameters = pictures.passport()
            level0, level2, top = (pictures.captions(item, reports, {1: 0.6}) for item in pictures.maps)
        self.assertEqual([Path(path).name for path in pictures.saved], ["level0-map.png", "level2-map.png", "top-map.png", "collage.png"])
        # Паспорт: файл настроек, группы картинок, версия; значения настроек — как в файле настроек.
        self.assertIn(Path(settings.CONFIG_PATH).stem, title)
        self.assertIn("12 обучающих, 8 проверочных", title)
        self.assertIn("DAMP ", title)
        self.assertEqual(parameters, [f"LAYOUT_RANDOM_SEED = {settings.LAYOUT_RANDOM_SEED}",
                                      f'LADDER_LAYOUT_SMOOTH_START_SNAP = "{settings.LADDER_LAYOUT_SMOOTH_START_SNAP}"',
                                      f"LADDER_KEYHOLE_GROWTH = {settings.LADDER_KEYHOLE_GROWTH}"])
        # Подписи карт: уровень; точки, сетка, чем раскрашена; согласие соседей и узнавание.
        self.assertEqual(level0, ["Уровень 0", "точек 2 · сетка 3 × 4 · цвет — угол штриха", ""])
        self.assertEqual(level2, ["Уровень 2", "точек 2 · сетка 3 × 4 · цвет — цифра",
                                  "та же цифра у соседних клеток: 0.000 · узнавание по уровню: 75.0 %"])
        self.assertEqual(top, ["Карта верхних деталей (уровень 3)", "точек 1 · сетка 2 × 2 · цвет — цифра",
                               "та же цифра у соседних клеток: 0.000 · голосование верхних деталей: 60.0 %"])
        with Image.open(pictures.saved[-1]) as sheet:
            width, height = sheet.size
        gap = max(6, 200 // 26)
        self.assertEqual(width, 2 * 200 + 3 * gap)  # две карты в ряду
        self.assertGreater(height, 2 * 200)  # два ряда карт и шапка

    def test_run_without_maps_writes_no_collage(self) -> None:
        pictures = MapPictures(3, self.folder.name)
        pictures.finish([], None)
        self.assertEqual(pictures.saved, [])

    def test_unknown_setting_in_passport_is_an_error_at_once(self) -> None:
        with settings.overridden({"LADDER_MAP_COLLAGE_SETTINGS": ["LAYOUT_RANDOM_SEED", "NO_SUCH_SETTING"]}):
            with self.assertRaises(ValueError):
                MapPictures(3, self.folder.name)

    def test_each_run_gets_its_own_folder(self) -> None:
        first, second = MapPictures(3, self.folder.name), MapPictures(3, self.folder.name)
        first.part(1, "memory", self.part())
        second.part(1, "memory", self.part())  # в ту же секунду — папка с номером, прежняя картинка цела
        self.assertNotEqual(Path(first.saved[0]).parent, Path(second.saved[0]).parent)
        self.assertTrue(Path(first.saved[0]).exists() and Path(second.saved[0]).exists())


class CycleRunTest(unittest.TestCase):
    """Сам прогон цикла пишет карту каждого уровня и карту верхних деталей — без окна Rerun и при повторе из кеша."""

    TRAIN, TEST = 30, 20

    def run_cycle(self, folder: str) -> object:
        from damp.cycle.ladder import MnistLadderRunner

        runner = MnistLadderRunner(count=self.TRAIN, evaluate_limit=self.TEST, map_max_points=None, shifts=(),
                                   file_prefix=str(Path(folder) / "ladder"))
        runner.run()
        return runner

    def test_run_writes_a_map_per_level_also_from_cache(self) -> None:
        from tests.test_cache import cache_in

        with tempfile.TemporaryDirectory() as folder, settings.overridden({"LADDER_SAVE_MAPS": False}):
            with cache_in(str(Path(folder) / "cache")):
                first = self.run_cycle(folder)
                repeated = self.run_cycle(folder)  # всё из кеша шагов — картинки пишутся снова, в новую папку
            self.assertFalse(LOGGER.visuals_enabled())
            for runner in (first, repeated):
                pictures = runner.map_pictures
                self.assertIsNotNone(pictures)
                names = [Path(path).name for path in pictures.saved]
                levels = [report.number for report in runner.reports]
                self.assertTrue(levels)
                for number in levels:
                    self.assertIn(f"level{number}-map.png", names)
                self.assertIn("top-map.png", names)
                self.assertEqual(names[-1], "collage.png")  # коллаж — последним, когда все карты записаны
                self.assertEqual(len(names), len(set(names)))  # по одному файлу на карту
                # Согласие соседей в подписи коллажа — та же мерка, что в итоге уровня (LabelMapQuality).
                measured = {item["level"]: item["same_label"] for item in pictures.maps if not item["top"] and item["same_label"] is not None}
                for report in runner.reports:
                    if report.number in measured:
                        self.assertAlmostEqual(measured[report.number], report.same_label, places=12)
                self.assertTrue(all(Path(path).stat().st_size > 0 for path in pictures.saved))
                self.assertEqual(Path(pictures.saved[0]).parent.parent, Path(folder) / str(settings.LADDER_MAP_PICTURES_DIR))
            self.assertNotEqual(Path(first.map_pictures.saved[0]).parent, Path(repeated.map_pictures.saved[0]).parent)

    def test_switched_off_writes_nothing(self) -> None:
        from damp.cycle.ladder import MnistLadderRunner

        with tempfile.TemporaryDirectory() as folder, settings.overridden({"LADDER_SAVE_MAP_PICTURES": False}):
            runner = MnistLadderRunner(count=self.TRAIN, evaluate_limit=0, map_max_points=None, shifts=(),
                                       file_prefix=str(Path(folder) / "ladder"))
            self.assertIsNone(runner.map_pictures)


if __name__ == "__main__":
    unittest.main()
