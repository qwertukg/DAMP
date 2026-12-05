"""Размер окон цикла по кругам кодера кругов (замысел автора 2026-12-03; system/damp/cycle/circle_keyholes.py): окна
строятся как прежде (на элементе, по кластеру, §6.4), меняется только радиус — у уровня цикла n он равен радиусу круга
кодера уровня LADDER_KEYHOLE_CIRCLES_FROM − (n − 1), вдвое больше за уровень; без настройки — радиус по кластеру."""

from __future__ import annotations

import unittest

import numpy as np

from damp import settings
from damp.cycle.circle_keyholes import CircleKeyholePlan
from damp.cycle.keyholes import KeyholeBuilder

CHANGES = {"LADDER_LEVEL0": True, "LADDER_LEVEL0_ENCODER": "circles", "LADDER_KEYHOLE_CIRCLES_FROM": 4,
           "CIRCLE_EXTRA_LAYERS": 3, "CIRCLE_ATOM_STICK": None, "CIRCLE_ANGLE_DETECTORS": "halving",
           "CIRCLE_NEIGHBOURS": False, "CIRCLE_PLACE_OVERLAP": 1.0 / 3.0, "CIRCLE_ANGLE_OVERLAP": 1.0 / 3.0}


def elements(seed: int = 0):  # noqa: ANN201
    """Три картинки по 20 элементов: места и случайные коды из 64 бит (у соседей — похожие)."""
    rng = np.random.default_rng(seed)
    picture = np.repeat(np.arange(3), 20)
    y, x = rng.uniform(2, 21, picture.size), rng.uniform(2, 21, picture.size)
    codes = (rng.random((picture.size, 64)) < 0.2).astype(np.uint8)
    return picture, y, x, np.packbits(codes, axis=1), np.arange(picture.size), 64


class CircleKeyholeSizeTest(unittest.TestCase):
    def test_levels_go_from_start_up_to_zero(self) -> None:
        with settings.overridden(CHANGES):
            self.assertEqual(CircleKeyholePlan.levels(), 5)  # рост 2: круги уровней 4, 3, 2, 1, 0
            with settings.overridden({"LADDER_KEYHOLE_GROWTH": 2.0 ** 0.5}):
                self.assertEqual(CircleKeyholePlan.levels(), 9)
                radii = CircleKeyholePlan.radii()
                self.assertAlmostEqual(radii[-1], CircleKeyholePlan.radius(9))
                self.assertTrue(all(b > a for a, b in zip(radii, radii[1:])))

    def test_radius_doubles_per_level(self) -> None:
        with settings.overridden(CHANGES):
            radii = np.asarray([CircleKeyholePlan.radius(n) for n in range(1, 6)])
        self.assertTrue(np.allclose(radii[1:] / radii[:-1], 2.0))

    def test_windows_keep_their_places_only_radius_changes(self) -> None:
        data = elements()
        with settings.overridden({**CHANGES, "LADDER_KEYHOLE_CIRCLES_FROM": None}):
            free = KeyholeBuilder.fields(1.0, (0.3, 0.5), "level1", 1).build(*data)
        with settings.overridden(CHANGES):
            fixed = KeyholeBuilder.fields(1.0, (0.3, 0.5), "level1", 1).build(*data)
            radius = CircleKeyholePlan.radius(1)
        self.assertTrue(np.array_equal(free.pieces.centre, fixed.pieces.centre))  # окна там же
        self.assertTrue(np.allclose(fixed.radius, radius))  # радиус — круг кодера
        self.assertTrue(np.all(np.abs(fixed.pieces.offsets) <= 1.0))

    def test_off_without_the_setting(self) -> None:
        with settings.overridden({**CHANGES, "LADDER_KEYHOLE_CIRCLES_FROM": None}):
            self.assertIsNone(CircleKeyholePlan.levels())
            self.assertIsNone(CircleKeyholePlan.radius(1))


if __name__ == "__main__":
    unittest.main()
