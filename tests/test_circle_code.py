"""Кодер кругов уровня 0 (замысел автора 2026-12-03; system/damp/encoding/circle_code.py, stimuli/raw_midline.py,
stimuli/circle_atoms.py): середина линии голой картинки, слои кругов, угол круга — средний угол палок, код атома —
биты цепочки и соседей; атомы этапа 1 и коды уровня 0 считаются по одной картинке и совпадают местами."""

from __future__ import annotations

import math
import unittest

import numpy as np

from damp import settings
from damp.cycle.primary import StrokeLevel
from damp.encoding.circle_code import CircleAngleCoder, CircleLevelCodes
from damp.stimuli.circle_atoms import CircleAtomExtractor
from damp.stimuli.raw_midline import RawMidline


def picture() -> np.ndarray:
    """Четвёрка из трёх линий толщиной 3 пикселя с полутоновыми краями: две наклонные, перекладина и ножка."""
    image = np.zeros((28, 28), dtype=np.float64)
    rows, cols = np.mgrid[0:28, 0:28].astype(np.float64)

    def line(y0, x0, y1, x1, width=1.6):  # noqa: ANN001, ANN202
        dy, dx = y1 - y0, x1 - x0
        t = np.clip(((rows - y0) * dy + (cols - x0) * dx) / (dy * dy + dx * dx), 0.0, 1.0)
        d = np.hypot(rows - (y0 + t * dy), cols - (x0 + t * dx))
        return np.clip(width + 0.5 - d, 0.0, 1.0)

    for segment in ((6, 10, 15, 7), (15, 7, 15, 20), (5, 19, 24, 15)):
        image = np.maximum(image, line(*segment))
    return np.rint(image * 255.0).astype(np.uint8)


class RawMidlineTest(unittest.TestCase):
    """Середина линии: палки по линии, угол поперёк линии 0…180°."""

    def test_horizontal_bar_gives_sticks_across_at_90_degrees(self) -> None:
        image = np.zeros((28, 28), dtype=np.uint8)
        image[13:16, 5:23] = 255
        sticks = RawMidline(level=0.5, rounds=2).sticks(image)
        self.assertGreater(sticks.count, 10)
        self.assertTrue(np.allclose(sticks.angle, 90.0, atol=1e-6))
        self.assertTrue(np.allclose(sticks.y, 14.0, atol=0.01))

    def test_angles_are_axial(self) -> None:
        sticks = RawMidline(level=0.5, rounds=2).sticks(picture())
        self.assertTrue(np.all((sticks.angle >= 0.0) & (sticks.angle < 180.0)))

    def test_split_halves_sticks_along_the_same_segment(self) -> None:
        """Автор 2026-12-03: отрезки мельче — каждый делится на split равных частей с углом отрезка."""
        whole = RawMidline(level=0.5, rounds=2).sticks(picture())
        halves = RawMidline(level=0.5, rounds=2, split=2).sticks(picture())
        self.assertEqual(halves.count, 2 * whole.count)
        self.assertTrue(np.allclose(halves.length, np.repeat(whole.length / 2.0, 2)))
        self.assertTrue(np.array_equal(halves.angle, np.repeat(whole.angle, 2)))
        # Середина двух половин — середина отрезка.
        self.assertTrue(np.allclose((halves.y[0::2] + halves.y[1::2]) / 2.0, whole.y))
        self.assertTrue(np.allclose((halves.x[0::2] + halves.x[1::2]) / 2.0, whole.x))


class CircleLayersTest(unittest.TestCase):
    """Слои: до слоя, чей круг ещё накрывает пиксель, и ещё один; четыре ребёнка сходятся в центре родителя."""

    def setUp(self) -> None:
        with settings.overridden({"CIRCLE_EXTRA_LAYERS": 1, "CIRCLE_PLACE_OVERLAP": None, "CIRCLE_ANGLE_OVERLAP": None, "CIRCLE_ATOM_STICK": None}):
            self.coder = CircleAngleCoder.from_settings()

    def test_six_layers_on_28_pixels(self) -> None:
        radii = [layer.radius for layer in self.coder.layers]
        self.assertEqual(len(radii), 6)
        self.assertGreaterEqual(radii[-2], math.sqrt(2.0) / 2.0)
        self.assertLess(radii[-1], math.sqrt(2.0) / 2.0)
        self.assertAlmostEqual(radii[0], 14.0 * math.sqrt(2.0))

    def test_children_meet_in_parent_centre(self) -> None:
        for parent, child in zip(self.coder.layers[:-1], self.coder.layers[1:]):
            for j in range(child.grid):
                for i in range(child.grid):
                    centre = child.centres[j * child.grid + i]
                    above = parent.centres[(j // 2) * parent.grid + i // 2]
                    self.assertAlmostEqual(float(np.hypot(*(centre - above))), child.radius, places=9)

    def test_angle_detectors_per_circle(self) -> None:
        for step, bins in ((3.0, 60), (2.0, 90)):
            with settings.overridden({"CIRCLE_ANGLE_STEP": step, "CIRCLE_ANGLE_PERIOD": 180.0}):
                self.assertEqual(CircleAngleCoder.from_settings().bins, bins)


class CircleCodesTest(unittest.TestCase):
    """Код атома: цепочка и соседи, этап 1 и уровень 0 — одни и те же атомы."""

    def setUp(self) -> None:
        self.image = picture()
        self.coder = CircleAngleCoder.from_settings()

    def test_atom_codes_are_deterministic_and_dense_enough(self) -> None:
        first, second = self.coder.see(self.image), self.coder.see(self.image)
        self.assertGreater(first.count, 10)
        self.assertTrue(np.array_equal(first.packed, second.packed))
        ones = np.unpackbits(first.packed, axis=1, count=self.coder.code_length).sum(axis=1)
        per_chain = sum(self.coder.bits_of(k) for k in range(len(self.coder.layers)))
        self.assertTrue(np.all(ones <= 2 * 9 * per_chain))
        self.assertTrue(np.all(ones >= 2))

    def test_each_next_layer_sets_one_bit_more(self) -> None:
        with settings.overridden({"CIRCLE_LAYER_BITS_STEP": 1, "CIRCLE_EXTRA_LAYERS": 1}):
            coder = CircleAngleCoder.from_settings()
        self.assertEqual([coder.bits_of(k) for k in range(len(coder.layers))], [1, 2, 3, 4, 5, 6])
        for k in range(len(coder.layers)):
            self.assertEqual(coder.angle_bit[k].shape[-1], k + 1)
            self.assertEqual(coder.place_bit[k].shape[-1], k + 1)

    def test_neighbours_and_position_bits_add_bits(self) -> None:
        def mean_ones(**changes) -> float:  # noqa: ANN003
            with settings.overridden({**changes, "CIRCLE_PLACE_OVERLAP": None, "CIRCLE_ANGLE_OVERLAP": None, "CIRCLE_ATOM_STICK": None}):
                coder = CircleAngleCoder.from_settings()
            packed = coder.see(self.image).packed
            return float(np.unpackbits(packed, axis=1, count=coder.code_length).sum(axis=1).mean())

        alone = mean_ones(CIRCLE_NEIGHBOURS=False, CIRCLE_POSITION_BITS=False, CIRCLE_LAYER_BITS_STEP=0)
        with_place = mean_ones(CIRCLE_NEIGHBOURS=False, CIRCLE_POSITION_BITS=True, CIRCLE_LAYER_BITS_STEP=0)
        full = mean_ones(CIRCLE_NEIGHBOURS=True, CIRCLE_POSITION_BITS=True, CIRCLE_LAYER_BITS_STEP=0)
        self.assertLessEqual(alone, max(len(self.coder.layers), len(self.coder.angle_widths)))
        self.assertLess(alone, with_place)
        self.assertLess(with_place, full)

    def test_stimulus_code_is_the_chain_of_its_point(self) -> None:
        with settings.overridden({"CIRCLE_NEIGHBOURS": False, "CIRCLE_LAYER_BITS_STEP": 1, "CIRCLE_ANGLE_STEP": 3.0,
                                  "CIRCLE_EXTRA_LAYERS": 1, "CIRCLE_ANGLE_DETECTORS": "flat", "CIRCLE_PLACE_OVERLAP": None, "CIRCLE_ANGLE_OVERLAP": None, "CIRCLE_ATOM_STICK": None}):
            coder = CircleAngleCoder.from_settings()
        bits = coder.stimulus_bits(45.0, 10.0, 15.0)
        self.assertLessEqual(len(bits), 2 * sum(coder.bits_of(k) for k in range(len(coder.layers))))
        self.assertTrue(np.array_equal(bits, coder.stimulus_bits(46.5, 10.2, 15.1)))  # тот же участок угла и клетка
        self.assertFalse(np.array_equal(bits, coder.stimulus_bits(48.0, 10.0, 15.0)))  # соседний участок угла

    def test_stage_one_atoms_match_level_zero_codes(self) -> None:
        rows = np.asarray(CircleAtomExtractor(self.coder).extract(self.image.astype(np.float32) / np.float32(255.0), 4, True)[4])
        codes = CircleLevelCodes.of_pixels(self.image, rows[:, 2], rows[:, 1])
        self.assertTrue(np.array_equal(codes.packed, self.coder.see(self.image).packed))
        self.assertEqual(codes.code_length, self.coder.code_length)
        self.assertTrue(np.all((rows[:, 0] >= 0.0) & (rows[:, 0] < 180.0)))

    def test_wrong_places_are_refused(self) -> None:
        rows = np.asarray(CircleAtomExtractor(self.coder).extract(self.image, 4, True)[4])
        with self.assertRaises(ValueError):
            CircleLevelCodes.of_pixels(self.image, rows[:, 2] + 1.0, rows[:, 1])

    def test_codes_of_many_pictures_keep_atom_order(self) -> None:
        extractor = CircleAtomExtractor(self.coder)
        images = np.stack([self.image, np.flipud(self.image)])
        parts = [np.asarray(extractor.extract(image, 0, True)[0]) for image in images]
        picture_of = np.concatenate([np.full(len(part), k) for k, part in enumerate(parts)])
        rows = np.concatenate(parts)
        codes = CircleLevelCodes.of_images(images, picture_of, rows[:, 2], rows[:, 1])
        expected = np.concatenate([self.coder.see(image).packed for image in images])
        self.assertTrue(np.array_equal(codes.packed, expected))


class HalvingAngleTest(unittest.TestCase):
    """Детекторы угла "halving": только на круге нижнего уровня, слои делятся на 2 (180° … 2.8°), по 1 биту; бит
    позиции — по одному на уровень кругов; у близких углов общие широкие детекторы (дальний порядок)."""

    def setUp(self) -> None:
        with settings.overridden({"CIRCLE_ANGLE_DETECTORS": "halving", "CIRCLE_ANGLE_STEP": 3.0, "CIRCLE_ANGLE_PERIOD": 180.0,
                                  "CIRCLE_LAYER_BITS_STEP": 0, "CIRCLE_NEIGHBOURS": False, "CIRCLE_EXTRA_LAYERS": 2,
                                  "CIRCLE_PLACE_OVERLAP": None, "CIRCLE_ANGLE_OVERLAP": None, "CIRCLE_ATOM_STICK": None}):
            self.coder = CircleAngleCoder.from_settings()

    def test_angle_layers_halve_down_to_the_atom(self) -> None:
        self.assertEqual(self.coder.angle_widths, (180.0, 90.0, 45.0, 22.5, 11.25, 5.625, 2.8125))

    def test_seven_angle_bits_and_one_place_bit_per_level(self) -> None:
        bits = self.coder.stimulus_bits(30.0, 13.0, 13.0)
        self.assertLessEqual(len(bits), len(self.coder.angle_widths) + len(self.coder.layers))
        upper = self.coder.angle_bits(0, np.asarray([0]), np.asarray([30.0]))
        self.assertEqual(upper.shape, (1, 0))  # у высших уровней угла нет

    def test_plus_one_bit_per_angle_layer_and_circle_level(self) -> None:
        with settings.overridden({"CIRCLE_ANGLE_DETECTORS": "halving", "CIRCLE_ANGLE_STEP": 3.0, "CIRCLE_ANGLE_PERIOD": 180.0,
                                  "CIRCLE_LAYER_BITS_STEP": 1, "CIRCLE_NEIGHBOURS": False, "CIRCLE_EXTRA_LAYERS": 2,
                                  "CIRCLE_PLACE_OVERLAP": None, "CIRCLE_ANGLE_OVERLAP": None, "CIRCLE_ATOM_STICK": None}):
            coder = CircleAngleCoder.from_settings()
        self.assertEqual([table.shape[1] for table in coder.halving_bit], [1, 2, 3, 4, 5, 6, 7])
        self.assertEqual([table.shape[1] for table in coder.place_bit], [1, 2, 3, 4, 5, 6, 7])
        level = len(coder.layers) - 1
        self.assertEqual(coder.angle_bits(level, np.asarray([5]), np.asarray([77.0])).shape, (1, 28))
        self.assertLessEqual(len(coder.stimulus_bits(77.0, 9.0, 21.0)), 56)

    def test_same_angle_in_other_place_has_the_same_angle_bits(self) -> None:
        bottom = self.coder.layers[-1]
        level = len(self.coder.layers) - 1
        here = self.coder.angle_bits(level, np.asarray([0]), np.asarray([37.0]))
        there = self.coder.angle_bits(level, np.asarray([bottom.grid**2 - 1]), np.asarray([37.0]))
        self.assertTrue(np.array_equal(here, there))

    def test_similarity_falls_with_angle_difference(self) -> None:
        def cos(a: np.ndarray, b: np.ndarray) -> float:
            a, b = set(a.tolist()), set(b.tolist())
            return len(a & b) / math.sqrt(len(a) * len(b))

        mean = {d: np.mean([cos(self.coder.stimulus_bits(a, 13, 13), self.coder.stimulus_bits(a + d, 13, 13))
                            for a in np.arange(0.0, 180.0, 1.0)]) for d in (3, 12, 45, 90)}
        self.assertGreater(mean[3], mean[12])
        self.assertGreater(mean[12], mean[45])
        self.assertGreater(mean[45], mean[90])


class OverlapTest(unittest.TestCase):
    """Перекрытие 1/3 (автор 2026-12-03): ширина детектора = шаг / (1 − 1/3) у кругов и у детекторов угла; бит позиции
    дают все круги уровня, в которые попала точка; угол у границы зажигает два детектора слоя."""

    def setUp(self) -> None:
        with settings.overridden({"CIRCLE_ANGLE_DETECTORS": "halving", "CIRCLE_ANGLE_STEP": 3.0, "CIRCLE_ANGLE_PERIOD": 180.0,
                                  "CIRCLE_LAYER_BITS_STEP": 0, "CIRCLE_NEIGHBOURS": False, "CIRCLE_EXTRA_LAYERS": 2,
                                  "CIRCLE_PLACE_OVERLAP": 1.0 / 3.0, "CIRCLE_ANGLE_OVERLAP": 1.0 / 3.0}):
            self.coder = CircleAngleCoder.from_settings()
        self.level = len(self.coder.layers) - 1

    def fired(self, angle: float, layer: int) -> set[int]:
        """Номера сработавших детекторов слоя угла layer (по их битам)."""
        bits = set(self.coder.angle_bits(self.level, np.asarray([0]), np.asarray([angle]))[0].tolist()) - {-1}
        table = self.coder.halving_bit[layer]
        return {d for d in range(table.shape[0]) if set(table[d].tolist()) <= bits}

    def test_circle_diameter_is_cell_over_two_thirds(self) -> None:
        for layer in self.coder.layers:
            self.assertAlmostEqual(2.0 * layer.radius, (28.0 / layer.grid) * 1.5)

    def test_angle_at_a_border_fires_two_detectors(self) -> None:
        self.assertEqual(self.fired(90.0, 1), {0, 1})  # шаг 90°, ширина 135°: 90° — граница
        self.assertEqual(self.fired(45.0, 1), {0})
        self.assertEqual(self.fired(0.5, 1), {0, 1})  # по кругу угла: 0.5° рядом с 180°

    def test_point_in_overlap_lights_two_circles(self) -> None:
        cell = 28.0 / self.coder.layers[2].grid  # 7 пикселей
        border = [[10.0, -0.5 + cell]]  # на границе двух клеток по x
        circles = {int(c) for _, found in self.coder.covering(2, np.asarray(border)) for c in found}
        self.assertEqual(len(circles), 2)

    def test_close_angles_across_a_border_keep_most_bits(self) -> None:
        a, b = set(self.coder.stimulus_bits(89.9, 13, 13).tolist()), set(self.coder.stimulus_bits(90.1, 13, 13).tolist())
        far = set(self.coder.stimulus_bits(0.0, 13, 13).tolist())
        self.assertGreater(len(a & b), len(a & far))


class StickDepthTest(unittest.TestCase):
    """Глубина по палке (автор 2026-12-03): атом — последний уровень, чей круг вмещает палку 1 пикс; круг видит палку
    по её середине; биты позиции атома — все круги, в которые попали середины его палок; ни одна палка не теряется."""

    def setUp(self) -> None:
        with settings.overridden({"CIRCLE_ANGLE_DETECTORS": "halving", "CIRCLE_ANGLE_STEP": 3.0, "CIRCLE_ANGLE_PERIOD": 180.0,
                                  "CIRCLE_LAYER_BITS_STEP": 1, "CIRCLE_NEIGHBOURS": False, "CIRCLE_ATOM_STICK": 1.0,
                                  "CIRCLE_PLACE_OVERLAP": 1.0 / 3.0, "CIRCLE_ANGLE_OVERLAP": 1.0 / 3.0}):
            self.coder = CircleAngleCoder.from_settings()

    def test_atom_is_the_last_level_that_holds_a_stick(self) -> None:
        bottom = self.coder.layers[-1]
        self.assertEqual(len(self.coder.layers), 6)
        self.assertGreaterEqual(2.0 * bottom.radius, 1.0)
        self.assertLess(2.0 * self.coder.radius_of(28.0 / (2 * bottom.grid)), 1.0)

    def test_every_stick_belongs_to_some_atom(self) -> None:
        sight = self.coder.see(picture())
        held = self.coder.holds(len(self.coder.layers) - 1, sight.sticks)
        alive = sight.atom_cells[:, 0] * self.coder.layers[-1].grid + sight.atom_cells[:, 1]
        self.assertTrue(held[alive].any(axis=0).all())

    def test_atom_place_bits_come_from_circles_of_its_sticks(self) -> None:
        image = picture()
        sight = self.coder.see(image)
        bits = np.unpackbits(sight.packed, axis=1, count=self.coder.code_length)
        top = set(self.coder.place_bit[0][0].tolist())  # круг уровня 0 видит все палки
        for row in bits:
            self.assertTrue(top <= set(np.flatnonzero(row).tolist()))


class AtomNearestTest(unittest.TestCase):
    """Палка — одному атому (автор 2026-12-03, CIRCLE_ATOM_NEAREST): круг нижнего уровня с ближайшим центром."""

    def test_each_stick_in_exactly_one_atom(self) -> None:
        for nearest in (True, False):
            with settings.overridden({"CIRCLE_ATOM_NEAREST": nearest, "CIRCLE_ANGLE_DETECTORS": "halving",
                                      "CIRCLE_NEIGHBOURS": False, "CIRCLE_PLACE_OVERLAP": 1.0 / 3.0}):
                coder = CircleAngleCoder.from_settings()
            sight = coder.see(picture())
            per_stick = coder.holds(len(coder.layers) - 1, sight.sticks).sum(axis=0)
            if nearest:
                self.assertTrue(np.all(per_stick == 1))
                self.assertLessEqual(sight.count, sight.sticks.count)
            else:
                self.assertGreater(per_stick.max(), 1)  # с перекрытием середина палки бывает в нескольких кругах


class PlaceSkipTest(unittest.TestCase):
    """Автор 2026-12-03: «угол берём для самых-самых низких (красных), а позицию начинаем брать не с 6, а с 5» —
    CIRCLE_PLACE_SKIP_LOWEST = 1: нижний уровень (атомы) даёт только угол, биты позиции — уровни 0…5."""

    @staticmethod
    def coder(skip: int) -> CircleAngleCoder:
        with settings.overridden({"CIRCLE_ANGLE_DETECTORS": "halving", "CIRCLE_ANGLE_STEP": 3.0, "CIRCLE_ANGLE_PERIOD": 180.0,
                                  "CIRCLE_LAYER_BITS_STEP": 1, "CIRCLE_NEIGHBOURS": False, "CIRCLE_EXTRA_LAYERS": 2,
                                  "CIRCLE_ATOM_STICK": None, "CIRCLE_PLACE_OVERLAP": 1.0 / 3.0, "CIRCLE_ANGLE_OVERLAP": 1.0 / 3.0,
                                  "CIRCLE_PLACE_SKIP_LOWEST": skip}):
            return CircleAngleCoder.from_settings()

    def test_bottom_level_gives_angle_but_no_place_bits(self) -> None:
        every, without = self.coder(0), self.coder(1)
        self.assertEqual(len(without.layers), 7)
        self.assertEqual(without.place_levels, 6)
        depth = len(without.layers) - 1
        point = np.asarray([[15.0, 10.0]])
        bottom = {int(b) for _, circle in without.covering(depth, point) for b in without.place_bit[depth][circle].reshape(-1)}
        angle = set(without.angle_bits(depth, np.asarray([0]), np.asarray([45.0]))[0].tolist()) - {-1}
        full, cut = set(every.stimulus_bits(45.0, 10.0, 15.0).tolist()), set(without.stimulus_bits(45.0, 10.0, 15.0).tolist())
        self.assertTrue(cut <= full)
        self.assertTrue(full - cut <= bottom)  # убраны только биты позиции нижнего уровня
        self.assertTrue(angle <= cut)  # угол остаётся
        upper = {int(b) for k in range(depth) for _, circle in without.covering(k, point) for b in without.place_bit[k][circle].reshape(-1)}
        self.assertTrue(upper <= cut)  # уровни 0…5 — на месте

    def test_atom_codes_drop_only_bottom_place_bits(self) -> None:
        every, without = self.coder(0), self.coder(1)
        full = np.unpackbits(every.see(picture()).packed, axis=1, count=every.code_length)
        cut = np.unpackbits(without.see(picture()).packed, axis=1, count=without.code_length)
        self.assertEqual(full.shape, cut.shape)
        self.assertTrue(np.all(cut <= full))
        self.assertLess(int(cut.sum()), int(full.sum()))

    def test_skip_must_leave_a_level(self) -> None:
        with self.assertRaises(ValueError):
            self.coder(7)


class EncoderKindTest(unittest.TestCase):
    def test_only_known_encoders(self) -> None:
        for kind in ("keyhole", "circles"):
            with settings.overridden({"LADDER_LEVEL0_ENCODER": kind}):
                self.assertEqual(StrokeLevel.encoder_kind(), kind)
        with settings.overridden({"LADDER_LEVEL0_ENCODER": "sobel"}):
            with self.assertRaises(ValueError):
                StrokeLevel.encoder_kind()


if __name__ == "__main__":
    unittest.main()
