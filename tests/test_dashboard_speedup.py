"""Быстрые пути рисунка дашборда (0.13.11) дают те же числа, что прямой счёт: радиусы окон без пересоздания кодера
кругов, голоса памяти без сортировки пар, сводка зажжённых точек на устройстве (LitSummary) вместо пар, энергия
активации без добивки строк, постройка памяти видеокарты (поля детекторов, биты кодов)."""

from __future__ import annotations

import ast
import inspect
import math
import os
import sys
import unittest

os.environ.setdefault("RERUN", "off")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "system"))

import numpy as np  # noqa: E402

from damp import settings  # noqa: E402
from damp.activation import Detector  # noqa: E402
from damp.activation.hierarchy_detection import HierarchyDetection, LitSummary  # noqa: E402
from damp.cycle.circle_keyholes import CircleKeyholePlan  # noqa: E402
from damp.decode.memory_votes import MemoryVotes  # noqa: E402
from damp.encoding.bitarray import BitArray  # noqa: E402
from damp.encoding.circle_code import CircleAngleCoder  # noqa: E402

CIRCLES = {"LADDER_LEVEL0": True, "LADDER_LEVEL0_ENCODER": "circles", "LADDER_KEYHOLE_CIRCLES_FROM": 4,
           "CIRCLE_EXTRA_LAYERS": 3, "CIRCLE_ATOM_STICK": None, "CIRCLE_ANGLE_DETECTORS": "halving",
           "CIRCLE_NEIGHBOURS": False, "CIRCLE_PLACE_OVERLAP": 1.0 / 3.0, "CIRCLE_ANGLE_OVERLAP": 1.0 / 3.0}


class CircleRadiiOnceTest(unittest.TestCase):
    """Радиусы окон по кругам кодера: кодер строится один раз на набор настроек, числа — те же, что у нового кодера."""

    @staticmethod
    def _direct() -> tuple[float, ...]:
        """Радиусы окон прямым счётом: кодер кругов строится заново (как до 0.13.11)."""
        coder = CircleAngleCoder.from_settings()
        scale = float(settings.MNIST_SOBEL_UPSCALE) if settings.MNIST_SOBEL_UPSCALE_ENABLED else 1.0
        cell = [float(layer.radius) * scale / float(settings.MNIST_PATCH_SIZE) for layer in coder.layers]
        first, whole, growth = cell[int(settings.LADDER_KEYHOLE_CIRCLES_FROM)], cell[0], float(settings.LADDER_KEYHOLE_GROWTH)
        count = max(1, int(math.ceil(math.log(whole / first) / math.log(growth) - 1e-9))) if whole > first else 0
        return tuple(min(first * growth**k, whole) for k in range(count)) + (whole,)

    def test_radii_equal_the_direct_ones_and_follow_the_settings(self) -> None:
        seen = []
        for overlap, growth in ((1.0 / 3.0, 2.0), (0.5, 2.0), (1.0 / 3.0, 1.7), (None, 2.0)):
            changes = {**CIRCLES, "CIRCLE_PLACE_OVERLAP": overlap, "CIRCLE_ANGLE_OVERLAP": None if overlap is None else 1.0 / 3.0,
                       "CIRCLE_ANGLE_DETECTORS": "flat" if overlap is None else "halving", "LADDER_KEYHOLE_GROWTH": growth}
            with settings.overridden(changes):
                found, direct = CircleKeyholePlan.radii(), self._direct()
                self.assertEqual(len(found), len(direct), f"перекрытие {overlap}, рост {growth}")
                for a, b in zip(found, direct):
                    self.assertEqual(a, b)  # те же числа до бита: тот же layer.radius того же кодера
                self.assertEqual(CircleKeyholePlan.radius(1), direct[0])
                seen.append(found)
        self.assertEqual(len(set(seen)), 4)  # настройки меняются — радиусы пересчитываются, старые не возвращаются

    def test_coder_is_built_once_per_settings(self) -> None:
        built = []
        original = CircleAngleCoder.from_settings.__func__

        def counted(cls):  # noqa: ANN001, ANN202
            built.append(1)
            return original(cls)

        CircleAngleCoder.from_settings = classmethod(counted)
        try:
            with settings.overridden({**CIRCLES, "CIRCLE_RANDOM_SEED": 20261208}):  # набор настроек, которого ещё не было
                for number in range(1, 4):
                    for _ in range(10):
                        CircleKeyholePlan.radius(number)
                    CircleKeyholePlan.levels()
        finally:
            CircleAngleCoder.from_settings = classmethod(original)
        self.assertEqual(len(built), 1)

    def test_every_coder_setting_is_in_the_key(self) -> None:
        """Радиусы помнятся по значениям настроек кодера: список CODER_SETTINGS — ровно то, что читает from_settings."""
        source = inspect.getsource(CircleAngleCoder.from_settings.__func__)
        tree = ast.parse("class _:\n" + source if source.startswith("    ") else source)
        read = {node.attr for node in ast.walk(tree)
                if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "settings"}
        self.assertEqual(read, set(CircleKeyholePlan.CODER_SETTINGS))


class MemoryVotesWithoutSortingTest(unittest.TestCase):
    """Голоса уровня без сортировки пар и по сильнейшей точке кусочка — те же, что по всем парам с сортировкой."""

    @staticmethod
    def _sorted_way(memory: MemoryVotes, number: int, keyholes: int, keyhole, point, value) -> tuple:  # noqa: ANN001
        """Прямой счёт (как до 0.13.11): максимум по окну и сортировка всех пар."""
        labels = memory.labels[number - 1]
        keyhole, point = np.asarray(keyhole, dtype=np.int64), np.asarray(point, dtype=np.int64)
        value = np.asarray(value, dtype=np.float64)
        best = np.zeros(keyholes, dtype=np.float64)
        votes = np.zeros(memory.classes, dtype=np.float64)
        voted = 0
        if keyhole.size:
            np.maximum.at(best, keyhole, value)
            order = np.lexsort((point, -value, keyhole))
            first = np.flatnonzero(np.r_[True, keyhole[order][1:] != keyhole[order][:-1]])
            np.add.at(votes, labels[point[order][first]], 1.0)
            voted = int(first.shape[0])
            votes /= float(voted)
        return votes, float(best.mean()) if keyholes else 0.0, voted

    def test_fast_votes_equal_the_sorted_ones(self) -> None:
        rng = np.random.default_rng(3)
        points, keyholes = 400, 37
        memory = MemoryVotes([rng.integers(0, 10, points)], [rng.integers(0, 50, points)], 10)
        for round_number in range(20):
            table = np.where(rng.random((keyholes, points)) < 0.15, rng.integers(1, 6, (keyholes, points)) / 8.0, 0.0).astype(np.float32)
            table[rng.integers(0, keyholes, 5)] = 0.0  # окна без единой зажжённой точки
            keyhole, point = np.nonzero(table)  # пары по окнам подряд, внутри окна — по номеру точки; активации с ничьими
            value = table[keyhole, point]
            expected = self._sorted_way(memory, 1, keyholes, keyhole, point, value)
            found = memory.level(1, keyholes, keyhole, point, value)
            np.testing.assert_array_equal(found.votes, expected[0], f"круг {round_number}")
            self.assertEqual((found.knowledge, found.voted), expected[1:])
            # По сильнейшей точке окна (её даёт сводка LitSummary: при равных активациях — точка с меньшим номером).
            best_point, best_value = np.zeros(keyholes, dtype=np.int64), np.zeros(keyholes, dtype=np.float32)
            for row in range(keyholes):
                if table[row].max() > 0:
                    best_point[row], best_value[row] = int(np.argmax(table[row])), table[row].max()
            of_best = memory.level_of_best(1, keyholes, best_point, best_value)
            np.testing.assert_array_equal(of_best.votes, expected[0])
            self.assertEqual((of_best.knowledge, of_best.voted, of_best.keyholes), (expected[1], expected[2], keyholes))
            # Пары не по окнам подряд — прежний путь с сортировкой: тот же ответ.
            mixed = rng.permutation(keyhole.shape[0])
            shuffled = memory.level(1, keyholes, keyhole[mixed], point[mixed], value[mixed])
            np.testing.assert_array_equal(shuffled.votes, expected[0])
            self.assertEqual((shuffled.knowledge, shuffled.voted), expected[1:])

    def test_own_picture_and_empty_level(self) -> None:
        memory = MemoryVotes([np.array([8, 8, 2, 5])], [np.array([10, 11, 12, 13])], 10)
        keyhole, point, value = np.array([0, 0, 1, 1]), np.array([0, 2, 1, 3]), np.array([0.9, 0.9, 0.5, 0.7], dtype=np.float32)
        expected = self._sorted_way(memory, 1, 3, keyhole[1:], point[1:], value[1:])  # без точки картинки 10
        found = memory.level(1, 3, keyhole, point, value, without_picture=10)
        np.testing.assert_array_equal(found.votes, expected[0])
        self.assertEqual((found.knowledge, found.voted), expected[1:])
        empty = memory.level(1, 3, np.zeros(0, int), np.zeros(0, int), np.zeros(0, np.float32))
        self.assertEqual((empty.voted, empty.knowledge, float(empty.votes.sum())), (0, 0.0, 0.0))
        silent = memory.level_of_best(1, 3, np.zeros(3, int), np.zeros(3, np.float32))
        self.assertEqual((silent.voted, silent.knowledge, float(silent.votes.sum())), (0, 0.0, 0.0))


class LitSummaryTest(unittest.TestCase):
    """Сводка зажжённых точек на устройстве — те же числа, что разбор пар (окно, точка, активация)."""

    @staticmethod
    def _reference(rows, points, values, codes: int, count: int, top: int) -> dict:  # noqa: ANN001
        """Сводка прямым счётом по парам — как её собирал сервер дашборда до 0.13.11."""
        value = np.zeros(count, dtype=np.float32)
        np.maximum.at(value, points, values)
        order = np.lexsort((points, -values, rows))  # по окну, внутри — сильнейшие первыми, при равных — меньший номер
        top_point, top_value = np.zeros((codes, top), dtype=np.int64), np.zeros((codes, top), dtype=np.float32)
        last = np.full(codes, -1, dtype=np.int64)
        for row in range(codes):
            mine = order[rows[order] == row]
            top_point[row, : min(top, mine.shape[0])] = points[mine][:top]
            top_value[row, : min(top, mine.shape[0])] = values[mine][:top]
            if mine.shape[0]:
                last[row] = int(points[mine][values[mine] == values[mine][0]].max())
        return {"point_value": value, "point_count": np.bincount(points, minlength=count),
                "row_count": np.bincount(rows, minlength=codes), "top_point": top_point, "top_value": top_value, "last_best": last}

    def _compare(self, summary: LitSummary, rows, points, values, codes: int, count: int, top: int, note: str) -> None:  # noqa: ANN001
        expected = self._reference(rows, points, values, codes, count, top)
        for name in ("point_value", "point_count", "row_count", "last_best"):
            np.testing.assert_array_equal(getattr(summary, name), expected[name], f"{note}: {name}")
        np.testing.assert_array_equal(summary.top_value, expected["top_value"], f"{note}: top_value")
        shown = expected["top_value"] > 0
        np.testing.assert_array_equal(summary.top_point[shown], expected["top_point"][shown], f"{note}: top_point")
        for found, wanted in zip(summary.pairs(), (rows, points, values)):
            np.testing.assert_array_equal(found, wanted, f"{note}: пары")
        for point in np.unique(points)[:: max(1, np.unique(points).shape[0] // 7)]:
            chosen = np.flatnonzero(points == point)
            order = np.argsort(-values[chosen], kind="stable")
            keyholes, levels = summary.of_point(int(point))
            np.testing.assert_array_equal(keyholes, rows[chosen][order], f"{note}: окна точки {point}")
            np.testing.assert_array_equal(levels, values[chosen][order])
        self.assertEqual(summary.of_point(count + 5)[0].shape[0], 0)

    def test_summary_of_a_table_with_ties(self) -> None:
        import torch

        rng = np.random.default_rng(11)
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            for codes, count, top in ((1, 9, 4), (7, 300, 5), (40, 1500, 40), (3, 6, 10)):
                table = np.where(rng.random((codes, count)) < 0.3, rng.integers(1, 5, (codes, count)) / 4.0, 0.0).astype(np.float32)
                if codes > 2:
                    table[1] = 0.0  # окно без единой зажжённой точки
                rows, points = np.nonzero(table)
                values = table[rows, points]
                note = f"{device}, {codes} × {count}, top {top}"
                keep = max(1, min(top, count))
                summary = LitSummary.of(torch, torch.as_tensor(table, device=device), top)
                self.assertEqual(summary.top_value.shape, (codes, keep))
                self._compare(summary, rows, points, values, codes, count, keep, note)
                # Таблица не float32 — путь устойчивой сортировки строк: тот же ответ.
                slow = LitSummary.of(torch, torch.as_tensor(table.astype(np.float64), device=device), top)
                for name in ("point_count", "row_count", "last_best", "top_point"):
                    np.testing.assert_array_equal(getattr(slow, name), getattr(summary, name), f"{note}: сортировка, {name}")
                np.testing.assert_array_equal(slow.top_value, summary.top_value)

    def test_detection_with_summary_equals_detection_with_pairs(self) -> None:
        """active_with_summary — те же срабатывания и те же зажжённые точки, что active_with_lit; энергия активации без
        добивки строк сверена с добивкой (на видеокарте и на процессоре), память видеокарты — те же биты и поля."""
        import torch

        from damp.layout.damp_layout import Layout
        from tests.test_layout_int8_codes import _LAYOUT_PARAMS, _table

        layout = Layout(_table(), **_LAYOUT_PARAMS)
        points, side = 501, int(layout.width)
        rng = np.random.default_rng(7)
        bit = BitArray.from_indices(16, [0])
        detectors = [
            Detector(center=(float(rng.uniform(2, side - 2)), float(rng.uniform(2, side - 2))), radius=float(rng.uniform(2.0, 5.0)),
                     lambda_threshold=(0.3, 0.5)[number % 2], energy=float(rng.uniform(1.0, 4.0)), points_count=8, output_code=bit)
            for number in range(24)
        ]
        energies = [1.0 if point % 7 else 0.05 for point in range(points)]
        common = dict(similarity="cosine", lambda_threshold=0.3, eta=None, energy_threshold=0.12, detector_threshold=0.2,
                      activate_best=True, local_energy_threshold=0.2, local_energy_radius=3.0)
        bits = np.asarray(layout.code_table.bits(), dtype=np.uint8)
        kinds = [{"use_gpu": False}] + ([{}, {"int8_codes": True}] if torch.cuda.is_available() else [])
        for kind in kinds:
            detection = HierarchyDetection(layout, detectors, energies, **common, **kind)
            self.assertIsNone(detection._unpadded_local)
            fired = 0
            for count in (1, 5, 17, 60, 200):
                codes = bits[rng.integers(0, points, size=count)].copy()
                flips = rng.integers(0, codes.shape[1], size=(count, 3))
                codes[np.arange(count)[:, None], flips] ^= 1
                packed = np.packbits(codes, axis=1)
                rows, columns, levels, lit_rows, lit_points, lit_values = detection.active_with_lit(packed)
                found_rows, found_columns, found_levels, summary = detection.active_with_summary(packed, 12)
                note = f"{kind}, кодов {count}"
                np.testing.assert_array_equal(found_rows, rows, note)
                np.testing.assert_array_equal(found_columns, columns, note)
                np.testing.assert_array_equal(found_levels, levels, note)
                self._compare(summary, lit_rows, lit_points, lit_values, count, points, 12, note)
                fired += int(rows.size)
            self.assertGreater(fired, 0)
            self.assertTrue(detection._unpadded_local)  # первый вызов сверил счёт без добивки с добивкой до ROWS
            with self.assertRaises(ValueError):
                detection.active_with_summary(np.zeros((0, packed.shape[1]), dtype=np.uint8), 12)
            # Память видеокарты: биты кодов, распакованные на устройстве, и поля детекторов строками.
            table = np.ascontiguousarray(layout.code_table.packed)
            np.testing.assert_array_equal(detection._bits(table, unpack_on_device=True).cpu().numpy(),
                                          np.unpackbits(table, axis=1, count=detection._length))
            cells = layout.cells_array().astype(np.float64)
            centre = np.asarray([d.center for d in detection.detectors], dtype=np.float64)
            radius = np.asarray([d.radius for d in detection.detectors], dtype=np.float64)
            matrix, covered = HierarchyDetection._coverage_matrix(cells, centre, radius)
            inside = np.hypot(cells[:, None, 0] - centre[None, :, 0], cells[:, None, 1] - centre[None, :, 1]) <= radius[None, :]
            np.testing.assert_array_equal(matrix, inside.astype(np.uint8))
            np.testing.assert_array_equal(covered, inside.sum(axis=0))
            np.testing.assert_array_equal(detection._coverage.cpu().numpy(), inside.astype(np.float32))

    def test_unpadded_local_falls_back_when_it_differs(self) -> None:
        """Разошёлся счёт без добивки с добивкой (другое устройство или библиотека) — дальше счёт идёт с добивкой."""
        import torch

        from damp.layout.damp_layout import Layout
        from tests.test_layout_int8_codes import _LAYOUT_PARAMS, _table

        layout = Layout(_table(), **_LAYOUT_PARAMS)
        bit = BitArray.from_indices(16, [0])
        detectors = [Detector(center=(6.0, 6.0), radius=4.0, lambda_threshold=0.3, energy=2.0, points_count=8, output_code=bit)]
        detection = HierarchyDetection(layout, detectors, [1.0] * 501, similarity="cosine", lambda_threshold=0.3, eta=None,
                                       energy_threshold=0.12, detector_threshold=0.2, local_energy_threshold=0.2,
                                       local_energy_radius=3.0, use_gpu=False)
        packed = np.packbits(np.asarray(layout.code_table.bits(), dtype=np.uint8)[:9], axis=1)
        expected = detection.active_with_lit(packed)
        honest = detection._local_of
        detection._local_of = lambda activation, size: honest(activation, size) * (1.0 if size is None else 0.5)  # «другое ядро»
        rows, columns, levels, summary = detection.active_with_summary(packed, 5)
        self.assertIs(detection._unpadded_local, False)
        for found, wanted in zip((rows, columns, levels, *summary.pairs()), expected):
            np.testing.assert_array_equal(found, wanted)
        again = detection.active_with_summary(packed, 5)  # и дальше — с добивкой
        np.testing.assert_array_equal(again[2], expected[2])
        self.assertTrue(torch.is_tensor(summary._activation))


if __name__ == "__main__":
    unittest.main()
