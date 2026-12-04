"""Перечисление выбранных в коде окна (PositionBindingEncoder._enumerate, П.5): скомпилированный цикл (быстрый путь) даёт
те же выборы, что прямой цикл Python со множеством взятых элементов (AGENTS.md, правило 6: на быстрый путь — тест,
который сравнивает его с прямым)."""

from __future__ import annotations

import unittest

import numpy as np

from damp.encoding import position_binding
from damp.encoding.position_binding import PositionBindingEncoder


def entries(seed: int, keyholes: int, detectors: int, per_keyhole: int, layers: int):  # noqa: ANN201
    """Случайные вхождения «элемент окна × круг места»: номер вхождения, круг, окно, пара окно × круг, силы и слои кругов.
    Элемент входит в несколько кругов своего окна; силы — с ничьими (целые доли)."""
    rng = np.random.default_rng(seed)
    entry, detector, keyhole = [], [], []
    number = 1000  # номера вхождений — не с нуля, как у блока окон
    for k in range(keyholes):
        for _ in range(int(rng.integers(1, per_keyhole + 1))):
            for d in rng.choice(detectors, size=int(rng.integers(1, min(detectors, 6) + 1)), replace=False):
                entry.append(number)
                detector.append(int(d))
                keyhole.append(k)
            number += 1
    entry, detector, keyhole = (np.asarray(v, dtype=np.int64) for v in (entry, detector, keyhole))
    strength = np.zeros(number, dtype=np.float64)
    strength[1000:] = rng.integers(0, 5, size=number - 1000) / 4.0
    layer_of = rng.integers(0, layers, size=detectors).astype(np.int64)
    return entry, detector, keyhole, keyhole * detectors + detector, strength, layer_of


class EnumerateFastPathTest(unittest.TestCase):
    def encoder(self, layer_of: "np.ndarray") -> PositionBindingEncoder:
        encoder = object.__new__(PositionBindingEncoder)  # _enumerate нужны только слои кругов места
        encoder._layers = layer_of
        return encoder

    def test_compiled_picks_equal_direct_loop(self) -> None:
        if position_binding._enumerate_picks is None:
            self.skipTest("нет numba — быстрого пути нет")
        for seed, (keyholes, detectors, per_keyhole, layers) in enumerate([(40, 12, 6, 3), (15, 30, 20, 5), (200, 8, 3, 1), (5, 4, 1, 2)]):
            entry, detector, keyhole, pair, strength, layer_of = entries(seed, keyholes, detectors, per_keyhole, layers)
            encoder = self.encoder(layer_of)
            fast = encoder._enumerate(entry, detector, keyhole, pair, strength)
            saved = PositionBindingEncoder.COMPILED_ENUMERATE
            PositionBindingEncoder.COMPILED_ENUMERATE = False
            try:
                direct = encoder._enumerate(entry, detector, keyhole, pair, strength)
            finally:
                PositionBindingEncoder.COMPILED_ENUMERATE = saved
            self.assertTrue(np.array_equal(fast, direct), f"набор {seed}")
            self.assertEqual(fast.shape[0], np.unique(pair).shape[0])  # по одному выбранному на круг окна

    def test_circle_takes_strongest_not_taken_in_its_layer(self) -> None:
        # Одно окно, два круга одного слоя с одними и теми же двумя элементами: сильнейший достаётся первому кругу,
        # второму — следующий (перечисление), а не тот же самый.
        entry = np.asarray([0, 1, 0, 1], dtype=np.int64)
        detector = np.asarray([0, 0, 1, 1], dtype=np.int64)
        keyhole = np.zeros(4, dtype=np.int64)
        strength = np.asarray([0.9, 0.5], dtype=np.float64)
        picks = self.encoder(np.zeros(2, dtype=np.int64))._enumerate(entry, detector, keyhole, keyhole * 2 + detector, strength)
        self.assertEqual(sorted(entry[picks].tolist()), [0, 1])

    def test_empty(self) -> None:
        empty = np.zeros(0, dtype=np.int64)
        picks = self.encoder(np.zeros(1, dtype=np.int64))._enumerate(empty, empty, empty, empty, np.zeros(0))
        self.assertEqual(picks.shape, (0,))


if __name__ == "__main__":
    unittest.main()
