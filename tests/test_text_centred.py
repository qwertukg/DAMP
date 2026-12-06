"""Окна по центру позиции (CentredTextCoder, TEXT_WINDOWS = "centre"; режим страницы в браузере по умолчанию): слой
шириной w видит ⌊w/2⌋ символов в каждую сторону, у символов слева и справа свои наборы бит."""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("RERUN", "off")

import numpy as np  # noqa: E402

from tests.test_text_levels import BOOK  # noqa: E402

from damp import settings  # noqa: E402
from damp.cycle.text_levels import BookMemory  # noqa: E402
from damp.encoding.text_code import CentredTextCoder, SymbolBits  # noqa: E402
from damp.logging import LOGGER  # noqa: E402
from damp.stimuli.text import TextLine, TextSymbols  # noqa: E402

TEXT = TextSymbols.clean(BOOK)[:420]


def ones(code: "np.ndarray") -> set[int]:
    return set(np.flatnonzero(np.unpackbits(code.reshape(-1))).tolist())


class CentredTextCoderTest(unittest.TestCase):
    def test_fast_path_equals_direct(self) -> None:
        """Быстрый расчёт кодов всех позиций совпадает с прямым перебором символов от позиции — на окнах со слоями
        вдвое, втрое и др., с битами непечатаемых символов и без них."""
        symbols = TextSymbols.split(TEXT)
        line = TextLine.of(symbols)
        for width in (1, 2, 4, 16, 3, 9, 27, 5, 12, 32):
            for blank_bits in (True, False):
                coder = CentredTextCoder(width, code_length=512, blank_bits=blank_bits)
                fast = coder.encode(line.index, line.alphabet)
                self.assertEqual(fast.shape, (len(symbols), 64))
                for position in range(len(symbols)):
                    self.assertTrue(np.array_equal(fast[position], coder.direct(symbols, position)[0]), (width, blank_bits, position))

    def test_layers_see_half_their_width_each_side(self) -> None:
        """Слой шириной w видит ⌊w/2⌋ символов в каждую сторону: у окна 16 — слои 1, 2, 4, 8, 16, дальше всего 8."""
        coder = CentredTextCoder(16, code_length=2048)
        self.assertEqual((coder.fields, coder.radii, coder.most), ((1, 2, 4, 8, 16), (0, 1, 2, 4, 8), 8))
        self.assertEqual(coder.within, (5, 4, 3, 2, 2, 1, 1, 1, 1))  # сколько слоёв дотягиваются до расстояния 0…8
        self.assertEqual((coder.period, coder.left, coder.right), (1, 8, 8))
        self.assertEqual(CentredTextCoder(1, code_length=2048).most, 0)  # окно в один символ соседей не видит

    def test_code_is_the_symbol_and_its_sides(self) -> None:
        """Код позиции: все биты набора символа позиции, первые k бит наборов сторон у соседей; повтор символа с одной
        стороны считается по ближайшему вхождению."""
        coder = CentredTextCoder(4, code_length=2048)  # слои 1, 2, 4: до расстояния 1 дотягиваются два слоя, до 2 — один
        own, left, right = (SymbolBits(2048, 3, family=family) for family in ("symbol", "left", "right"))
        code = ones(coder.encode_symbols(list("абвгд"))[2])
        self.assertEqual(code, set(own.of("в")) | set(left.of("б")[:2]) | set(left.of("а")[:1]) | set(right.of("г")[:2]) | set(right.of("д")[:1]))
        # «а» слева дважды: считается ближнее вхождение — два бита, а не один.
        code = ones(coder.encode_symbols(list("аавгд"))[2])
        self.assertEqual(code, set(own.of("в")) | set(left.of("а")[:2]) | set(right.of("г")[:2]) | set(right.of("д")[:1]))
        # У края текста пусто.
        self.assertEqual(ones(coder.encode_symbols(list("абвгд"))[0]), set(own.of("а")) | set(right.of("б")[:2]) | set(right.of("в")[:1]))

    def test_side_matters(self) -> None:
        """Один и тот же сосед слева и справа зажигает разные биты: «аб» и «ба» у позиции «б» дают разные коды."""
        coder = CentredTextCoder(2, code_length=2048)
        after, before = coder.encode_symbols(list("аб"))[1], coder.encode_symbols(list("ба"))[0]
        self.assertNotEqual(ones(after), ones(before))
        self.assertEqual(len(ones(after)), 3)  # два бита символа позиции и один бит соседа

    def test_same_piece_gives_same_code_anywhere(self) -> None:
        """Положение в тексте на код не влияет: одинаковый кусок даёт одинаковые коды полных позиций в любом месте."""
        piece = list("кодовое пространство")
        coder = CentredTextCoder(8, code_length=2048)
        text = list("начало. ") + piece + list(" середина и ещё раз ") + piece + list(" конец")
        codes = coder.encode_symbols(text)
        first, second = 8, 8 + len(piece) + 20
        for place in range(coder.most, len(piece) - coder.most):
            self.assertTrue(np.array_equal(codes[first + place], codes[second + place]), place)

    def test_placed_typed_text(self) -> None:
        """Набранный текст кодируется целиком, как книга: одна фаза; полны позиции не ближе most символов к его краям."""
        coder = CentredTextCoder(4, code_length=2048)
        typed = list("раскладка")
        codes, complete = coder.placed(typed)
        self.assertEqual(codes.shape, (1, len(typed), 256))
        self.assertEqual(complete.tolist(), [False, False, True, True, True, True, True, False, False])
        np.testing.assert_array_equal(codes[0], coder.encode_symbols(typed))
        np.testing.assert_array_equal(coder.last(typed), codes[0, -1:])
        empty, none = coder.placed([])
        self.assertEqual((empty.shape, none.shape), ((1, 0, 256), (0,)))

    def test_book_memory_finds_the_typed_piece(self) -> None:
        """Память книги с окнами по центру: кусок книги находит ровно свои места и достраивается тем, что за ними стоит;
        опечатка в середине место не сбивает."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "book.txt"
            path.write_text(BOOK, encoding="utf-8", newline="")
            with settings.overridden({"TEXT_DETECTORS": False}), LOGGER.quiet():
                memory = BookMemory.build(path, widths=(1, 2, 4, 16), map_points=300, windows="centre")
                try:
                    joined = "".join(memory.line.symbols())
                    for at in (300, 700, 1100, 1500):
                        typed = joined[at - 24 : at]
                        level = memory.see(typed).levels[3]
                        exact = sum(1 for start in range(len(joined)) if joined.startswith(typed, start))
                        self.assertEqual(level.best, 1.0)
                        self.assertEqual(level.voters, exact)
                        self.assertEqual(level.branches[0].symbols[0], joined[at])
                        broken = typed[:12] + ("щ" if typed[12] == "ж" else "ж") + typed[13:]
                        self.assertEqual(memory.see(broken).levels[3].branches[0].symbols[0], joined[at])
                finally:
                    memory.release()

    def test_unknown_windows_are_refused(self) -> None:
        with self.assertRaises(ValueError):
            BookMemory.build(None, widths=(2,), windows="middle")


if __name__ == "__main__":
    unittest.main()
