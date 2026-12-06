"""Окна на весь текст (метод автора; WholeTextCoder, TEXT_WINDOWS = "text"): сетка окон лежит на тексте неподвижно,
набранный текст кодируется целиком, как книга, и сверяется с ней каждой своей позицией."""
from __future__ import annotations

import math
import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("RERUN", "off")

import numpy as np  # noqa: E402

from tests.test_text_levels import BOOK  # noqa: E402

from damp import settings  # noqa: E402
from damp.cycle.text_levels import BookMemory  # noqa: E402
from damp.encoding.text_code import TextCoder, WholeTextCoder, hashed_bits, text_hash  # noqa: E402
from damp.logging import LOGGER  # noqa: E402
from damp.stimuli.text import TextLine, TextSymbols  # noqa: E402

TEXT = TextSymbols.clean(BOOK)[:420]


class WholeTextCoderTest(unittest.TestCase):
    def test_hash_of_many_keys_equals_hash_of_one(self) -> None:
        """Хеш ключей окон, посчитанный массивом, — тот же, что хеш одного ключа."""
        numbers = np.asarray([0, 1, 2, 9, 10, 64, 99, 100, 12345, 987654, 4194304, 99999999], dtype=np.int64)
        for prefix in ("window/1/", "window/16/", "seed3/window/27/"):
            expected = [int(math.floor(text_hash(f"{prefix}{number}") * 2048)) for number in numbers.tolist()]
            self.assertEqual(hashed_bits(prefix, numbers, 2048).tolist(), expected)

    def test_fast_path_equals_direct(self) -> None:
        """Быстрый расчёт кодов всех позиций совпадает с прямым перебором окон — на окнах со слоями вдвое, втрое и др.,
        с битами места и без них."""
        symbols = TextSymbols.split(TEXT)
        line = TextLine.of(symbols)
        for width in (1, 2, 4, 16, 3, 9, 5, 12):
            for blank_bits, place_bits in ((True, False), (True, True), (False, False)):
                coder = WholeTextCoder(width, code_length=512, blank_bits=blank_bits, place_bits=place_bits)
                fast = coder.encode(line.index, line.alphabet)
                self.assertEqual(fast.shape, (len(symbols), 64))
                for position in range(len(symbols)):
                    self.assertTrue(np.array_equal(fast[position], coder.direct(symbols, position)[0]), (width, blank_bits, place_bits, position))

    def test_layers_are_the_first_layers_of_the_authors_grid(self) -> None:
        """Уровень — первые слои сетки метода автора на всей строке: с битами места код уровня со всеми слоями строки
        равен коду TextCoder."""
        symbols = TextSymbols.split(TEXT)[:16]  # строка в 16 символов: слои 1, 2, 4, 8, 16 — вся сетка метода
        whole = WholeTextCoder(16, code_length=512, blank_bits=True, place_bits=True)
        author = TextCoder(code_length=512, alphabet_skip=False, blank_bits=True)
        np.testing.assert_array_equal(whole.encode_symbols(symbols), author.encode(symbols))

    def test_place_bits(self) -> None:
        """С битами места одинаковый кусок текста в разных местах получает разные коды; без них (как настроено) код
        зависит только от соседей и от того, как позиция легла на сетку."""
        piece = "кодовое пространство и "
        symbols = list(piece * 12)
        coder = WholeTextCoder(4, code_length=2048, place_bits=True)
        codes = coder.encode_symbols(symbols)
        step = len(piece) * coder.period // math.gcd(len(piece), coder.period)  # тот же символ на той же фазе сетки
        first = 2 * len(piece) + 6
        self.assertEqual(symbols[first], symbols[first + step])
        self.assertFalse(np.array_equal(codes[first], codes[first + step]))
        plain = WholeTextCoder(4, code_length=2048, place_bits=False).encode_symbols(symbols)
        np.testing.assert_array_equal(plain[first], plain[first + step])
        self.assertFalse(bool(settings.TEXT_PLACE_BITS))  # автор: «убери биты позиции»

    def test_typed_text_is_coded_like_the_book(self) -> None:
        """Набранное кодируется целиком для каждой фазы сетки: полная позиция (середина) получает ровно код своего места в
        книге, неполная (у краёв набранного) — код, который целиком входит в код места."""
        symbols = TextSymbols.split(TEXT)
        line = TextLine.of(symbols)
        for width in (1, 2, 4, 16, 9):
            coder = WholeTextCoder(width, code_length=2048)
            codes = coder.encode(line.index, line.alphabet)
            self.assertEqual((len(coder.reach), len(coder.reach_right)), (coder.depth, coder.depth))
            length = coder.left + coder.right + 5  # полных позиций — пять
            for start in range(60, 60 + coder.period):
                placed, complete = coder.placed(symbols[start : start + length])
                self.assertEqual(placed.shape, (coder.period, length, 256))
                self.assertEqual(int(complete.sum()), 5)
                for place in range(length):
                    mine, theirs = placed[(start + place) % coder.period, place], codes[start + place]
                    if complete[place]:
                        np.testing.assert_array_equal(mine, theirs)
                    else:
                        self.assertTrue(np.array_equal(mine & theirs, mine), (width, start, place))
            np.testing.assert_array_equal(coder.fitted(symbols[60:75]), coder.placed(symbols[60:75])[0][:, -1, :])


class WholeTextMemoryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.folder = tempfile.TemporaryDirectory()
        path = Path(cls.folder.name) / "book.txt"
        path.write_text(BOOK, encoding="utf-8", newline="")
        with LOGGER.quiet():
            cls.memory = BookMemory.build(path, widths=(2, 4, 16), map_points=400, windows="text")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.memory.release()
        cls.folder.cleanup()

    def test_levels(self) -> None:
        memory = self.memory
        for level in memory.levels:
            self.assertEqual(level.windows, "text")
            self.assertEqual(level.codes.shape[0], memory.line.count)  # код хранится у каждой позиции
            self.assertLessEqual(level.distinct, memory.line.count)  # разных кодов меньше: без бит места коды повторяются
            self.assertLessEqual(level.points, 400)
            np.testing.assert_array_equal(level.position_code[level.point_position], level.point_code)
            same = level.positions(int(level.point_code[0]))  # места с тем же кодом, что у точки карты
            self.assertTrue(np.all(level.codes[same] == level.codes[same[0]]))
            self.assertGreater(level.covered(), level.points / memory.line.count - 1e-9)
            self.assertEqual(len({tuple(cell) for cell in level.cells().tolist()}), level.points)

    def test_whole_typed_text_finds_its_places(self) -> None:
        """Набранное сверяется с книгой всеми позициями: место, где оно стоит, получает 1; достраивается то, что за ним."""
        text = BOOK.lower()
        typed = "широкие детекторы видят даль"
        sight = self.memory.see(typed)
        for level in sight.levels:
            self.assertEqual(level.best, 1.0)
            self.assertGreaterEqual(level.voters, text.count(typed))
        wide = sight.levels[-1]
        self.assertEqual(wide.voters, text.count(typed))  # широкий уровень находит ровно эти места
        self.assertEqual(wide.branches[0].text[:3], "ний")
        # Карту зажигает код одной позиции — последней, чьё окно целиком внутри набранного. У окна 16 на сетке оно видит
        # до 15 символов в каждую сторону: в 28 набранных полной позиции нет, карта не зажигается; у окна 4 — есть.
        self.assertEqual((wide.lit_point.shape[0], wide.lit_back), (0, -1))
        middle = sight.levels[1]
        self.assertGreater(middle.lit_point.shape[0], 0)
        self.assertEqual(middle.lit_back, self.memory.levels[1].coder.right)
        self.assertTrue(np.all(middle.lit_value >= self.memory.levels[1].lit_floor))
        self.assertAlmostEqual(float(middle.lit_value.max()), 1.0, places=6)  # точка с этим кодом есть на карте
        # Отклик уровня — по позициям книги: единица стоит на местах, где кончается набранное.
        level = self.memory.levels[-1]
        found, lit = level.respond(TextSymbols.split(typed))
        ends = [at + len(typed) - 1 for at in range(len(text)) if text.startswith(typed, at)]
        self.assertEqual(np.flatnonzero(found == 1.0).tolist(), ends)
        self.assertEqual(lit.shape, (level.points,))
        # Опечатка в середине: место всё равно первое, но сходство меньше единицы.
        broken = self.memory.see("широкие детекторы вибят даль").levels[-1]
        self.assertTrue(0.5 < broken.best < 1.0)
        self.assertEqual(broken.branches[0].text[:3], "ний")
        # Символы, которых в книге нет: полного совпадения нет нигде.
        foreign = self.memory.see("漢字漢字")
        self.assertTrue(all(level.best < 1.0 for level in foreign.levels))
        self.assertEqual(foreign.levels[-1].voters, 0)
        self.assertTrue(all(level.best == 0.0 for level in self.memory.see("").levels))

    def test_mode_name_is_checked(self) -> None:
        with self.assertRaises(ValueError):
            BookMemory.build(Path(self.folder.name) / "book.txt", widths=(2,), map_points=400, windows="page")


if __name__ == "__main__":
    unittest.main()
