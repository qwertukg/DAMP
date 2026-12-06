"""Код позиции текста по методу автора проекта (2026-12-05; system/damp/encoding/text_code.py, stimuli/text.py):
строка демонстрации автора — бит в бит, правило алфавита, окно внимания в своих координатах (быстрый путь сверен с
прямым расчётом), разбор текста на символы."""

from __future__ import annotations

import os
import unittest
from unittest import mock

import numpy as np

os.environ.setdefault("RERUN", "off")

from damp import settings  # noqa: E402
from damp.encoding.text_code import KeyholeTextCoder, SymbolBits, TextCoder, TextDetectorGrid, is_blank, text_hash  # noqa: E402
from damp.stimuli.text import BookReader, TextLine, TextSymbols  # noqa: E402

# Строка демонстрации автора и числа, которые она показывает (страница damp-detectors.html, расчёт запущен отдельно):
# 42 символа, 7 слоёв, длина кода 277 бит; без сдвигов — плотность 25.16 %, 81 единица на позиции 22; со сдвигами слоёв
# 0, 0, 0, 7, 27, 53, 0 третей символа — плотность 25.08 %, 78 единиц на позиции 22 (12 окон и 71 активация символов).
DEMO = "У окна тихо, а за окном снова шумит дождь."
DEMO_SHIFTS = (0, 0, 0, 7, 27, 53, 0)
DEMO_ONES = (
    2, 3, 4, 11, 21, 22, 23, 25, 28, 30, 32, 35, 36, 40, 50, 51, 52, 55, 56, 57, 58, 70, 73, 78, 83, 85, 86, 87, 90, 93,
    95, 96, 99, 100, 101, 104, 105, 106, 112, 113, 116, 121, 125, 129, 132, 148, 152, 160, 161, 164, 169, 170, 173, 175,
    179, 180, 182, 184, 185, 186, 200, 202, 205, 208, 218, 221, 228, 230, 233, 239, 240, 242, 248, 257, 259, 262, 266, 271,
)
TEXT = "проективное окно смещается плавно,\nпоэтому поля соседних миниколонок сильно перекрываются. окно — не строка!"


class HashTest(unittest.TestCase):
    def test_hash_of_demo(self) -> None:
        """Хеш ключа — тот же, что в демонстрации автора (значения сняты с её расчёта)."""
        for key, value in (("window/1/0", 0.3020217849407345), ("symbol/0/о", 0.5823681214824319),
                           ("symbol/3/ ", 0.5376943142618984), ("window/8/-16", 0.03570975875481963)):
            self.assertAlmostEqual(text_hash(key), value, places=15)


class DemoLineTest(unittest.TestCase):
    """Строка демонстрации: длина кода, плотность и код позиции 22 — как на странице автора."""

    def setUp(self) -> None:
        self.cells = TextSymbols.split(DEMO)

    def test_layers(self) -> None:
        grid = TextDetectorGrid(len(self.cells), DEMO_SHIFTS)
        self.assertEqual(len(self.cells), 42)
        self.assertEqual(grid.widths, (1, 2, 4, 8, 16, 32, 64))
        self.assertEqual(len(grid.layers[-1]), 1)  # последний слой — одно окно на всю строку
        self.assertEqual((grid.layers[-1][0].first, grid.layers[-1][0].last), (0, 42))

    def test_shifted_code_bit_for_bit(self) -> None:
        # Страница автора кодирует пробел как любой символ — здесь его биты включены (blank_bits).
        length, density = TextCoder.fit_length(self.cells, target_density=0.25, shifts=DEMO_SHIFTS, blank_bits=True)
        self.assertEqual(length, 277)
        self.assertAlmostEqual(density, 0.2508165721162111, places=12)
        coder = TextCoder(code_length=length, shifts=DEMO_SHIFTS, blank_bits=True)
        sight = coder.sight(self.cells, 21)
        self.assertEqual(len(sight.detectors), 12)
        self.assertEqual(sum(sight.counts.values()), 71)
        self.assertEqual(sight.counts["о"], 7)  # текущий символ виден на всех семи слоях
        self.assertEqual(sight.alphabet_layer, -1)
        self.assertEqual(tuple(coder.ones(sight, 7).tolist()), DEMO_ONES)
        packed = coder.encode(self.cells)
        self.assertEqual(np.flatnonzero(np.unpackbits(packed[21], count=length)).tolist(), list(DEMO_ONES))

    def test_unshifted_code(self) -> None:
        length, density = TextCoder.fit_length(self.cells, target_density=0.25, blank_bits=True)
        self.assertEqual(length, 277)
        self.assertAlmostEqual(density, 0.25159016675262164, places=12)
        coder = TextCoder(code_length=length, blank_bits=True)
        sight = coder.sight(self.cells, 21)
        self.assertEqual(len(sight.detectors), 13)
        self.assertEqual(int(coder.ones(sight, 7).shape[0]), 81)


class AlphabetRuleTest(unittest.TestCase):
    def test_whole_alphabet_jumps_to_last_layer(self) -> None:
        """Пример автора: у строки «AAAAAAAAA» алфавит виден уже в окне в один символ — следующим идёт последний слой,
        слои 2, 4 и 8 пропущены, у «A» включаются два бита символа."""
        cells = list("AAAAAAAAA")
        coder = TextCoder(code_length=64)
        self.assertEqual(coder.grid(9).widths, (1, 2, 4, 8, 16))
        for position in range(9):
            sight = coder.sight(cells, position)
            self.assertEqual(sight.alphabet_layer, 0)
            self.assertEqual(sight.counts, {"A": 2})
            self.assertEqual({d.width for d in sight.detectors}, {1, 16})
        off = TextCoder(code_length=64, alphabet_skip=False).sight(cells, 4)
        self.assertEqual(off.counts, {"A": 5})

    def test_one_activation_per_layer(self) -> None:
        """Символ считается на слое один раз, сколько бы раз он ни встретился и в скольких бы окнах ни был виден."""
        cells = list("АББВ")
        sight = TextCoder(code_length=64, alphabet_skip=False).sight(cells, 0)
        self.assertEqual(sight.counts["А"], 3)  # текущий символ — на всех слоях (1, 2, 4)
        self.assertLessEqual(sight.counts["Б"], 3)
        self.assertEqual(max(sight.counts.values()), sight.counts["А"])


class SymbolBitsTest(unittest.TestCase):
    def test_distinct_ordered_bits(self) -> None:
        bits = SymbolBits(16, 16)  # длина кода равна числу бит символа: все биты заняты, совпадений нет
        self.assertEqual(sorted(bits.of("я")), list(range(16)))
        self.assertEqual(SymbolBits(1024, 5).of("я")[:3], SymbolBits(1024, 3).of("я"))  # начало набора не зависит от его длины
        self.assertNotEqual(SymbolBits(1024, 5, seed=1).of("я"), SymbolBits(1024, 5).of("я"))


class KeyholeTest(unittest.TestCase):
    """Окно внимания в своих координатах: слой шириной w видит последние w символов."""

    def test_fields_end_at_cursor(self) -> None:
        for width in (1, 2, 4, 8, 16, 32, 3, 9, 27, 81, 5, 25, 6, 10, 12, 36, 7):
            base = TextDetectorGrid.base_of(width)
            grid = TextDetectorGrid(width, TextDetectorGrid.ending_shifts(width), base=base)
            self.assertEqual(grid.widths[-1], width)
            for layer, field in enumerate(grid.widths):
                active = grid.active(layer, width - 1)
                self.assertEqual(len(active), 1)  # на слое — одно окно, оно кончается на последнем символе
                self.assertEqual((active[0].first, active[0].last), (width - field, width))
        with self.assertRaises(ValueError):
            TextDetectorGrid.ending_shifts(0)
        # Любая ширина: слои — степени наименьшего основания; не степень — два слоя, 1 и ширина.
        self.assertEqual([TextDetectorGrid.base_of(width) for width in (25, 36, 64, 81, 6, 10, 12, 7)], [5, 6, 2, 3, 6, 10, 12, 7])
        self.assertEqual([TextDetectorGrid.widths_for(width, TextDetectorGrid.base_of(width)) for width in (25, 12, 64)],
                         [(1, 5, 25), (1, 12), (1, 2, 4, 8, 16, 32, 64)])
        # Слои 1, 2, 4, … сдвинуты на половину шага, слои 1, 3, 9, … — без сдвига.
        self.assertEqual(TextDetectorGrid.ending_shifts(8), (1, 2, 4, 0))
        self.assertEqual(TextDetectorGrid.ending_shifts(27), (0, 0, 0, 0))
        self.assertEqual([TextDetectorGrid.base_of(width) for width in (1, 2, 16, 3, 9, 27)], [2, 2, 2, 3, 3, 3])
        self.assertEqual(TextDetectorGrid.widths_for(27, 3), (1, 3, 9, 27))

    def test_fast_path_equals_direct(self) -> None:
        symbols = TextSymbols.split(TextSymbols.clean(TEXT))
        line = TextLine.of(symbols)
        for width in (1, 2, 4, 8, 16, 3, 9, 27, 5, 6, 12, 25):
            for detector_bits, blank_bits in ((False, False), (True, False), (False, True), (True, True)):
                coder = KeyholeTextCoder(width, code_length=256, detector_bits=detector_bits, blank_bits=blank_bits)
                fast = coder.encode(line.index, line.alphabet)
                self.assertEqual(fast.shape, (len(symbols), 32))
                for position in range(len(symbols)):
                    direct = coder.direct(symbols, position)
                    self.assertTrue(np.array_equal(fast[position], direct[0]), (width, detector_bits, blank_bits, position))
                np.testing.assert_array_equal(coder.encode_symbols(symbols), fast)
                np.testing.assert_array_equal(coder.last(symbols[:37]), fast[36:37])

    def test_blank_symbols_light_no_symbol_bits(self) -> None:
        """Непечатаемые символы (пробел, перевод строки, табуляция) бит символа не дают; их место остаётся занятым."""
        self.assertEqual([is_blank(symbol) for symbol in (" ", "\n", "\t", "\f", "\u00a0", "\u200b", "а", ".", "-", "1", "x\u0304")],
                         [True, True, True, True, True, True, False, False, False, False, False])
        ones = lambda coder, text: int(np.bitwise_count(coder.last(list(text))).sum())  # noqa: E731
        off, on = KeyholeTextCoder(4, code_length=1024, blank_bits=False), KeyholeTextCoder(4, code_length=1024, blank_bits=True)
        self.assertEqual((ones(off, "а б"), ones(on, "а б")), (3 + 1, 3 + 2 + 1))  # пробел стоит на расстоянии 1: его два бита пропали
        self.assertEqual((ones(off, " "), ones(off, "\n"), ones(off, " \n\t")), (0, 0, 0))  # одни непечатаемые — код пуст
        # Место пробела занято: «а» за пробелом дальше от курсора, чем «а» вплотную, и видна меньшему числу слоёв.
        self.assertEqual((ones(off, "аб"), ones(off, "а б"), ones(off, "а  б")), (3 + 2, 3 + 1, 3 + 1))
        self.assertFalse(np.array_equal(off.last(list("аб")), off.last(list("а б"))))
        # В коде строки от пробела остаются только биты окон — детекторов места.
        coder = TextCoder(code_length=4096, alphabet_skip=False, blank_bits=False)
        sight = coder.sight([" "], 0)  # строка из одного пробела: одно окно и один символ
        self.assertEqual(sight.counts, {" ": 1})
        windows = sorted(int(text_hash(detector.key) * 4096) for detector in sight.detectors)
        self.assertEqual(coder.ones(sight, 1).tolist(), windows)
        with_blank = TextCoder(code_length=4096, alphabet_skip=False, blank_bits=True)
        self.assertEqual(with_blank.ones(sight, 1).shape[0], len(windows) + 1)

    def test_same_piece_same_code(self) -> None:
        """Одинаковый кусок текста даёт одинаковый код в любом месте; коды запоминают порядок ближних символов."""
        coder = KeyholeTextCoder(4, code_length=1024)
        first = coder.last(list("у окна тихо"))
        second = coder.last(list("за окном было не так тихо"))
        np.testing.assert_array_equal(first, second)  # последние четыре символа — «тихо»
        self.assertFalse(np.array_equal(coder.last(list("ок")), coder.last(list("ко"))))
        self.assertEqual(int(np.bitwise_count(coder.last(list("тихо"))).sum()), 3 + 2 + 1 + 1)
        # Слои 1, 3, 9: последний символ видят три слоя, два перед ним — два, шесть дальних — один.
        triple = KeyholeTextCoder(9, code_length=1024)
        self.assertEqual((triple.base, triple.fields, triple.layers_at), (3, (1, 3, 9), (3, 2, 2, 1, 1, 1, 1, 1, 1)))
        np.testing.assert_array_equal(triple.last(list("у окна тихо")), triple.last(list("не окна тихо")))  # последние девять — «окна тихо»
        self.assertEqual(int(np.bitwise_count(coder.last([])).sum()), 0)


class SymbolsTest(unittest.TestCase):
    def test_without_steps_every_character_is_a_symbol(self) -> None:
        """Без шагов нормализации все знаки — символы: пробелы, переводы строк и разрывы страниц остаются; буквы — к
        строчным, перевод строки любого вида — один символ."""
        text = TextSymbols.clean("Первая  строка-\r\nВторая\rТретья\fКонец\n", lowercase=True, steps=())
        self.assertEqual(text, "первая  строка-\nвторая\nтретья\fконец\n")
        self.assertEqual(TextSymbols.clean("Аб", lowercase=False, steps=()), "Аб")
        self.assertEqual(TextSymbols.split("аx̄б"), ["а", "x̄", "б"])  # чёрточка над знаком — вместе со знаком

    def test_normalisation_keeps_the_meaning(self) -> None:
        """Шаги нормализации убирают вёрстку и начертание (TEXT_NORMALISE): каждый шаг — на своём примере."""
        def clean(text: str, *steps: str) -> str:
            return TextSymbols.clean(text, lowercase=False, steps=steps)

        self.assertEqual(clean("а­​б\tв г\x07д", "invisible"), "аб в гд")
        self.assertEqual(clean("конец страницы.\n\n12\n\n\fНачало новой\n7\nстроки", "pages"), "конец страницы.\n\n\n\nНачало новой\n7\nстроки")
        self.assertEqual(clean("а   б  \n  в ", "spaces"), "а б\nв ")  # пробел в самом конце — набранный символ
        self.assertEqual(clean("а\n\n\nб\n", "line_breaks"), "а\nб\n")
        self.assertEqual(clean("огра-\nниченный Санкт-\nПетербург 5-\nй", "hyphenation"), "ограниченный Санкт-\nПетербург 5-\nй")
        self.assertEqual(clean("слово\nдругое. Точка.\nНовое\nпредложение\n𝑖", "wrapped"), "слово другое. Точка.\nНовое предложение\n𝑖")
        self.assertEqual(clean("“а” ‘б’ «в»", "quotes"), "\"а\" 'б' «в»")  # «ёлочки» остаются
        self.assertEqual(clean("0–9 а‑б − —", "dashes"), "0—9 а-б − —")  # минус остаётся минусом
        with self.assertRaises(ValueError):
            with mock.patch.object(settings, "TEXT_NORMALISE", ("spaces", "нет такого")):
                TextSymbols.steps()

    def test_all_steps_together(self) -> None:
        """Все шаги вместе, как в настройках: номер страницы и разрыв убраны, слово через страницу склеено."""
        raw = "Требования диф-\n\n3\n\n\fференцируемости  на все\nфункции.\r\n\r\nНовый абзац – “так”.\n"
        self.assertEqual(TextSymbols.clean(raw, steps=TextSymbols.STEPS),
                         "требования дифференцируемости на все функции.\nновый абзац — \"так\".\n")
        self.assertEqual(TextSymbols.steps(), TextSymbols.STEPS)  # в настройках включены все шаги

    def test_line_alphabet_by_frequency(self) -> None:
        line = TextLine.of(list("абаав"))
        self.assertEqual(line.alphabet, ("а", "б", "в"))
        self.assertEqual(line.index.tolist(), [0, 1, 0, 0, 2])
        self.assertEqual(line.text(1, 4), "баа")

    def test_formula_letters_are_restored(self) -> None:
        """Буквы формул вне основной плоскости Юникода pdftotext на Windows пишет парами суррогатов: пара — один знак."""
        raw = "a".encode() + "\U0001d706".encode("utf-16", "surrogatepass")[2:].decode("utf-16", "surrogatepass").encode("utf-8", "surrogatepass")
        self.assertEqual(BookReader.decode(raw), "a\U0001d706")


if __name__ == "__main__":
    unittest.main()
