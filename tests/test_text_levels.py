"""Память книги и путь набранного текста (system/damp/cycle/text_levels.py, decode/text_votes.py; замысел автора
2026-12-05): уровни по ширинам окна внимания, карта на уровень, зажжённые точки, достраивание — кусок книги
достраивается своим продолжением, чужой текст — ничем."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

os.environ.setdefault("RERUN", "off")
os.environ.setdefault("DAMP_CACHE", "off")

from damp import settings  # noqa: E402
from damp.cycle.text_levels import BookMemory  # noqa: E402
from damp.decode.text_votes import ContinuationVotes  # noqa: E402
from damp.logging import LOGGER  # noqa: E402
from damp.stimuli.text import TextLine  # noqa: E402

# Маленькая «книга»: несколько предложений, повторённых с вариациями, чтобы у окон были и частые, и редкие коды.
SENTENCES = (
    "Кодовое пространство раскладывается на плоскости.\n",
    "Детекторы покрывают кодовое пространство слоями.\n",
    "Широкие детекторы видят дальний порядок, узкие — ближний.\n",
    "Раскладка собирает похожие коды рядом.\n",
    "Окно внимания смещается плавно, и коды соседних позиций похожи.\n",
    "Память книги отвечает, что стояло дальше.\n",
)
BOOK = "".join(SENTENCES[(3 * step + step // 4) % len(SENTENCES)] for step in range(40))


class VotesTest(unittest.TestCase):
    def test_branches_follow_the_book(self) -> None:
        line = TextLine.of(list("абвгабвдабеж"))
        votes = ContinuationVotes(line.index, line.alphabet)
        places = np.asarray([1, 5, 9])  # три места «аб»: дальше «вг», «вд» и «еж»
        found = votes.branches(places, np.ones(3), reach=3, count=2, floor=0.2)
        # «в» — два голоса из трёх; дальше ничья «г» и «д» — первым идёт символ с меньшим номером в алфавите («г»),
        # за ним в книге стоит «а»; третье место продолжается «еж», и книга кончается.
        self.assertEqual([branch.text for branch in found], ["вга", "еж"])
        self.assertEqual(found[0].strength, (2 / 3, 1 / 3, 1 / 3))
        self.assertEqual(found[1].strength, (1 / 3, 1 / 3))
        for branch in found:  # сила с расстоянием не растёт
            self.assertTrue(all(a >= b for a, b in zip(branch.strength, branch.strength[1:])))
        self.assertEqual(votes.branches(places, np.ones(3), reach=3, count=2, floor=0.5)[0].text, "в")  # ниже порога — обрыв
        self.assertEqual(votes.branches(np.asarray([11]), np.ones(1), reach=3, count=2, floor=0.1), [])  # конец книги
        self.assertEqual(votes.branches(places, np.zeros(3), reach=3, count=2, floor=0.1), [])


class BookMemoryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.folder = tempfile.TemporaryDirectory()
        path = Path(cls.folder.name) / "book.txt"
        path.write_text(BOOK, encoding="utf-8", newline="")
        with LOGGER.quiet():
            cls.memory = BookMemory.build(path, widths=(4, 2, 16), map_points=400)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.memory.release()
        cls.folder.cleanup()

    def test_levels(self) -> None:
        memory = self.memory
        self.assertEqual(memory.line.text(), BOOK.lower())  # каждый знак — символ, буквы — строчные
        self.assertIn("\n", memory.line.alphabet)
        self.assertEqual([level.width for level in memory.levels], [2, 4, 16])  # от узкого окна к широкому
        for level in memory.levels:
            self.assertLessEqual(level.points, 400)
            self.assertEqual(level.position_code.shape[0], memory.line.count)
            self.assertEqual(int(level.starts[-1]), memory.line.count)
            # Точка карты помнит код и место, где он стоит в книге.
            np.testing.assert_array_equal(level.position_code[level.point_position], level.point_code)
            self.assertEqual(len({tuple(cell) for cell in level.cells().tolist()}), level.points)
            for code in (0, level.distinct - 1):
                self.assertTrue(np.all(level.position_code[level.positions(code)] == code))
            self.assertGreater(level.memory.quality["same_label"], level.memory.quality["same_label_random"])
        self.assertEqual(memory.levels[0].covered(), 1.0)  # у окна 2 все коды поместились на карту
        self.assertEqual(memory.context(5, 4), list("дово"))

    def test_piece_of_the_book_continues_itself(self) -> None:
        """Кусок книги достраивается своим продолжением: на широком окне — уверенно и дальше, на узком — на пару символов."""
        sight = self.memory.see("Широкие детекторы видят даль")
        self.assertEqual("".join(sight.symbols[-4:]), "даль")
        narrow, middle, wide = sight.levels
        self.assertTrue(all(level.full and level.best == 1.0 and level.activation == 1.0 for level in sight.levels))
        self.assertEqual(wide.branches[0].text, "ний порядок, узк")  # 16 символов — дальность окна 16
        self.assertEqual(set(wide.branches[0].strength), {1.0})
        self.assertEqual(middle.branches[0].text, "ний ")
        self.assertLessEqual(len(narrow.branches[0].symbols), 2)
        for level, seen in zip(self.memory.levels, sight.levels):
            level, seen = seen, level  # seen — уровень памяти, level — его отклик
            self.assertGreater(level.lit_point.shape[0], 0)
            self.assertTrue(np.all(level.lit_value >= seen.lit_floor))
            self.assertAlmostEqual(float(level.lit_value.max()), 1.0, places=6)  # точка с этим кодом есть на карте

    def test_detectors_fire_from_lit_points(self) -> None:
        """Над каждой картой стоят детекторы статьи (§6.4); срабатывают те, у кого энергия зажжённых точек поля не ниже
        доли μ_d собственной энергии (§6.5); точка идёт в счёт детектора, если её сходство не ниже порога его слоя
        (TEXT_LAYER_ACTIVATION). Пороги слоёв — TEXT_DETECTOR_THRESHOLDS. Срабатывания сверены с прямым счётом по
        центрам и радиусам."""
        floor = float(settings.LADDER_DETECTOR_THRESHOLD)
        sight = self.memory.see("Широкие детекторы видят даль")
        fired_total = 0
        for level, seen in zip(self.memory.levels, sight.levels):
            detectors = level.detectors.detectors
            self.assertGreater(len(detectors), 0)
            self.assertEqual(level.fields.shape, (len(detectors), level.points))
            layers = np.asarray(level.detectors.layer_index)
            self.assertTrue(np.all(np.diff(layers) >= 0))  # детекторы идут по слоям
            thresholds = level.detectors.layer_thresholds
            self.assertTrue(set(thresholds) <= {float(value) for value in settings.TEXT_DETECTOR_THRESHOLDS})
            similarity = np.zeros(level.points)
            similarity[seen.lit_point] = seen.lit_value
            cells = level.cells().astype(np.float64)
            energy = np.asarray(level.memory.energies, dtype=np.float64)
            weight = np.where(energy >= float(settings.ACTIVATION_ENERGY_THRESHOLD), energy, 0.0)
            expected = []
            for number, detector in enumerate(detectors):
                own = thresholds[int(layers[number])]  # порог активации — порог слоя детектора
                activation = np.where(similarity >= own, similarity, 0.0)
                inside = np.hypot(cells[:, 0] - detector.center[0], cells[:, 1] - detector.center[1]) <= detector.radius
                value = float((activation[inside] * weight[inside]).sum() / detector.energy)
                if value >= floor:
                    expected.append((number, value))
            self.assertEqual(seen.fired_detector.tolist(), [number for number, _ in expected])
            np.testing.assert_allclose(seen.fired_level, [value for _, value in expected], rtol=1e-5)
            self.assertTrue(np.all(seen.lit_value >= level.lit_floor))
            fired_total += len(expected)
        self.assertGreater(fired_total, 0)  # кусок книги зажигает хотя бы один детектор
        foreign = self.memory.see("漢字漢字 漢字")
        self.assertTrue(all(level.fired_detector.shape[0] == 0 for level in foreign.levels))

    def test_detectors_can_be_switched_off(self) -> None:
        """TEXT_DETECTORS = false — память без детекторов: карты и достраивание те же, срабатываний нет."""
        path = Path(self.folder.name) / "book.txt"
        with settings.overridden({"TEXT_DETECTORS": False}), LOGGER.quiet():
            bare = BookMemory.build(path, widths=(4,), map_points=400)
        try:
            self.assertIsNone(bare.levels[0].detectors)
            mine, theirs = bare.see("окно вним").levels[0], self.memory.see("окно вним").levels[1]
            self.assertEqual(mine.fired_detector.shape[0], 0)
            self.assertEqual(mine.branches, theirs.branches)
            np.testing.assert_array_equal(mine.lit_point, theirs.lit_point)
        finally:
            bare.release()

    def test_window_of_one_symbol_has_a_map_without_layout(self) -> None:
        """Окно в один символ: у разных символов нет общих бит — карта без раскладки (частые первыми) и без детекторов;
        набранная буква зажигает одну точку и достраивается самой частой следующей буквой."""
        path = Path(self.folder.name) / "book.txt"
        with LOGGER.quiet():
            single = BookMemory.build(path, widths=(1,), map_points=400)
        try:
            level = single.levels[0]
            self.assertEqual(level.points, level.distinct)
            self.assertIsNone(level.detectors)
            self.assertEqual(len({tuple(cell) for cell in level.cells().tolist()}), level.points)
            places = (level.starts[1:] - level.starts[:-1])[level.point_code]
            side = int(level.memory.layout.width)
            number = level.cells()[:, 0] * side + level.cells()[:, 1]
            self.assertTrue(np.all(np.diff(places[np.argsort(number)]) <= 0))  # частые символы стоят первыми
            seen = single.see("к").levels[0]
            self.assertEqual((seen.lit_point.shape[0], seen.best, seen.fired_detector.shape[0]), (1, 1.0, 0))
            self.assertEqual(seen.voters, BOOK.lower().count("к"))
            after = [BOOK.lower()[at + 1] for at in range(len(BOOK) - 1) if BOOK.lower()[at] == "к"]
            self.assertEqual(seen.branches[0].symbols[0], max(sorted(set(after)), key=after.count))
        finally:
            single.release()

    def test_closeness_of_two_texts(self) -> None:
        """Близость двух текстов: на уровне сравниваются коды окон, которые кончаются в конце текстов (§2.2.4)."""
        found = self.memory.closeness("проверка", "прверка")
        self.assertEqual([level.width for level in found], [2, 4, 16])
        # Последние четыре символа одинаковы — узкие окна не видят пропавшей буквы; широкое теряет её биты.
        self.assertEqual([(level.first_ones, level.second_ones, level.shared) for level in found], [(3, 3, 3), (7, 7, 7), (21, 19, 19)])
        self.assertEqual([round(level.similarity, 3) for level in found], [1.0, 1.0, round(19 / (21 * 19) ** 0.5, 3)])
        self.assertTrue(all(level.similarity == 1.0 for level in self.memory.closeness("Проверка", "проверка")))  # регистр не важен
        self.assertTrue(all(level.similarity == 0.0 for level in self.memory.closeness("проверка", "")))
        # Другое слово с общими буквами ближе нуля, но дальше опечатки; без общих символов остаются только случайно
        # совпавшие биты разных символов (паразитные, §4.2.1).
        other = self.memory.closeness("проверка", "детектор")[-1].similarity
        self.assertTrue(0.0 < other < found[-1].similarity)
        self.assertTrue(all(level.similarity < 0.2 for level in self.memory.closeness("проверка", "шум")))

    def test_typed_part_of_unfilled_window_is_compared_exactly(self) -> None:
        """Правила «непечатаемые символы без бит» и «набранная часть незаполненного окна сравнивается точно» (оба
        выключены настройками): с первым место книги перед пробелом подходит по вхождению наравне с местом после него,
        и память предлагает пробел ещё раз; второе это исправляет — прощается только ненабранное."""
        text = BOOK.lower()
        path = Path(self.folder.name) / "book.txt"
        rules = {"TEXT_DETECTORS": False, "TEXT_BLANK_SYMBOL_BITS": False, "TEXT_UNFILLED_EXACT": True}
        with settings.overridden(rules), LOGGER.quiet():
            memory = BookMemory.build(path, widths=(16,), map_points=400)
        try:
            for word in ("детекторы", "раскладка", "окно"):
                typed = word + " "
                with settings.overridden(rules):
                    wide = memory.see(typed).levels[-1]
                self.assertFalse(wide.full)
                self.assertEqual((wide.best, wide.voters), (1.0, text.count(typed)))
                self.assertFalse(wide.branches[0].symbols[0].isspace())
                with settings.overridden({**rules, "TEXT_UNFILLED_EXACT": False}):  # чистое вхождение
                    loose = memory.see(typed).levels[-1]
                self.assertGreater(loose.voters, wide.voters)
                self.assertEqual(loose.branches[0].symbols[0], " ")
            # Без пробела в конце правило ничего не меняет.
            with settings.overridden(rules):
                exact = memory.see("раскладк").levels[-1]
            with settings.overridden({**rules, "TEXT_UNFILLED_EXACT": False}):
                loose = memory.see("раскладк").levels[-1]
            self.assertEqual((exact.voters, exact.branches), (loose.voters, loose.branches))
        finally:
            memory.release()
        # Как настроено сейчас: пробел — обычный символ, после него находятся только места, где он стоит.
        self.assertTrue(bool(settings.TEXT_BLANK_SYMBOL_BITS))
        usual = self.memory.see("детекторы ").levels[-1]
        self.assertEqual((usual.best, usual.voters), (1.0, text.count("детекторы ")))
        self.assertFalse(usual.branches[0].symbols[0].isspace())

    def test_unfinished_keyhole_is_compared_by_inclusion(self) -> None:
        """Пока набрано меньше ширины окна, все места книги, где стоит набранное, подходят одинаково (вхождение)."""
        sight = self.memory.see("ко")
        wide = sight.levels[-1]
        self.assertFalse(wide.full)
        self.assertEqual(wide.best, 1.0)
        self.assertEqual(wide.voters, BOOK.lower().count("ко"))
        self.assertEqual(wide.branches[0].symbols[0], "д")  # «код…» в книге чаще, чем «кол…» и «кон…»
        self.assertEqual([level.voters for level in sight.levels], [wide.voters] * 3)

    def test_foreign_text_gives_nothing(self) -> None:
        """Текст из символов, которых в книге нет, ничего не зажигает и ничем не достраивается."""
        sight = self.memory.see("漢字漢字 漢字")
        for level in sight.levels:
            self.assertEqual(level.lit_point.shape[0], 0)
            self.assertEqual(level.branches, ())
            self.assertEqual(level.voters, 0)
            self.assertEqual(level.activation, 0.0)
        empty = self.memory.see("")
        self.assertTrue(all(level.best == 0.0 and not level.branches for level in empty.levels))

    def test_case_and_line_breaks(self) -> None:
        """Регистр набранного не важен; перевод строки — набранный символ."""
        low, high = self.memory.see("окно вним"), self.memory.see("ОКНО ВНИМ")
        self.assertEqual([level.branches for level in low.levels], [level.branches for level in high.levels])
        after_break = self.memory.see("плоскости.\n")
        self.assertEqual(after_break.symbols[-1], "\n")
        self.assertEqual(after_break.levels[-1].best, 1.0)


if __name__ == "__main__":
    unittest.main()
