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
        for level in sight.levels:
            self.assertGreater(level.lit_point.shape[0], 0)
            self.assertTrue(np.all(level.lit_value >= float(settings.TEXT_ACTIVATION_LAMBDA)))
            self.assertAlmostEqual(float(level.lit_value.max()), 1.0, places=6)  # точка с этим кодом есть на карте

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
