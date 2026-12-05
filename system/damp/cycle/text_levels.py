"""Этап 6 для текста: память книги по уровням — коды позиций, карта образцов и места образцов в книге (вне статьи по
способу кодирования; раскладка — §5, образцы — §7.1.7, активация карты — §6.1).

Замысел автора проекта (2026-12-05): «я скармливаю ему книгу, и потом ввожу в поле ввода в реальном времени текст… у
меня достраиваются ближайшие буквы/слоги/слова… уровни (буквы/слоги/слова) можно подсвечивать цветами от красного —
низший (узкий) до фиолетового — высший (широкие детекторы)… чтобы видеть активации точек на картах в реальном времени».

Уровень — ширина окна внимания (TEXT_KEYHOLE_WIDTHS; автор: «для начала берём окна 2, 4, 16, но через вариант "по карте
на каждую ширину — 1, 2, 4, 8, 16"»). У уровня:

    - код каждой позиции книги в своих координатах (damp.encoding.text_code.KeyholeTextCoder): слой шириной w видит
      последние w символов;
    - разные коды и места каждого в книге — по ним память отвечает, что стояло дальше;
    - карта: образцы кодов (похожие сливаются, частые — первыми, §7.1.7) раскладываются тем же Layout, что карты
      уровней зрения (MemoryMap, §5); точка карты помнит свой код и место в книге, где он встретился.

Детекторы над картами текста (этапы 4–5) здесь не строятся: достраиванию и показу зажжённых точек они не нужны.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from damp import settings
from damp.article_refs import CODE_SPACE_ACTIVATION, LAID_OUT_STRUCTURE, OUTSIDE_ARTICLE
from damp.decode.text_votes import Continuation, ContinuationVotes
from damp.encoding.elements import distinct_codes
from damp.encoding.text_code import KeyholeTextCoder
from damp.layout.glyph_map import LayoutGlyphMap
from damp.layout.level_memory import LevelMemory, MemoryMap
from damp.logging import LOGGER
from damp.stimuli.text import BookReader, TextLine, TextSymbols


@dataclass(frozen=True)
class TextLevel:
    """Уровень памяти книги: окно внимания шириной width, разные коды позиций, их места в книге и карта образцов."""

    width: int
    coder: KeyholeTextCoder
    codes: "np.ndarray"  # (D, ⌈L/8⌉) разные коды уровня
    ones: "np.ndarray"  # (D,) число единиц в каждом коде
    position_code: "np.ndarray"  # (N,) номер разного кода у каждой позиции книги
    order: "np.ndarray"  # (N,) позиции книги, собранные по коду
    starts: "np.ndarray"  # (D + 1,) начало позиций каждого кода в order
    memory: LevelMemory  # карта образцов (§5)
    point_code: "np.ndarray"  # (P,) номер разного кода у каждой точки карты (порядок точек раскладки)
    point_position: "np.ndarray"  # (P,) место в книге, где код точки встретился
    seconds: dict

    @property
    def name(self) -> str:
        return f"text{self.width}"

    @property
    def distinct(self) -> int:
        return int(self.codes.shape[0])

    @property
    def points(self) -> int:
        return int(self.point_code.shape[0])

    def positions(self, code: int) -> "np.ndarray":
        """Места в книге, где стоит разный код номер code."""
        return self.order[int(self.starts[code]) : int(self.starts[code + 1])]

    def covered(self) -> float:
        """Доля позиций книги, чей код есть на карте точкой (точно такой же)."""
        counts = np.diff(self.starts)
        return float(counts[np.unique(self.point_code)].sum()) / max(1, int(self.position_code.shape[0]))

    def cells(self) -> "np.ndarray":
        """Ячейки точек карты (y, x) в порядке точек раскладки."""
        return np.asarray(self.memory.layout.cells_array(), dtype=np.int64)

    @staticmethod
    def words(packed: "np.ndarray") -> "np.ndarray":
        """Коды 64-битными словами (строки × слов): общие биты считаются по словам, а не по байтам."""
        packed = np.ascontiguousarray(packed, dtype=np.uint8)
        spare = (-packed.shape[1]) % 8
        if spare:
            packed = np.concatenate([packed, np.zeros((packed.shape[0], spare), dtype=np.uint8)], axis=1)
        return np.ascontiguousarray(packed).view(np.uint64)

    def similarity(self, code: "np.ndarray", *, inclusion: bool = False) -> "np.ndarray":
        """Сходство кода code (1 × ⌈L/8⌉) с каждым разным кодом уровня; у пустого кода — нули.

        По умолчанию — косинусное (§2.2.4): общие биты к корню из произведения чисел единиц. inclusion — вхождение
        (§2.2.2: «to test whether a particular concept belong to a complex description»): общие биты к числу единиц
        кода code. Так сравнивается код окна внимания, которое ещё не заполнено набранным текстом: пустая часть окна —
        не сигнал, и набранное — часть того, что помнит код книги; иначе один набранный символ был бы ближе всего к
        месту книги, где этот символ стоит дважды подряд."""
        own = int(np.bitwise_count(code).sum())
        if own == 0:
            return np.zeros(self.distinct, dtype=np.float64)
        if "_words" not in self.__dict__:
            object.__setattr__(self, "_words", self.words(self.codes))
        shared = np.bitwise_count(self.__dict__["_words"] & self.words(code)).sum(axis=1, dtype=np.int64)
        if inclusion:
            return shared / float(own)
        return shared / np.sqrt(float(own) * np.maximum(self.ones, 1))


@dataclass(frozen=True)
class LevelSight:
    """Что уровень памяти сделал с набранным текстом: зажжённые точки карты (§6.1) и продолжения (§2.2.5, §8.2)."""

    width: int
    lit_point: "np.ndarray"  # (L,) зажжённые точки карты (порядок точек раскладки)
    lit_value: "np.ndarray"  # (L,) их активация a_j — сходство не ниже λ_a
    best: float  # наибольшее сходство кода курсора с кодами уровня
    activation: float  # оно же в долях от порога λ_a до единицы: 0 — у порога и ниже, 1 — код найден в книге точно
    full: bool  # заполнено ли окно внимания набранным текстом (иначе сходство — вхождение, §2.2.2)
    voters: int  # сколько мест книги голосовало за продолжение
    branches: tuple[Continuation, ...]  # продолжения от сильного к слабому


@dataclass(frozen=True)
class BookSight:
    """Отклик памяти книги на набранный текст: его символы и уровни от узкого окна к широкому."""

    symbols: tuple[str, ...]
    levels: tuple[LevelSight, ...]
    seconds: float


class BookMemory:
    """Память книги: строка символов и уровни (TextLevel) — по карте на каждую ширину окна внимания.

    Шаги строятся теми же классами, что уровни зрения: образцы — MemoryMap.samples (похожие коды сливаются, с пределом
    карты коды обходятся вразброс, частые — первыми), раскладка — MemoryMap.remember (тот же Layout; из кеша шагов,
    если такая карта уже была).
    """

    def __init__(self, line: TextLine, levels: Sequence[TextLevel]) -> None:
        if not levels:
            raise ValueError("нет ни одного уровня")
        self.line = line
        self.levels = tuple(levels)

    @staticmethod
    def widths() -> tuple[int, ...]:
        """Ширины окон внимания уровней по возрастанию (TEXT_KEYHOLE_WIDTHS)."""
        value = settings.TEXT_KEYHOLE_WIDTHS
        found = tuple(sorted({int(width) for width in (value if isinstance(value, (list, tuple)) else (value,))}))
        if not found or found[0] < 1:
            raise ValueError("TEXT_KEYHOLE_WIDTHS: нужна хотя бы одна ширина окна, не меньше 1")
        return found

    @classmethod
    def build(cls, path: str | Path | None = None, *, widths: Sequence[int] | None = None,
              map_points: int | None = None) -> "BookMemory":
        """Память книги path (None — TEXT_BOOK_PATH) с уровнями widths (None — TEXT_KEYHOLE_WIDTHS); map_points —
        предел точек карты уровня (None — TEXT_MAP_POINTS; у настройки "none" — без предела)."""
        started = time.perf_counter()
        line = BookReader.load(path)
        value = settings.TEXT_MAP_POINTS if map_points is None else map_points
        # Без предела — заведомо больше числа кодов, как у карт уровней зрения (CycleStep.map_limit).
        limit = int(settings.LADDER_DICTIONARY_MAX) if value is None else int(value)
        chosen = cls.widths() if widths is None else tuple(sorted({int(width) for width in widths}))
        mapper = MemoryMap()
        levels = [cls._level(line, width, limit, mapper) for width in chosen]
        memory = cls(line, levels)
        LOGGER.event(
            "text.book",
            section=OUTSIDE_ARTICLE,
            data={
                "book": line.name,
                "symbols": line.count,
                "alphabet": len(line.alphabet),
                "widths": [level.width for level in levels],
                "distinct_codes": [level.distinct for level in levels],
                "map_points": [level.points for level in levels],
                "covered": [level.covered() for level in levels],
                "same_symbol": [float(level.memory.quality.get("same_label", 0.0)) for level in levels],
                "seconds": time.perf_counter() - started,
                "note": "память книги: уровень — ширина окна внимания; у уровня коды позиций в своих координатах, их "
                "места в книге и карта образцов кодов тем же Layout (§5); covered — доля позиций книги, чей код есть на "
                "карте; same_symbol — доля соседних точек карты с одним и тем же последним символом",
            },
        )
        return memory

    @classmethod
    def _level(cls, line: TextLine, width: int, limit: int, mapper: MemoryMap) -> TextLevel:
        """Уровень шириной width: коды позиций, разные коды и их места, образцы и карта."""
        seconds: dict[str, float] = {}
        clock = time.perf_counter()
        coder = KeyholeTextCoder(
            width, code_length=int(settings.TEXT_KEYHOLE_CODE_LENGTH),
            detector_bits=bool(settings.TEXT_KEYHOLE_DETECTOR_BITS), seed=int(settings.TEXT_RANDOM_SEED),
        )
        name = f"text{int(width)}"
        packed = coder.encode(line.index, line.alphabet)
        coder.log(packed, name)
        codes, position_code = distinct_codes(packed)
        order = np.argsort(position_code, kind="stable").astype(np.int64)
        starts = np.concatenate([[0], np.cumsum(np.bincount(position_code, minlength=codes.shape[0]))]).astype(np.int64)
        seconds["codes"] = time.perf_counter() - clock
        clock = time.perf_counter()
        # Образцы карты: похожие коды сливаются к образцу, частые коды идут первыми; с пределом карты позиции обходятся
        # вразброс, чтобы редкие коды попали на карту со всей книги, а не с её начала.
        dictionary, visited = mapper.samples(
            packed, coder.code_length, np.zeros(line.count, dtype=np.int64), 1,
            merge_similarity=float(settings.TEXT_MERGE_SIMILARITY), max_points=limit,
            shuffle_seed=int(settings.TEXT_RANDOM_SEED) + int(width),
        )
        if dictionary.count < int(settings.LADDER_MAP_MIN_POINTS):
            raise RuntimeError(f"{name}: на карте {dictionary.count} точек — книга слишком мала для уровня")
        sample_position = np.asarray(visited, dtype=np.int64)[dictionary.rows]
        seconds["samples"] = time.perf_counter() - clock
        clock = time.perf_counter()
        # Подпись точки — её последний символ: по ней красится карта и меряется, собрались ли похожие коды рядом.
        memory = mapper.remember(dictionary, sample_position, line.index[sample_position].astype(np.int64), name)
        seconds["layout"] = time.perf_counter() - clock
        # Точка карты — образец словаря: позиция книги с тем же кодом (раскладка держит точки в своём порядке).
        sample = LayoutGlyphMap(memory.layout, dictionary.packed).rows
        if np.any(sample < 0):
            raise RuntimeError(f"{name}: у точки карты не нашёлся её образец")
        point_position = sample_position[sample]
        level = TextLevel(
            width=int(width), coder=coder, codes=np.ascontiguousarray(codes), ones=np.bitwise_count(codes).sum(axis=1).astype(np.int64),
            position_code=position_code.astype(np.int64), order=order, starts=starts, memory=memory,
            point_code=position_code[point_position].astype(np.int64), point_position=point_position, seconds=seconds,
        )
        LOGGER.event(
            "text.level",
            section=LAID_OUT_STRUCTURE,
            data={
                "name": name,
                "width": int(width),
                "positions": line.count,
                "distinct_codes": level.distinct,
                "single_codes": int(np.count_nonzero(np.diff(starts) == 1)),
                "map_points": level.points,
                "map_limit": limit,
                "grid": [int(memory.layout.height), int(memory.layout.width)],
                "covered": level.covered(),
                "same_symbol": float(memory.quality.get("same_label", 0.0)),
                "same_symbol_random": float(memory.quality.get("same_label_random", 0.0)),
                "lambda": float(memory.layout.lambda_threshold),
                "seconds": seconds,
                "note": "уровень памяти книги: образцы кодов позиций (частые — первыми, похожие слиты) разложены тем же "
                "Layout (§5); точка карты помнит код и место в книге; подпись точки — её последний символ",
            },
        )
        return level

    # ------------------------------------------------------------------ набранный текст
    def see(self, text: str, *, log: bool = False) -> BookSight:
        """Набранный текст через память книги: на каждом уровне код позиции курсора (последнего символа) зажигает
        похожие точки карты (§6.1: активация — сходство не ниже λ_a = TEXT_ACTIVATION_LAMBDA), а места книги с самыми
        похожими кодами голосуют за продолжение (ContinuationVotes; §2.2.5, §8.2). Сходство — косинусное (§2.2.4); пока
        набрано меньше ширины окна уровня — вхождение (§2.2.2, TextLevel.similarity).

        Голосуют места, чьё сходство не ниже λ_a и не ниже доли TEXT_VOTE_BAND от лучшего: ближайшие воспоминания, а не
        все зажжённые. Достраивается не дальше ширины окна уровня × TEXT_COMPLETE_REACH символов. Буквы приводятся к
        строчным, как в книге; пробел и перевод строки — набранные символы. log — записать итог событием text.see.
        """
        started = time.perf_counter()
        symbols = TextSymbols.split(TextSymbols.clean(text))
        threshold = float(settings.TEXT_ACTIVATION_LAMBDA)
        if "_votes" not in self.__dict__:
            self._votes = ContinuationVotes(self.line.index, self.line.alphabet)
        found = []
        for level in self.levels:
            full = len(symbols) >= level.width
            similarity = level.similarity(level.coder.last(symbols), inclusion=not full)
            best = float(similarity.max()) if similarity.size else 0.0
            at_points = similarity[level.point_code]
            lit = np.flatnonzero(at_points >= threshold)
            branches: list[Continuation] = []
            voters = 0
            if best >= threshold:
                chosen = np.flatnonzero(similarity >= max(threshold, best * float(settings.TEXT_VOTE_BAND)))
                counts = level.starts[chosen + 1] - level.starts[chosen]
                places = np.concatenate([level.positions(int(code)) for code in chosen.tolist()])
                voters = int(places.shape[0])
                branches = self._votes.branches(
                    places, np.repeat(similarity[chosen], counts),
                    reach=max(1, int(round(level.width * float(settings.TEXT_COMPLETE_REACH)))),
                    count=int(settings.TEXT_COMPLETE_BRANCHES), floor=float(settings.TEXT_COMPLETE_FLOOR),
                )
            found.append(LevelSight(
                width=level.width, lit_point=lit.astype(np.int64), lit_value=at_points[lit].astype(np.float32), best=best,
                activation=min(1.0, max(0.0, (best - threshold) / max(1e-9, 1.0 - threshold))), full=full,
                voters=voters, branches=tuple(branches),
            ))
        sight = BookSight(symbols=tuple(symbols), levels=tuple(found), seconds=time.perf_counter() - started)
        if log:
            LOGGER.event(
                "text.see",
                section=CODE_SPACE_ACTIVATION,
                data={
                    "symbols": len(symbols),
                    "tail": "".join(self.shown(symbol) for symbol in symbols[-24:]),
                    "levels": [
                        {"width": level.width, "points_lit": int(level.lit_point.shape[0]), "best": level.best,
                         "full": level.full, "voters": level.voters,
                         "continuation": "".join(self.shown(s) for s in level.branches[0].symbols) if level.branches else "",
                         "strength": [round(value, 3) for value in level.branches[0].strength] if level.branches else []}
                        for level in sight.levels
                    ],
                    "seconds": sight.seconds,
                    "note": "набранный текст: код позиции курсора на каждом уровне зажигает точки карты со сходством не "
                    "ниже λ_a (§6.1); места книги с ближайшими кодами голосуют за то, что стояло дальше (§2.2.5, §8.2)",
                },
            )
        return sight

    # ------------------------------------------------------------------ показ
    @staticmethod
    def shown(symbol: str) -> str:
        """Символ для показа: пробел, перевод строки и разрыв страницы — видимыми знаками."""
        return {" ": "␣", "\n": "⏎", "\f": "␌", "\t": "⇥"}.get(symbol, symbol)

    def context(self, position: int, width: int) -> list[str]:
        """Символы окна внимания шириной width, которое кончается на позиции position."""
        return self.line.symbols(max(0, int(position) - int(width) + 1), int(position) + 1)

    def release(self) -> None:
        """Освободить память видеокарты под раскладками уровней."""
        for level in self.levels:
            level.memory.release()
