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

Над картой уровня строятся детекторы статьи (§6.4) — тем же классом, что над картами уровней зрения (LevelDetectors);
набранный текст зажигает точки карты, и по ним срабатывают детекторы (§6.5): уровень детектора — энергия зажжённых
точек его поля к его собственной энергии. Достраивание от детекторов не зависит: оно читает места книги по кодам;
эмбеддинги (этап 5) здесь не строятся.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from damp import settings
from damp.activation.level_detectors import LevelDetectors
from damp.article_refs import CODE_SPACE_ACTIVATION, DETECTOR_CONSTRUCTION, LAID_OUT_STRUCTURE, OUTSIDE_ARTICLE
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
    detectors: "LevelDetectors | None" = None  # детекторы над картой (§6.4); None — TEXT_DETECTORS выключен
    fields: object = None  # (детекторы × точки) вес точки в поле детектора: её энергия к энергии детектора (§6.5)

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

    def fire(self, activation: "np.ndarray") -> tuple["np.ndarray", "np.ndarray"]:
        """Сработавшие детекторы по активации точек карты (§6.5): уровень E(d) = Σ a_j · e_j / e_d по точкам поля детектора
        с энергией не ниже μ_e; детектор сработал, если E(d) ≥ μ_d (LADDER_DETECTOR_THRESHOLD). activation — a_j каждой
        точки (ноль — не зажжена). Возвращает номера детекторов (по слоям: слой 0 — самые широкие поля) и их уровни."""
        if self.fields is None:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)
        levels = np.asarray(self.fields @ np.asarray(activation, dtype=np.float64)).reshape(-1)
        fired = np.flatnonzero(levels >= float(settings.LADDER_DETECTOR_THRESHOLD))
        return fired.astype(np.int64), levels[fired].astype(np.float32)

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
    fired_detector: "np.ndarray"  # (R,) сработавшие детекторы карты (§6.5), номера по слоям
    fired_level: "np.ndarray"  # (R,) их уровни активации E(d) ≥ μ_d
    best: float  # наибольшее сходство кода курсора с кодами уровня
    activation: float  # оно же в долях от порога λ_a до единицы: 0 — у порога и ниже, 1 — код найден в книге точно
    full: bool  # заполнено ли окно внимания набранным текстом (иначе сходство — вхождение, §2.2.2)
    voters: int  # сколько мест книги голосовало за продолжение
    branches: tuple[Continuation, ...]  # продолжения от сильного к слабому


@dataclass(frozen=True)
class LevelCloseness:
    """Близость двух текстов на уровне: сравниваются коды окон внимания, которые кончаются в конце каждого текста."""

    width: int
    first_ones: int  # единиц в коде первого текста
    second_ones: int  # единиц в коде второго текста
    shared: int  # общих единиц
    similarity: float  # косинусное сходство кодов (§2.2.4)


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
        labels = line.index[sample_position].astype(np.int64)
        # Коды без единого общего бита (окно в один символ: бит на символ) раскладывать нечем — карта без раскладки.
        apart = int(dictionary.bits().sum(axis=0).max()) <= 1
        if apart:
            places = (starts[1:] - starts[:-1])[position_code[sample_position]]
            memory = cls._placed(mapper, dictionary, sample_position, labels, places, name)
        else:
            memory = mapper.remember(dictionary, sample_position, labels, name)
        seconds["layout"] = time.perf_counter() - clock
        # Точка карты — образец словаря: позиция книги с тем же кодом (раскладка держит точки в своём порядке).
        sample = LayoutGlyphMap(memory.layout, dictionary.packed).rows
        if np.any(sample < 0):
            raise RuntimeError(f"{name}: у точки карты не нашёлся её образец")
        point_position = sample_position[sample]
        clock = time.perf_counter()
        # Над картой без похожих точек детекторам не из чего собраться (§6.4.1: область похожих на центр точек).
        detectors, fields = cls._detectors(memory, name) if bool(settings.TEXT_DETECTORS) and not apart else (None, None)
        seconds["detectors"] = time.perf_counter() - clock
        level = TextLevel(
            width=int(width), coder=coder, codes=np.ascontiguousarray(codes), ones=np.bitwise_count(codes).sum(axis=1).astype(np.int64),
            position_code=position_code.astype(np.int64), order=order, starts=starts, memory=memory,
            point_code=position_code[point_position].astype(np.int64), point_position=point_position, seconds=seconds,
            detectors=detectors, fields=fields,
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
                "detectors": 0 if detectors is None else int(detectors.built),
                "lambda": float(memory.layout.lambda_threshold),
                "seconds": seconds,
                "note": "уровень памяти книги: образцы кодов позиций (частые — первыми, похожие слиты) разложены тем же "
                "Layout (§5); точка карты помнит код и место в книге; подпись точки — её последний символ",
            },
        )
        return level

    @staticmethod
    def _placed(mapper: MemoryMap, dictionary, rows: "np.ndarray", labels: "np.ndarray", places: "np.ndarray",  # noqa: ANN001
                name: str) -> LevelMemory:
        """Карта уровня, у которого никакие два кода не делят ни одного бита (окно в один символ), — без раскладки.

        Раскладка сводит вместе точки со сходством не ниже порога λ, а порог берётся квантилями попарных сходств (§5.5,
        §7.1.7); здесь сходство любых двух точек — ноль: порога нет, и ни одна перестановка энергию не меняет. Точки
        ставятся в плотный квадрат строка за строкой, частые коды первыми (places — сколько мест книги у кода точки);
        энергии точек — тем же счётом, что у разложенных карт (§5.7). Вне статьи: порядок точек — наш."""
        from damp.decode.map_quality import LabelMapQuality

        bits = dictionary.bits()
        side = int(np.ceil(np.sqrt(dictionary.count)))
        cells = np.stack(np.divmod(np.arange(dictionary.count), side), axis=1)
        layout = mapper.restore(bits, labels, cells, side, 1.0, None)
        # Раскладка держит точки в своём порядке: образец каждой точки — по её коду.
        sample = LayoutGlyphMap(layout, dictionary.packed).rows
        rank = np.empty(dictionary.count, dtype=np.int64)
        rank[np.argsort(-np.asarray(places), kind="stable")] = np.arange(dictionary.count)
        layout.restore_positions([(int(y), int(x)) for y, x in cells[rank[sample]].tolist()])
        energies = [float(value) for value in layout.point_energies(settings.ACTIVATION_POINT_ENERGY_RADIUS)]
        LOGGER.event(
            "text.level.placed",
            section=OUTSIDE_ARTICLE,
            data={"name": name, "points": dictionary.count, "grid": [int(layout.height), int(layout.width)],
                  "note": "у кодов уровня нет общих бит: сходство любых двух точек — ноль, раскладывать нечем; точки стоят "
                  "подряд, частые первыми; детекторы над такой картой не строятся"},
        )
        return LevelMemory(layout=layout, dictionary=dictionary, rows=np.asarray(rows), quality=LabelMapQuality().measure(layout),
                           name=name, energies=energies)

    @staticmethod
    def _detectors(memory: LevelMemory, name: str):  # noqa: ANN205
        """Детекторы над картой уровня (§6.4, §7.1.10) — LevelDetectors, из кеша шагов, если такая карта уже была, — и
        поля детекторов для срабатывания (§6.5): разрежённая матрица «детекторы × точки» с весом e_j / e_d у точек поля,
        чья энергия не ниже μ_e (ACTIVATION_ENERGY_THRESHOLD). Пороги слоёв λ_d — как у карт уровней зрения: равные шаги
        между квантилями сходств кодов карты (LADDER_HIERARCHY_LAYERS, LADDER_HIERARCHY_THRESHOLDS)."""
        from scipy.sparse import csr_matrix

        found = LevelDetectors.build(memory)
        ordered = found.detectors  # по слоям: слой 0 — самый низкий порог λ_d, самые широкие поля
        cells = np.asarray(memory.layout.cells_array(), dtype=np.float64)
        energy = np.asarray(memory.energies, dtype=np.float64)
        weight = np.where(energy >= float(settings.ACTIVATION_ENERGY_THRESHOLD), energy, 0.0)
        centre = np.asarray([d.center for d in ordered], dtype=np.float64).reshape(-1, 2)
        radius = np.asarray([d.radius for d in ordered], dtype=np.float64)
        own = np.maximum(np.asarray([d.energy for d in ordered], dtype=np.float64), 1e-12)
        # Поле детектора — точки не дальше радиуса от центра; правило то же, что в LevelDetectors.dominance.
        inside = np.hypot(cells[:, None, 0] - centre[None, :, 0], cells[:, None, 1] - centre[None, :, 1]) <= radius[None, :]
        columns, rows = np.nonzero(inside)
        fields = csr_matrix((weight[columns] / own[rows], (rows, columns)), shape=(len(ordered), cells.shape[0]))
        LOGGER.event(
            "text.detectors",
            section=DETECTOR_CONSTRUCTION,
            data={
                "name": name,
                "detectors": int(found.built),
                "layer_thresholds": [float(value) for value in found.layer_thresholds],
                "detectors_per_layer": np.bincount(found.layer_index, minlength=len(found.layer_thresholds)).tolist(),
                "radius_median": float(np.median(radius)),
                "radius_max": float(radius.max()),
                "points_in_field_median": float(np.median(inside.sum(axis=0))),
                "note": "детекторы статьи над картой уровня текста (§6.4) тем же LevelDetectors, что над картами зрения; "
                "поля — точки не дальше радиуса от центра; срабатывание — E(d) = Σ a_j·e_j / e_d ≥ μ_d (§6.5)",
            },
        )
        return found, fields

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
            fired_detector, fired_level = level.fire(np.where(at_points >= threshold, at_points, 0.0))
            found.append(LevelSight(
                width=level.width, lit_point=lit.astype(np.int64), lit_value=at_points[lit].astype(np.float32), best=best,
                fired_detector=fired_detector, fired_level=fired_level,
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
                         "full": level.full, "voters": level.voters, "detectors_fired": int(level.fired_detector.shape[0]),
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

    def closeness(self, first: str, second: str) -> tuple[LevelCloseness, ...]:
        """Близость двух текстов по уровням (автор 2026-12-05: «добавь возможность сравнения близости двух текстов»).

        На каждом уровне сравниваются коды окон внимания, которые кончаются в конце текстов: окно шириной W видит
        последние W символов каждого — так же память смотрит на набранный текст (see). Сходство — косинусное (§2.2.4):
        общие единицы к корню из произведения чисел единиц; у пустого текста кода нет — сходство ноль. Тексты приводятся
        к виду книги, как набранный текст (TextSymbols.clean). Книга в счёте не участвует — только кодеры уровней."""
        one, two = (TextSymbols.split(TextSymbols.clean(text)) for text in (first, second))
        found = []
        for level in self.levels:
            mine, theirs = level.coder.last(one)[0], level.coder.last(two)[0]
            ones = int(np.bitwise_count(mine).sum()), int(np.bitwise_count(theirs).sum())
            shared = int(np.bitwise_count(mine & theirs).sum())
            similarity = shared / float(ones[0] * ones[1]) ** 0.5 if ones[0] and ones[1] else 0.0
            found.append(LevelCloseness(width=level.width, first_ones=ones[0], second_ones=ones[1], shared=shared,
                                        similarity=float(similarity)))
        return tuple(found)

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
            if level.detectors is not None:
                level.detectors.release()
            level.memory.release()
