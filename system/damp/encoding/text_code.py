"""Этап 2: код позиции текста — слои детекторов-окон и биты символов (вне статьи; метод автора проекта, 2026-12-05).

Метод (описание автора «Кодирование текста в DAMP» и его страница-демонстрация):

    - на строку символов наложены слои детекторов позиции — окна шириной 1, 2, 4, … символов; последний слой — одно
      окно на всю строку. Соседние окна слоя перекрываются на треть ширины (шаг 2w/3); слой можно сдвинуть целиком —
      сдвиг кратен трети символа;
    - у каждого окна — один случайный бит; у каждого типа символа — упорядоченный набор случайных бит, по одному на слой;
    - код позиции: биты всех окон, накрывших позицию, и первые k бит набора каждого символа, где k — число слоёв, на
      которых символ попал в накрывшие позицию окна (на слое символ считается один раз);
    - слои идут от узких к широким; как только одно накрывшее окно охватило весь алфавит строки, следующим идёт сразу
      последний слой;
    - всё объединяется операцией OR (§2.2.1); длина кода подбирается под среднюю плотность около 25 % (§2).

По статье здесь только детекторы с перекрытием и слои от ближнего порядка к дальнему (§4.1, §4.2, §4.5), случайный бит
детектора (§4.2.1) и объединение через OR; сам способ кодирования текста в статью не входит (там §2.3.5 и §7.1.4).
Это одномерный двойник кодера кругов (damp.encoding.circle_code): окно ↔ круг, бит окна ↔ бит позиции, биты символа ↔
биты угла, общие для всех мест.

Случайный бит — как в демонстрации: хеш ключа детектора или символа, умноженный на длину кода; поэтому код строки из
демонстрации совпадает с ней бит в бит (tests/test_text_code.py).

Окно внимания в своих координатах (KeyholeTextCoder; замысел дашборда, автор 2026-12-05). Чтобы одинаковый кусок
текста давал одинаковый код в любом месте книги, сетка окон ставится не на всю книгу, а на окно внимания (keyhole)
шириной W символов, которое кончается на позиции. Сдвиги слоёв выбраны так, что окно каждого слоя кончается там же:
слой шириной w видит последние w символов. Биты окон у всех позиций тогда одни и те же и в код не идут
(TEXT_KEYHOLE_DETECTOR_BITS), правило алфавита не применяется (алфавит строки — алфавит книги, окно в 16 символов его не
накрывает). Это тот же метод с одним выбором сдвигов; быстрый путь сверен с прямым расчётом бит в бит.

Основание слоёв (автор 2026-12-05: «у нас щас только степень 2. добавь детекторы степени 3. и их уровни 3, 9 и 27»).
Ширины слоёв растут не только вдвое (1, 2, 4, …), но и втрое (1, 3, 9, 27): основание — параметр сетки. У окна
внимания основание читается по его ширине: степень двойки — слои 1, 2, 4, …, степень тройки — слои 1, 3, 9, ….
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from damp import settings
from damp.article_refs import OUTSIDE_ARTICLE
from damp.logging import LOGGER


def text_hash(key: str) -> float:
    """Число в [0, 1) по ключу — хеш демонстрации автора (FNV-1a и перемешивание), 32 бита. Бит детектора или символа —
    это число, умноженное на длину кода: «заранее случайно выбранный» бит (§4.2.1), один и тот же для всех позиций."""
    value = 2166136261
    for char in key:
        value = ((value ^ ord(char)) * 16777619) & 0xFFFFFFFF
    value = ((value ^ (value >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
    value = ((value ^ (value >> 15)) * 0x846CA68B) & 0xFFFFFFFF
    return ((value ^ (value >> 16)) & 0xFFFFFFFF) / 4294967296.0


@dataclass(frozen=True)
class TextDetector:
    """Детектор позиции — окно слоя на строке (§4.1): ширина, место и символы, которые оно накрывает."""

    layer: int  # номер слоя: 0 — самый узкий
    width: int  # ширина окна, символов
    start: int  # начало окна, в третях символа (сетка метода считается в третях)
    first: int  # первый накрытый символ
    last: int  # символ за последним накрытым
    key: str  # ключ случайного бита окна


class TextDetectorGrid:
    """Слои детекторов позиции на строке из size символов (§4.2, §4.5): ширины 1, 2, 4, … до ширины не меньше строки;
    последний слой — одно окно на всю строку. Шаг слоя — 2/3 ширины окна: соседние окна перекрываются на треть.

    shifts — сдвиг каждого слоя в третях символа (0 … 2·ширина − 1); None — без сдвигов. Окно накрывает символ, если
    середина символа лежит внутри окна. base — во сколько раз слой шире предыдущего: 2 — ширины 1, 2, 4, … (метод
    автора), 3 — ширины 1, 3, 9, ….
    """

    BASES = (2, 3)  # основания слоёв: вдвое (метод автора) и втрое (автор 2026-12-05)

    def __init__(self, size: int, shifts: Sequence[int] | None = None, *, base: int = 2) -> None:
        if int(size) < 1:
            raise ValueError("в строке должен быть хотя бы один символ")
        self.size = int(size)
        self.base = int(base)
        self.widths = self.widths_for(self.size, self.base)
        shifts = tuple(0 for _ in self.widths) if shifts is None else tuple(int(value) for value in shifts)
        if len(shifts) != len(self.widths):
            raise ValueError(f"сдвигов должно быть по одному на слой ({len(self.widths)}), а не {len(shifts)}")
        for width, shift in zip(self.widths, shifts):
            if not 0 <= shift < 2 * width:
                raise ValueError(f"сдвиг слоя шириной {width} должен быть от 0 до {2 * width - 1} третей символа")
        self.shifts = shifts
        self.layers = tuple(self._layer(number, width, shift) for number, (width, shift) in enumerate(zip(self.widths, shifts)))
        self._first = tuple(np.asarray([d.first for d in layer], dtype=np.int64) for layer in self.layers)
        self._last = tuple(np.asarray([d.last for d in layer], dtype=np.int64) for layer in self.layers)

    @staticmethod
    def widths_for(size: int, base: int = 2) -> tuple[int, ...]:
        """Ширины слоёв для строки из size символов: от 1 в base раз шире до первой ширины не меньше строки."""
        if int(base) < 2:
            raise ValueError("основание слоёв — не меньше 2")
        widths = [1]
        while widths[-1] < int(size):
            widths.append(int(base) * widths[-1])
        return tuple(widths)

    @classmethod
    def base_of(cls, width: int) -> int:
        """Основание слоёв окна внимания по его ширине: степень двойки — 2 (слои 1, 2, 4, …), степень тройки — 3 (слои
        1, 3, 9, …). Ширина 1 — один слой при любом основании; считается основанием 2."""
        for base in cls.BASES:
            if cls.widths_for(width, base)[-1] == int(width):
                return base
        raise ValueError(f"ширина окна внимания — степень двойки (1, 2, 4, …) или тройки (3, 9, 27, …), а не {width}")

    @classmethod
    def ending_shifts(cls, width: int) -> tuple[int, ...]:
        """Сдвиги слоёв окна внимания шириной width, при которых окно каждого слоя кончается на последнем символе.

        Окна слоя шириной w кончаются на третях «сдвиг + w + 2w·k»; конец окна внимания — 3·width, отсюда сдвиг
        (3·width − w) mod 2w. У слоёв 1, 2, 4, … это w третей (половина шага), у последнего — ноль; у слоёв 1, 3, 9, …
        — ноль у всех: несдвинутая сетка и так кончается на краю окна."""
        widths = cls.widths_for(width, cls.base_of(width))
        return tuple((3 * int(width) - w) % (2 * w) for w in widths)

    def _layer(self, number: int, width: int, shift: int) -> tuple[TextDetector, ...]:
        """Окна слоя: начало первого — сдвиг минус шаг (у слоя без сдвига — ноль), дальше через шаг, пока окно не
        дойдёт до конца строки. Расстояния — в третях символа, середина символа i — 3i + 1.5."""
        stride = 2 * width
        found: list[TextDetector] = []
        start = 0 if shift == 0 else shift - stride
        while True:
            end = start + 3 * width
            first = max(0, -((3 - 2 * start) // 6))  # ⌈(start − 1.5) / 3⌉
            last = min(self.size, -((3 - 2 * end) // 6))  # ⌈(end − 1.5) / 3⌉
            found.append(TextDetector(layer=number, width=width, start=start, first=first, last=last,
                                      key=f"window/{width}/{start - shift}"))
            if end >= 3 * self.size:
                break
            start += stride
        return tuple(found)

    def active(self, layer: int, position: int) -> tuple[TextDetector, ...]:
        """Окна слоя layer, накрывшие позицию position (§4.1): в зоне перекрытия их два."""
        hits = np.flatnonzero((self._first[layer] <= position) & (position < self._last[layer]))
        return tuple(self.layers[layer][int(number)] for number in hits)


class SymbolBits:
    """Биты символов: у типа символа — упорядоченный набор из depth разных случайных бит, по одному на слой.

    Бит номер i символа — хеш ключа «symbol/i/символ», умноженный на длину кода; если бит уже занят этим же символом,
    берётся следующий свободный (как в демонстрации). Набор один и тот же для всех позиций и всех строк.
    """

    def __init__(self, code_length: int, depth: int, *, seed: int = 0) -> None:
        if int(code_length) < int(depth) or int(depth) < 1:
            raise ValueError("длина кода не меньше числа бит символа, бит символа — хотя бы один")
        self.code_length = int(code_length)
        self.depth = int(depth)
        self.prefix = "" if int(seed) == 0 else f"seed{int(seed)}/"
        self._known: dict[str, tuple[int, ...]] = {}

    def of(self, symbol: str) -> tuple[int, ...]:
        """Упорядоченный набор бит символа."""
        found = self._known.get(symbol)
        if found is None:
            taken: list[int] = []
            for number in range(self.depth):
                bit = int(math.floor(text_hash(f"{self.prefix}symbol/{number}/{symbol}") * self.code_length))
                while bit in taken:
                    bit = (bit + 1) % self.code_length
                taken.append(bit)
            found = self._known[symbol] = tuple(taken)
        return found

    def table(self, alphabet: Sequence[str]) -> "np.ndarray":
        """Наборы бит символов алфавита: (символов, depth)."""
        return np.asarray([self.of(symbol) for symbol in alphabet], dtype=np.int64).reshape(len(alphabet), self.depth)


@dataclass(frozen=True)
class TextSight:
    """Что увидел кодер на одной позиции: накрывшие окна всех пройденных слоёв, число слоёв у каждого символа и слой,
    после которого сработало правило алфавита (−1 — не сработало)."""

    detectors: tuple[TextDetector, ...]
    counts: dict[str, int]
    alphabet_layer: int

    @property
    def sources(self) -> int:
        """Сколько источников бит у позиции: окна и активации символов."""
        return len(self.detectors) + sum(self.counts.values())


class TextCoder:
    """Код позиции строки по методу автора — прямой расчёт, слой за слоем.

    Args:
        code_length: длина кода, бит.
        shifts: сдвиги слоёв в третях символа (по одному на слой строки); None — без сдвигов.
        alphabet_skip: правило алфавита — одно накрывшее окно охватило весь алфавит строки, следующим идёт последний слой.
        detector_bits: ставить ли биты окон; False — в код идут только биты символов.
        seed: зерно случайных бит (0 — ключи демонстрации автора).
        base: во сколько раз слой шире предыдущего: 2 — слои 1, 2, 4, … (метод автора), 3 — слои 1, 3, 9, ….
    """

    def __init__(self, *, code_length: int, shifts: Sequence[int] | None = None, alphabet_skip: bool = True,
                 detector_bits: bool = True, seed: int = 0, base: int = 2) -> None:
        if int(code_length) < 1:
            raise ValueError("длина кода должна быть положительной")
        self.code_length = int(code_length)
        self.shifts = None if shifts is None else tuple(int(value) for value in shifts)
        self.alphabet_skip = bool(alphabet_skip)
        self.detector_bits = bool(detector_bits)
        self.seed = int(seed)
        self.base = int(base)
        self._prefix = "" if self.seed == 0 else f"seed{self.seed}/"
        self._grids: dict[int, TextDetectorGrid] = {}
        self._symbols: dict[int, SymbolBits] = {}

    def grid(self, size: int) -> TextDetectorGrid:
        """Сетка окон для строки из size ячеек (строится один раз на длину)."""
        if size not in self._grids:
            self._grids[size] = TextDetectorGrid(size, self.shifts, base=self.base)
        return self._grids[size]

    def sight(self, cells: Sequence[str | None], position: int, *, alphabet: int | None = None) -> TextSight:
        """Окна и символы позиции position строки cells. Ячейка None — пустая: сигнала нет, бита нет (так стоит начало
        окна внимания, пока текста набрано меньше его ширины). alphabet — размер алфавита строки для правила алфавита;
        None — число разных символов самой строки."""
        grid = self.grid(len(cells))
        if alphabet is None:
            alphabet = len({cell for cell in cells if cell is not None})
        detectors: list[TextDetector] = []
        counts: dict[str, int] = {}
        final = len(grid.layers) - 1
        alphabet_layer = -1
        layer = 0
        while layer <= final:
            active = grid.active(layer, position)
            detectors.extend(active)
            seen = {cell for cell in cells[active[0].first : active[-1].last] if cell is not None}
            for symbol in seen:
                counts[symbol] = counts.get(symbol, 0) + 1
            covered = self.alphabet_skip and any(
                len({cell for cell in cells[d.first : d.last] if cell is not None}) == alphabet for d in active
            )
            if covered and layer < final:
                alphabet_layer = layer
                layer = final
            else:
                layer += 1
        return TextSight(detectors=tuple(detectors), counts=counts, alphabet_layer=alphabet_layer)

    def _symbol_bits(self, depth: int, length: int) -> SymbolBits:
        key = depth * 1_000_003 + length
        if key not in self._symbols:
            self._symbols[key] = SymbolBits(length, depth, seed=self.seed)
        return self._symbols[key]

    def ones(self, sight: TextSight, depth: int, *, length: int | None = None) -> "np.ndarray":
        """Номера единиц кода позиции по тому, что она увидела: биты окон и первые k бит каждого символа (OR, §2.2.1).
        depth — число слоёв строки (бит в наборе символа); length — длина кода (None — своя)."""
        length = self.code_length if length is None else int(length)
        symbols = self._symbol_bits(depth, length)
        found: list[int] = []
        if self.detector_bits:
            found.extend(int(math.floor(text_hash(self._prefix + d.key) * length)) for d in sight.detectors)
        for symbol, count in sight.counts.items():
            found.extend(symbols.of(symbol)[:count])
        return np.unique(np.asarray(found, dtype=np.int64))

    def sights(self, cells: Sequence[str | None], *, alphabet: int | None = None) -> list[TextSight]:
        """Что увидено на каждой позиции строки."""
        return [self.sight(cells, position, alphabet=alphabet) for position in range(len(cells))]

    def packed(self, sights: Sequence[TextSight], depth: int, *, length: int | None = None) -> "np.ndarray":
        """Коды позиций строками упакованных бит: (позиций, ⌈длина / 8⌉)."""
        length = self.code_length if length is None else int(length)
        bits = np.zeros((len(sights), length), dtype=np.uint8)
        for row, sight in enumerate(sights):
            bits[row, self.ones(sight, depth, length=length)] = 1
        return np.packbits(bits, axis=1)

    def encode(self, cells: Sequence[str | None], *, alphabet: int | None = None) -> "np.ndarray":
        """Коды всех позиций строки: (позиций, ⌈длина / 8⌉) упакованных бит."""
        sights = self.sights(cells, alphabet=alphabet)
        packed = self.packed(sights, len(self.grid(len(cells)).layers))
        ones = np.unpackbits(packed, axis=1, count=self.code_length).sum(axis=1)
        LOGGER.event(
            "coding.text",
            section=OUTSIDE_ARTICLE,
            data={
                "symbols": len(cells),
                "layers": len(self.grid(len(cells)).layers),
                "widths": list(self.grid(len(cells)).widths),
                "shifts": list(self.grid(len(cells)).shifts),
                "code_length": self.code_length,
                "density": float(ones.mean()) / self.code_length if len(cells) else 0.0,
                "detector_sources": float(np.mean([len(s.detectors) for s in sights])) if sights else 0.0,
                "symbol_sources": float(np.mean([sum(s.counts.values()) for s in sights])) if sights else 0.0,
                "skipped_positions": int(sum(1 for s in sights if s.alphabet_layer >= 0)),
                "note": "код позиции строки по методу автора проекта: биты накрывших окон всех слоёв и первые k бит "
                "каждого символа, k — число слоёв, где символ виден; OR (§2.2.1); перекрытие окон 1/3 (§4.1)",
            },
        )
        return packed

    @classmethod
    def fit_length(cls, cells: Sequence[str | None], *, target_density: float | None = None, **options) -> tuple[int, float]:
        """Длина кода строки под среднюю плотность target_density (None — TEXT_TARGET_DENSITY) и сама плотность.

        Как в демонстрации: ожидаемая длина — среднее число источников бит на позицию, делённое на −ln(1 − плотность);
        вокруг неё перебираются длины ±15 % (не меньше ±5) и берётся та, чья плотность ближе всего к заданной."""
        target = float(settings.TEXT_TARGET_DENSITY if target_density is None else target_density)
        probe = cls(code_length=1, **options)
        sights = probe.sights(cells)
        depth = len(probe.grid(len(cells)).layers)
        expected = int(math.floor(sum(s.sources for s in sights) / len(sights) / -math.log(1.0 - target) + 0.5))
        radius = max(5, int(math.ceil(expected * 0.15)))
        best_length, best_density, best_error = 0, 0.0, math.inf
        for length in range(max(4, depth, expected - radius), max(depth, expected + radius) + 1):
            ones = sum(int(probe.ones(sight, depth, length=length).shape[0]) for sight in sights)
            density = ones / (len(sights) * length)
            error = abs(density - target)
            if error < best_error:
                best_length, best_density, best_error = length, density, error
            if error < 1e-8:
                break
        return best_length, best_density


class KeyholeTextCoder:
    """Код позиции в своих координатах: окно внимания шириной width символов кончается на позиции (быстрый путь).

    Слой шириной w видит последние w символов (w = 1, 2, 4, …, width либо 1, 3, 9, …, width — основание слоёв читается
    по ширине окна, TextDetectorGrid.base_of); символ получает первые k бит своего набора, где k — число слоёв, которые
    его видят: текущий символ — все слои, предыдущий — на один меньше, и так далее вдвое (втрое) реже.
    То же, что TextCoder на строке из width ячеек со сдвигами TextDetectorGrid.ending_shifts на её последней позиции
    (reference), — сверено бит в бит.

    Args:
        width: ширина окна внимания, символов — степень двойки (слои 1, 2, 4, …) или тройки (слои 1, 3, 9, …).
        code_length: длина кода, бит.
        detector_bits: ставить ли биты окон: в своих координатах они одинаковы у всех позиций.
        seed: зерно случайных бит.
    """

    CHUNK = 32768  # позиций за один проход: плотная матрица «позиции × биты» строится кусками

    def __init__(self, width: int, *, code_length: int, detector_bits: bool = False, seed: int = 0) -> None:
        self.width = int(width)
        self.code_length = int(code_length)
        self.detector_bits = bool(detector_bits)
        self.seed = int(seed)
        self.base = TextDetectorGrid.base_of(self.width)
        self.fields = TextDetectorGrid.widths_for(self.width, self.base)
        self.depth = len(self.fields)
        self.reference = TextCoder(
            code_length=self.code_length, shifts=TextDetectorGrid.ending_shifts(self.width), alphabet_skip=False,
            detector_bits=self.detector_bits, seed=self.seed, base=self.base,
        )
        self._symbols = SymbolBits(self.code_length, self.depth, seed=self.seed)
        # Сколько слоёв видят символ на расстоянии d назад от позиции: слои шириной больше d.
        self.layers_at = tuple(sum(1 for field in self.fields if field > distance) for distance in range(self.width))
        grid = self.reference.grid(self.width)
        prefix = "" if self.seed == 0 else f"seed{self.seed}/"
        own = [d for layer in range(self.depth) for d in grid.active(layer, self.width - 1)]
        self.constant = np.unique(np.asarray(
            [int(math.floor(text_hash(prefix + d.key) * self.code_length)) for d in own], dtype=np.int64
        )) if self.detector_bits else np.zeros(0, dtype=np.int64)

    @property
    def row_bytes(self) -> int:
        return -(-self.code_length // 8)

    @property
    def signature(self) -> str:
        """Подпись способа для кеша и журнала."""
        base = "" if self.base == 2 else f",base={self.base}"  # у слоёв 1, 2, 4, … подпись прежняя
        return f"keyhole-text(width={self.width},bits={self.code_length},detectors={int(self.detector_bits)},seed={self.seed}{base})"

    def encode(self, index: "np.ndarray", alphabet: Sequence[str]) -> "np.ndarray":
        """Коды всех позиций строки: index — номер символа алфавита у каждой позиции. Возвращает (позиций, ⌈L/8⌉)."""
        index = np.asarray(index, dtype=np.int64)
        table = self._symbols.table(alphabet)
        count = int(index.shape[0])
        packed = np.zeros((count, self.row_bytes), dtype=np.uint8)
        for start in range(0, count, self.CHUNK):
            stop = min(count, start + self.CHUNK)
            bits = np.zeros((stop - start, self.code_length), dtype=np.uint8)
            for distance, layers in enumerate(self.layers_at):
                first = max(start, distance)  # у позиций ближе distance к началу строки такого символа нет
                if first >= stop:
                    continue
                rows = np.arange(first - start, stop - start)
                symbol = index[first - distance : stop - distance]
                for rank in range(layers):
                    bits[rows, table[symbol, rank]] = 1
            if self.constant.size:
                bits[:, self.constant] = 1
            packed[start:stop] = np.packbits(bits, axis=1)
        return packed

    def encode_symbols(self, symbols: Sequence[str]) -> "np.ndarray":
        """Коды позиций строки из готовых символов (набранный текст: символов может не быть в алфавите книги)."""
        alphabet = sorted(set(symbols))
        number = {symbol: place for place, symbol in enumerate(alphabet)}
        return self.encode(np.asarray([number[symbol] for symbol in symbols], dtype=np.int64), alphabet)

    def last(self, symbols: Sequence[str]) -> "np.ndarray":
        """Код последней позиции строки symbols — позиции курсора при наборе: (1, ⌈L/8⌉)."""
        tail = list(symbols)[-self.width :]
        if not tail:
            return np.zeros((1, self.row_bytes), dtype=np.uint8)
        return self.encode_symbols(tail)[-1:]

    def direct(self, symbols: Sequence[str], position: int) -> "np.ndarray":
        """Прямой расчёт кода позиции position (эталон быстрого пути): TextCoder на строке из width ячеек — окне
        внимания, которое кончается на позиции; ячейки до начала строки пусты."""
        cells: list[str | None] = [None] * self.width
        taken = list(symbols)[max(0, position - self.width + 1) : position + 1]
        cells[self.width - len(taken) :] = taken
        sight = self.reference.sight(cells, self.width - 1)
        return self.reference.packed([sight], self.depth)

    def log(self, packed: "np.ndarray", name: str) -> None:
        """Событие журнала о кодах уровня: плотность и число разных кодов."""
        ones = np.bitwise_count(packed).sum(axis=1) if packed.shape[0] else np.zeros(0)
        LOGGER.event(
            "coding.text.keyhole",
            section=OUTSIDE_ARTICLE,
            data={
                "name": name,
                "width": self.width,
                "base": self.base,
                "fields": list(self.fields),
                "positions": int(packed.shape[0]),
                "code_length": self.code_length,
                "ones_mean": float(ones.mean()) if ones.size else 0.0,
                "density": float(ones.mean()) / self.code_length if ones.size else 0.0,
                "method": self.signature,
                "note": "код позиции в своих координатах: окно внимания кончается на позиции, слой шириной w видит "
                "последние w символов; символ получает первые k бит своего набора, k — число слоёв, которые его видят "
                "(метод автора проекта со сдвигами слоёв «окно кончается на позиции»); биты окон постоянны",
            },
        )
