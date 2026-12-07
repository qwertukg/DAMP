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
Ширина окна не обязана быть степенью двойки или тройки (автор 2026-12-05: «можно сделать не ограниченно степенью
двойки и тройки, но по умолчанию они»): основание — наименьшее число, степенью которого является ширина (25 — слои
1, 5, 25; 64 — слои 1, 2, 4, …, 64); ширина, которая ничьей степенью не является, — два слоя, 1 и она сама (6, 10, 12).

Непечатаемые символы (автор 2026-12-05: «сделай чтобы не печатываемые символы не зажигали биты символа вообще. только
биты детекторов места зажигаются»). Пробел, перевод строки, табуляция и другие знаки без начертания бит символа не
дают (TEXT_BLANK_SYMBOL_BITS = false): от них в коде остаются только биты окон — детекторов места. Место такого символа
при этом занято: буквы за пробелом стоят на позицию дальше. У окна внимания биты окон выключены, поэтому там
непечатаемый символ не зажигает ничего.

Окна на весь текст (WholeTextCoder; автор 2026-12-05: «сделай окна на весь текст как в моем методе»). Второй режим
памяти книги (TEXT_WINDOWS = "text"): сетка окон лежит на тексте неподвижно, биты окон показывают место, уровень —
слои шириной до ширины уровня. Набранный текст примеряется к каждому месту книги (fitted).

Окна по центру позиции (CentredTextCoder; автор 2026-12-05: «включай» — после проверки на странице в браузере). Третий
режим (TEXT_WINDOWS = "centre"): слой шириной w стоит по центру позиции и видит ⌊w/2⌋ символов в каждую сторону; у
символов слева и справа свои наборы бит. Положение на сетке на код не влияет, набранный текст сверяется целиком.
"""
from __future__ import annotations

import math
import unicodedata
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from damp import settings
from damp.article_refs import OUTSIDE_ARTICLE
from damp.logging import LOGGER


BLANK_CATEGORIES = frozenset({"Zs", "Zl", "Zp", "Cc", "Cf"})  # пробелы, разделители строк, управляющие и невидимые знаки


def is_blank(symbol: str) -> bool:
    """Непечатаемый символ — знак без начертания: пробел, перевод строки, табуляция, разрыв страницы и другие знаки
    Юникода категорий Zs, Zl, Zp, Cc, Cf (судится по первому знаку символа)."""
    return not symbol or unicodedata.category(symbol[0]) in BLANK_CATEGORIES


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
        """Основание слоёв окна внимания по его ширине — наименьшее число, степенью которого она является: степень
        двойки — 2 (слои 1, 2, 4, …), степень тройки — 3 (слои 1, 3, 9, …), 25 — 5 (слои 1, 5, 25). Ширина, которая
        ничьей степенью не является (6, 10, 12), — основание она сама: два слоя, 1 и ширина. Ширина 1 — один слой;
        считается основанием 2."""
        if int(width) < 1:
            raise ValueError(f"ширина окна внимания — целое число не меньше 1, а не {width}")
        for base in range(2, int(width) + 1):
            if cls.widths_for(width, base)[-1] == int(width):
                return base
        return 2

    @classmethod
    def ending_shifts(cls, width: int) -> tuple[int, ...]:
        """Сдвиги слоёв окна внимания шириной width, при которых окно каждого слоя кончается на последнем символе.

        Окна слоя шириной w кончаются на третях «сдвиг + w + 2w·k»; конец окна внимания — 3·width, отсюда сдвиг
        (3·width − w) mod 2w. У слоёв 1, 2, 4, … это w третей (половина шага), у последнего — ноль; у слоёв 1, 3, 9, …
        — ноль у всех: несдвинутая сетка и так кончается на краю окна. Формула годится для любого основания."""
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
    family — имя набора в ключе вместо «symbol»: у окон по центру позиции (CentredTextCoder) у левой и правой стороны
    свои наборы — «left» и «right».
    """

    def __init__(self, code_length: int, depth: int, *, seed: int = 0, family: str = "symbol") -> None:
        if int(code_length) < int(depth) or int(depth) < 1:
            raise ValueError("длина кода не меньше числа бит символа, бит символа — хотя бы один")
        self.code_length = int(code_length)
        self.depth = int(depth)
        self.prefix = ("" if int(seed) == 0 else f"seed{int(seed)}/") + f"{family}/"
        self._known: dict[str, tuple[int, ...]] = {}

    def of(self, symbol: str) -> tuple[int, ...]:
        """Упорядоченный набор бит символа."""
        found = self._known.get(symbol)
        if found is None:
            taken: list[int] = []
            for number in range(self.depth):
                bit = int(math.floor(text_hash(f"{self.prefix}{number}/{symbol}") * self.code_length))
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
        blank_bits: дают ли биты символа непечатаемые символы (is_blank); None — TEXT_BLANK_SYMBOL_BITS. False — от
            пробела и перевода строки в коде остаются только биты окон.
    """

    def __init__(self, *, code_length: int, shifts: Sequence[int] | None = None, alphabet_skip: bool = True,
                 detector_bits: bool = True, seed: int = 0, base: int = 2, blank_bits: bool | None = None) -> None:
        if int(code_length) < 1:
            raise ValueError("длина кода должна быть положительной")
        self.code_length = int(code_length)
        self.shifts = None if shifts is None else tuple(int(value) for value in shifts)
        self.alphabet_skip = bool(alphabet_skip)
        self.detector_bits = bool(detector_bits)
        self.seed = int(seed)
        self.base = int(base)
        self.blank_bits = bool(settings.TEXT_BLANK_SYMBOL_BITS) if blank_bits is None else bool(blank_bits)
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
            if self.blank_bits or not is_blank(symbol):  # непечатаемый символ бит символа не даёт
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
        width: ширина окна внимания, символов; слои — степени наименьшего основания ширины (8 — слои 1, 2, 4, 8;
            27 — слои 1, 3, 9, 27; 25 — слои 1, 5, 25; 6 — слои 1, 6).
        code_length: длина кода, бит.
        detector_bits: ставить ли биты окон: в своих координатах они одинаковы у всех позиций.
        seed: зерно случайных бит.
        blank_bits: дают ли биты символа непечатаемые символы (is_blank); None — TEXT_BLANK_SYMBOL_BITS.
    """

    CHUNK = 32768  # позиций за один проход: плотная матрица «позиции × биты» строится кусками

    def __init__(self, width: int, *, code_length: int, detector_bits: bool = False, seed: int = 0,
                 blank_bits: bool | None = None) -> None:
        self.width = int(width)
        self.blank_bits = bool(settings.TEXT_BLANK_SYMBOL_BITS) if blank_bits is None else bool(blank_bits)
        self.code_length = int(code_length)
        self.detector_bits = bool(detector_bits)
        self.seed = int(seed)
        self.base = TextDetectorGrid.base_of(self.width)
        self.fields = TextDetectorGrid.widths_for(self.width, self.base)
        self.depth = len(self.fields)
        self.reference = TextCoder(
            code_length=self.code_length, shifts=TextDetectorGrid.ending_shifts(self.width), alphabet_skip=False,
            detector_bits=self.detector_bits, seed=self.seed, base=self.base, blank_bits=self.blank_bits,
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
        blank = "" if self.blank_bits else ",blank=0"  # непечатаемые символы без бит символа
        return f"keyhole-text(width={self.width},bits={self.code_length},detectors={int(self.detector_bits)},seed={self.seed}{base}{blank})"

    def encode(self, index: "np.ndarray", alphabet: Sequence[str]) -> "np.ndarray":
        """Коды всех позиций строки: index — номер символа алфавита у каждой позиции. Возвращает (позиций, ⌈L/8⌉)."""
        index = np.asarray(index, dtype=np.int64)
        table = self._symbols.table(alphabet)
        # Какие символы алфавита дают биты символа: непечатаемые — нет (TEXT_BLANK_SYMBOL_BITS).
        lit = np.asarray([self.blank_bits or not is_blank(symbol) for symbol in alphabet], dtype=bool)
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
                if not lit.all():
                    seen = lit[symbol]
                    rows, symbol = rows[seen], symbol[seen]
                for rank in range(layers):
                    bits[rows, table[symbol, rank]] = 1
            if self.constant.size:
                bits[:, self.constant] = 1
            packed[start:stop] = np.packbits(bits, axis=1)
        return packed

    def near_ones(self, index: "np.ndarray", alphabet: Sequence[str]) -> "np.ndarray":
        """Сколько в коде каждой позиции бит, зажжённых слоем не ниже r: (depth − 1, позиций), строка r − 1 — для r = 1 …
        depth − 1. Бит набора символа номер ρ зажигают только символы, которые видит слой ρ + 1, — чем номер выше,
        тем ближе символ к позиции: биты с ρ ≥ r ставят одни символы ближе ширины слоя (depth − r)-го по счёту.
        По ним незаполненное окно сравнивается точно (TextLevel.unfilled_similarity). Бит, который зажгли два
        источника, считается по старшему из них."""
        index = np.asarray(index, dtype=np.int64)
        table = self._symbols.table(alphabet)
        lit = np.asarray([self.blank_bits or not is_blank(symbol) for symbol in alphabet], dtype=bool)
        count = int(index.shape[0])
        found = np.zeros((max(0, self.depth - 1), count), dtype=np.uint16)
        if self.depth < 2:
            return found
        for start in range(0, count, self.CHUNK):
            stop = min(count, start + self.CHUNK)
            top = np.zeros((stop - start, self.code_length), dtype=np.uint8)  # старший номер бита набора + 1
            for rank in range(self.depth):  # по возрастанию: старший номер ложится последним
                for distance, layers in enumerate(self.layers_at):
                    first = max(start, distance)
                    if layers <= rank or first >= stop:
                        continue
                    rows = np.arange(first - start, stop - start)
                    symbol = index[first - distance : stop - distance]
                    if not lit.all():
                        seen = lit[symbol]
                        rows, symbol = rows[seen], symbol[seen]
                    top[rows, table[symbol, rank]] = rank + 1
            for level in range(1, self.depth):
                found[level - 1, start:stop] = np.count_nonzero(top > level, axis=1)
        return found

    def near_bits(self, symbols: Sequence[str], level: int) -> int:
        """Сколько в коде последней позиции строки symbols бит, зажжённых слоем не ниже level (как near_ones, для
        набранного текста)."""
        tail = list(symbols)[-self.width :]
        found: set[int] = set()
        for distance, symbol in enumerate(reversed(tail)):
            if self.blank_bits or not is_blank(symbol):
                found.update(self._symbols.of(symbol)[level : self.layers_at[distance]])
        return len(found)

    def exact_span(self, typed: int) -> int:
        """Сколько ближних позиций незаполненного окна сравнивается точно, когда набрано typed символов: ширина самого
        широкого слоя, который набранное заполняет целиком (набрано 5 при слоях 1, 2, 4, 8, 16 — ближние 4)."""
        return max(field for field in self.fields if field <= max(1, int(typed)))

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
                "blank_bits": self.blank_bits,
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


def hashed_bits(prefix: str, numbers: "np.ndarray", length: int) -> "np.ndarray":
    """Биты ключей «prefix + число» сразу для массива чисел — тот же хеш, что text_hash, посчитанный массивом
    (у длинного текста окон миллионы)."""
    state = 2166136261
    for char in prefix:
        state = ((state ^ ord(char)) * 16777619) & 0xFFFFFFFF
    numbers = np.asarray(numbers, dtype=np.int64)
    values = np.full(numbers.shape, state, dtype=np.uint64)
    low = np.uint64(0xFFFFFFFF)
    digits = np.ones(numbers.shape, dtype=np.int64)
    limit = 10
    while numbers.size and int(numbers.max()) >= limit:
        digits += numbers >= limit
        limit *= 10
    for count in range(1, int(digits.max()) + 1 if numbers.size else 1):
        chosen = np.flatnonzero(digits == count)
        if not chosen.size:
            continue
        part, number = values[chosen], numbers[chosen]
        for place in range(count - 1, -1, -1):
            digit = ((number // 10**place) % 10 + 48).astype(np.uint64)
            part = ((part ^ digit) * np.uint64(16777619)) & low
        values[chosen] = part
    values = ((values ^ (values >> np.uint64(16))) * np.uint64(0x7FEB352D)) & low
    values = ((values ^ (values >> np.uint64(15))) * np.uint64(0x846CA68B)) & low
    values = (values ^ (values >> np.uint64(16))) & low
    return np.floor(values.astype(np.float64) / 4294967296.0 * int(length)).astype(np.int64)


class WholeTextCoder:
    """Код позиции по методу автора: окна лежат на всём тексте, уровень — слои окон шириной до width.

    Автор 2026-12-05: «сделай окна на весь текст как в моем методе». Сетка окон неподвижна: окна слоя шириной w начинаются
    через 2w/3 символа от начала текста (перекрытие 1/3, без сдвигов) и не едут за позицией. Код позиции — первые k бит
    набора каждого символа, где k — число слоёв, на которых символ попал в накрывшие позицию окна, и — с place_bits —
    биты самих накрывших окон (место в тексте: у разных мест разные окна; автор 2026-12-05: «убери биты позиции» — по
    умолчанию их нет, TEXT_PLACE_BITS). Окно видит символы по обе стороны от позиции — сколько с
    какой стороны, зависит от того, как позиция легла на сетку. Слои — те же, что у окна внимания (степени наименьшего
    основания ширины уровня); правило алфавита не применяется: окно шириной до 32 символов алфавит книги не накрывает.

    Набранный текст места в книге не имеет. Он кодируется целиком так же, как книга (placed; автор 2026-12-05:
    «кодируется весь входящий текст и потом ищутся похожие коды в памяти»): у каждой его позиции — код для каждой фазы
    сетки, то есть для каждого способа, каким позиция может лечь на окна (фазы повторяются через period позиций).
    За краями набранного пусто; бит окон в этих кодах нет. Позиция в середине набранного видит соседей с обеих сторон,
    как место в книге, — её код совпадает с кодом места целиком; у краёв набранного код неполон.

    Args:
        width: ширина самого широкого слоя уровня, символов.
        code_length: длина кода, бит.
        seed: зерно случайных бит.
        blank_bits: дают ли биты символа непечатаемые символы (is_blank); None — TEXT_BLANK_SYMBOL_BITS.
        place_bits: ставить ли биты окон — место в тексте; None — TEXT_PLACE_BITS.
    """

    CHUNK = 16384  # позиций за один проход: плотная матрица «позиции × биты» строится кусками

    def __init__(self, width: int, *, code_length: int, seed: int = 0, blank_bits: bool | None = None,
                 place_bits: bool | None = None) -> None:
        self.width = int(width)
        self.code_length = int(code_length)
        self.seed = int(seed)
        self.blank_bits = bool(settings.TEXT_BLANK_SYMBOL_BITS) if blank_bits is None else bool(blank_bits)
        self.place_bits = bool(settings.TEXT_PLACE_BITS) if place_bits is None else bool(place_bits)
        self.base = TextDetectorGrid.base_of(self.width)
        self.fields = TextDetectorGrid.widths_for(self.width, self.base)
        self.depth = len(self.fields)
        self._prefix = "" if self.seed == 0 else f"seed{self.seed}/"
        self._symbols = SymbolBits(self.code_length, self.depth, seed=self.seed)
        # Фазы сетки: позиции p и p + Δ лежат на окнах слоя шириной w одинаково, когда 3Δ кратно 2w.
        self.period = 1
        for field in self.fields:
            self.period = math.lcm(self.period, 2 * field // math.gcd(3, 2 * field))
        # Сколько символов слева и справа от позиции видят накрывшие её окна слоя — для каждой фазы (вдали от краёв).
        far = self.period * (8 * self.width // self.period + 2) + np.arange(self.period, dtype=np.int64)
        left, right = [], []
        for field in self.fields:
            lower, upper = self._covering(field, far, 10**9)
            left.append(tuple(int(value) for value in far - self._span(field, lower, 10**12)[0]))
            right.append(tuple(int(value) for value in self._span(field, upper, 10**12)[1] - 1 - far))
        self.reach, self.reach_right = tuple(left), tuple(right)  # (слоёв, period)
        self.left = max(max(row) for row in left)  # дальше всего влево и вправо видит позиция при худшей фазе:
        self.right = max(max(row) for row in right)  # ближе к краю набранного код позиции неполон

    @property
    def row_bytes(self) -> int:
        return -(-self.code_length // 8)

    @property
    def signature(self) -> str:
        """Подпись способа для журнала."""
        blank = "" if self.blank_bits else ",blank=0"
        place = ",place=1" if self.place_bits else ""
        return f"whole-text(width={self.width},bits={self.code_length},seed={self.seed},base={self.base}{blank}{place})"

    # ------------------------------------------------------------------ сетка: расстояния в третях символа, как в TextDetectorGrid
    @staticmethod
    def _last_window(width: int, size: int) -> int:
        """Номер последнего окна слоя: первое окно, которое дошло до конца текста из size символов."""
        return max(0, -((3 * width - 3 * size) // (2 * width)))

    @staticmethod
    def _covering(width: int, positions: "np.ndarray", last: int) -> tuple["np.ndarray", "np.ndarray"]:
        """Номера окон слоя, накрывших позиции: одно окно либо два соседних в зоне перекрытия (нижний и верхний номер)."""
        centre = 6 * np.asarray(positions, dtype=np.int64) + 3  # удвоенная середина символа
        upper = np.minimum(centre // (4 * width), last)
        lower = np.minimum(np.maximum((centre - 6 * width) // (4 * width) + 1, 0), upper)
        return lower, upper

    @staticmethod
    def _span(width: int, numbers: "np.ndarray", size: int) -> tuple["np.ndarray", "np.ndarray"]:
        """Символы, которые накрывает окно номер number: с first по stop − 1."""
        start = 4 * width * np.asarray(numbers, dtype=np.int64)  # удвоенное начало окна
        first = np.maximum(0, -((3 - start) // 6))
        stop = np.minimum(size, -((3 - start - 6 * width) // 6))
        return first, stop

    def _layers(self, size: int) -> list[dict[str, "np.ndarray"]]:
        """Слои сетки на тексте из size символов: окна позиций, символы окон и биты окон."""
        positions = np.arange(size, dtype=np.int64)
        found = []
        for field in self.fields:
            last = self._last_window(field, size)
            numbers = np.arange(last + 1, dtype=np.int64)
            lower, upper = self._covering(field, positions, last)
            first, stop = self._span(field, numbers, size)
            bits = hashed_bits(f"{self._prefix}window/{field}/", 2 * field * numbers, self.code_length)
            found.append({"lower": lower.astype(np.int32), "upper": upper.astype(np.int32), "first": first, "stop": stop, "bits": bits})
        return found

    def encode(self, index: "np.ndarray", alphabet: Sequence[str]) -> "np.ndarray":
        """Коды всех позиций текста: index — номер символа алфавита у каждой позиции. Возвращает (позиций, ⌈L/8⌉)."""
        index = np.asarray(index, dtype=np.int64)
        size = int(index.shape[0])
        packed = np.zeros((size, self.row_bytes), dtype=np.uint8)
        if not size:
            return packed
        table = self._symbols.table(alphabet)
        lit = [self.blank_bits or not is_blank(symbol) for symbol in alphabet]
        layers = self._layers(size)
        # Сколько слоёв видят каждый символ алфавита у каждой позиции: окно видит символ, если между его краями символ
        # встретился хотя бы раз (счёт встреч до позиции).
        counts = np.zeros((len(alphabet), size), dtype=np.uint8)
        for symbol in range(len(alphabet)):
            if not lit[symbol]:
                continue
            met = np.concatenate([[0], np.cumsum(index == symbol, dtype=np.int32)])
            for layer in layers:
                has = met[layer["stop"]] > met[layer["first"]]
                counts[symbol] += has[layer["lower"]] | has[layer["upper"]]
        for start in range(0, size, self.CHUNK):
            stop = min(size, start + self.CHUNK)
            rows = np.arange(stop - start)
            bits = np.zeros((stop - start, self.code_length), dtype=np.uint8)
            for layer in layers if self.place_bits else ():  # биты окон — место в тексте
                bits[rows, layer["bits"][layer["lower"][start:stop]]] = 1
                bits[rows, layer["bits"][layer["upper"][start:stop]]] = 1
            for symbol in range(len(alphabet)):
                column = counts[symbol, start:stop]
                for rank in range(int(column.max())):
                    bits[column > rank, table[symbol, rank]] = 1
            packed[start:stop] = np.packbits(bits, axis=1)
        return packed

    def direct(self, symbols: Sequence[str], position: int) -> "np.ndarray":
        """Прямой расчёт кода позиции position (эталон быстрого пути): окна слоёв перебираются по одному, как в
        TextDetectorGrid, символы накрывших окон считаются по слоям."""
        cells = list(symbols)
        size = len(cells)
        ones: set[int] = set()
        counts: dict[str, int] = {}
        for field in self.fields:
            seen: set[str] = set()
            start = 0
            while True:
                end = start + 3 * field
                first, last = max(0, -((3 - 2 * start) // 6)), min(size, -((3 - 2 * end) // 6))
                if first <= position < last:
                    if self.place_bits:
                        ones.add(int(math.floor(text_hash(f"{self._prefix}window/{field}/{start}") * self.code_length)))
                    seen.update(cells[first:last])
                if end >= 3 * size:
                    break
                start += 2 * field
            for symbol in seen:
                counts[symbol] = counts.get(symbol, 0) + 1
        for symbol, count in counts.items():
            if self.blank_bits or not is_blank(symbol):
                ones.update(self._symbols.of(symbol)[:count])
        bits = np.zeros((1, self.code_length), dtype=np.uint8)
        bits[0, sorted(ones)] = 1
        return np.packbits(bits, axis=1)

    def encode_symbols(self, symbols: Sequence[str]) -> "np.ndarray":
        """Коды позиций строки из готовых символов — строка как отдельный текст, окна от её начала."""
        alphabet = sorted(set(symbols))
        number = {symbol: place for place, symbol in enumerate(alphabet)}
        return self.encode(np.asarray([number[symbol] for symbol in symbols], dtype=np.int64), alphabet)

    def last(self, symbols: Sequence[str]) -> "np.ndarray":
        """Код последней позиции строки symbols как отдельного текста (сравнение двух текстов): (1, ⌈L/8⌉)."""
        if not len(symbols):
            return np.zeros((1, self.row_bytes), dtype=np.uint8)
        return self.encode_symbols(list(symbols))[-1:]

    def placed(self, symbols: Sequence[str]) -> tuple["np.ndarray", "np.ndarray"]:
        """Набранный текст, закодированный целиком для каждой фазы сетки: коды (period, n, ⌈L/8⌉) и признак полноты (n,).

        Код [phase][i] — код позиции i набранного, лежи она на позиции книги с фазой phase: окна каждого слоя видят
        столько символов слева и справа, сколько видят у такой позиции в книге (reach, reach_right), но только из
        набранного — за его краями пусто; бит окон нет. Позиция полна, когда её окна при любой фазе не выходят за
        набранное: её код обязан совпасть с кодом места книги целиком; у неполной — входить в него."""
        tail = list(symbols)
        count = len(tail)
        codes = np.zeros((self.period, count, self.row_bytes), dtype=np.uint8)
        places = np.arange(count, dtype=np.int64)
        complete = (places >= self.left) & (places <= count - 1 - self.right)
        if not count:
            return codes, complete
        alphabet = sorted(set(tail))
        number = {symbol: place for place, symbol in enumerate(alphabet)}
        index = np.asarray([number[symbol] for symbol in tail], dtype=np.int64)
        met = np.zeros((len(alphabet), count + 1), dtype=np.int32)  # сколько раз символ встретился до позиции
        met[:, 1:] = np.cumsum(index[None, :] == np.arange(len(alphabet))[:, None], axis=1)
        seen = np.zeros((self.period, count, len(alphabet)), dtype=np.uint8)  # сколько слоёв видят символ
        for layer in range(self.depth):
            for phase in range(self.period):
                low = np.maximum(places - self.reach[layer][phase], 0)
                high = np.minimum(places + self.reach_right[layer][phase], count - 1) + 1
                seen[phase] += (met[:, high] > met[:, low]).T
        bits = np.zeros((self.period, count, self.code_length), dtype=np.uint8)
        for place, symbol in enumerate(alphabet):
            if not (self.blank_bits or not is_blank(symbol)):
                continue
            own = self._symbols.of(symbol)
            for rank in range(int(seen[:, :, place].max())):
                bits[seen[:, :, place] > rank, own[rank]] = 1
        return np.packbits(bits, axis=2), complete

    def fitted(self, symbols: Sequence[str]) -> "np.ndarray":
        """Коды последнего символа набранного для каждой фазы сетки: (period, ⌈L/8⌉) — слева набранное, справа пусто."""
        if not len(symbols):
            return np.zeros((self.period, self.row_bytes), dtype=np.uint8)
        return np.ascontiguousarray(self.placed(symbols)[0][:, -1, :])

    def log(self, packed: "np.ndarray", name: str) -> None:
        """Событие журнала о кодах уровня."""
        ones = np.bitwise_count(packed).sum(axis=1) if packed.shape[0] else np.zeros(0)
        LOGGER.event(
            "coding.text.whole",
            section=OUTSIDE_ARTICLE,
            data={
                "name": name,
                "width": self.width,
                "base": self.base,
                "fields": list(self.fields),
                "period": self.period,
                "positions": int(packed.shape[0]),
                "code_length": self.code_length,
                "ones_mean": float(ones.mean()) if ones.size else 0.0,
                "density": float(ones.mean()) / self.code_length if ones.size else 0.0,
                "method": self.signature,
                "place_bits": self.place_bits,
                "note": "код позиции по методу автора: окна лежат на всём тексте (перекрытие 1/3, без сдвигов), символ "
                "получает первые k бит своего набора, k — число слоёв, где он виден в накрывших окнах; биты самих окон "
                "(место в тексте) — по place_bits; уровень — слои шириной до width",
            },
        )


class CentredTextCoder:
    """Код позиции с окнами по центру позиции (TEXT_WINDOWS = "centre"; режим страницы в браузере по умолчанию).

    Автор 2026-12-05 («включай» — после проверки шагов): слой шириной w стоит по центру позиции и видит ⌊w/2⌋ символов
    в каждую сторону; положение на сетке текста на код не влияет — одинаковый кусок текста даёт одинаковый код в любом
    месте книги. Код позиции:

        - сам символ позиции — все биты своего набора (по биту на слой), набор «symbol»;
        - символ слева — первые k бит своего набора для левой стороны («left»), k — число слоёв, которые до него
          дотягиваются; у символа считается ближайшее к позиции вхождение с этой стороны;
        - символ справа — то же с набором «right».

    Свои наборы бит у сторон связывают символ с местом относительно позиции (§2.3.5: символ вместе с его позицией;
    продолжение, П.4–П.6: один признак в разных частях окна даёт разный вклад). Слои — те же, что у окна внимания
    (степени наименьшего основания ширины уровня). Набранный текст кодируется целиком так же (placed): за его краями
    пусто; позиция полна, когда её окна не выходят за набранное. Фаз сетки нет: period = 1.

    Движок страницы считает то же (client/browser/engine.js: gridCentre, sidedBits); сверка — tests/test_text_browser.py.

    Args:
        width: ширина самого широкого слоя уровня, символов.
        code_length: длина кода, бит.
        seed: зерно случайных бит.
        blank_bits: дают ли биты символа непечатаемые символы (is_blank); None — TEXT_BLANK_SYMBOL_BITS.
    """

    CHUNK = 16384  # позиций за один проход: плотная матрица «позиции × биты» строится кусками
    FAMILIES = ("symbol", "left", "right")  # наборы бит: сам символ позиции, символы слева, символы справа

    def __init__(self, width: int, *, code_length: int, seed: int = 0, blank_bits: bool | None = None) -> None:
        self.width = int(width)
        self.code_length = int(code_length)
        self.seed = int(seed)
        self.blank_bits = bool(settings.TEXT_BLANK_SYMBOL_BITS) if blank_bits is None else bool(blank_bits)
        self.base = TextDetectorGrid.base_of(self.width)
        self.fields = TextDetectorGrid.widths_for(self.width, self.base)
        self.depth = len(self.fields)
        self.radii = tuple(int(field) // 2 for field in self.fields)  # слой шириной w видит ⌊w/2⌋ символов в сторону
        self.most = self.radii[-1]
        # Сколько слоёв дотягиваются до символа на расстоянии d от позиции (d = 0 — сам символ позиции: все слои).
        self.within = tuple(sum(1 for radius in self.radii if radius >= distance) for distance in range(self.most + 1))
        self.period = 1
        self.reach = self.reach_right = tuple((radius,) for radius in self.radii)  # (слоёв, period), как у WholeTextCoder
        self.left = self.right = self.most
        self._symbols = {family: SymbolBits(self.code_length, self.depth, seed=self.seed, family=family) for family in self.FAMILIES}

    @property
    def row_bytes(self) -> int:
        return -(-self.code_length // 8)

    @property
    def signature(self) -> str:
        """Подпись способа для журнала."""
        blank = "" if self.blank_bits else ",blank=0"
        return f"centred-text(width={self.width},bits={self.code_length},seed={self.seed},base={self.base}{blank})"

    def encode(self, index: "np.ndarray", alphabet: Sequence[str]) -> "np.ndarray":
        """Коды всех позиций текста: index — номер символа алфавита у каждой позиции. Возвращает (позиций, ⌈L/8⌉)."""
        index = np.asarray(index, dtype=np.int64)
        size = int(index.shape[0])
        packed = np.zeros((size, self.row_bytes), dtype=np.uint8)
        if not size:
            return packed
        tables = {family: self._symbols[family].table(alphabet) for family in self.FAMILIES}
        lit = np.asarray([self.blank_bits or not is_blank(symbol) for symbol in alphabet], dtype=bool)
        for start in range(0, size, self.CHUNK):
            stop = min(size, start + self.CHUNK)
            places = np.arange(start, stop, dtype=np.int64)
            rows = np.arange(stop - start)
            bits = np.zeros((stop - start, self.code_length), dtype=np.uint8)
            own = index[start:stop]
            shown = lit[own]
            for rank in range(self.depth):
                bits[rows[shown], tables["symbol"][own[shown], rank]] = 1
            for family, step in (("left", -1), ("right", 1)):
                nearer: list["np.ndarray"] = []  # символы этой стороны на меньших расстояниях
                for distance in range(1, self.most + 1):
                    at = places + step * distance
                    inside = (at >= 0) & (at < size)
                    symbol = index[np.clip(at, 0, size - 1)]
                    first = inside.copy()  # ближайшее вхождение символа с этой стороны
                    for seen in nearer:
                        first &= seen != symbol
                    nearer.append(symbol)
                    first &= lit[symbol]
                    chosen = rows[first]
                    for rank in range(self.within[distance]):
                        bits[chosen, tables[family][symbol[first], rank]] = 1
            packed[start:stop] = np.packbits(bits, axis=1)
        return packed

    def direct(self, symbols: Sequence[str], position: int) -> "np.ndarray":
        """Прямой расчёт кода позиции position (эталон быстрого пути): символы перебираются по одному от позиции."""
        cells = list(symbols)
        size = len(cells)
        ones: set[int] = set()

        def light(family: str, symbol: str, count: int) -> None:
            if self.blank_bits or not is_blank(symbol):
                ones.update(self._symbols[family].of(symbol)[:count])

        light("symbol", cells[position], self.depth)
        for family, step in (("left", -1), ("right", 1)):
            seen: set[str] = set()
            for distance in range(1, self.most + 1):
                at = position + step * distance
                if not 0 <= at < size:
                    break
                if cells[at] not in seen:
                    seen.add(cells[at])
                    light(family, cells[at], self.within[distance])
        bits = np.zeros((1, self.code_length), dtype=np.uint8)
        bits[0, sorted(ones)] = 1
        return np.packbits(bits, axis=1)

    def encode_symbols(self, symbols: Sequence[str]) -> "np.ndarray":
        """Коды позиций строки из готовых символов — строка как отдельный текст: за её краями пусто."""
        alphabet = sorted(set(symbols))
        number = {symbol: place for place, symbol in enumerate(alphabet)}
        return self.encode(np.asarray([number[symbol] for symbol in symbols], dtype=np.int64), alphabet)

    def last(self, symbols: Sequence[str]) -> "np.ndarray":
        """Код последней позиции строки symbols как отдельного текста (сравнение двух текстов): (1, ⌈L/8⌉)."""
        if not len(symbols):
            return np.zeros((1, self.row_bytes), dtype=np.uint8)
        return self.encode_symbols(list(symbols)[-(self.most + 1) :])[-1:]

    def placed(self, symbols: Sequence[str]) -> tuple["np.ndarray", "np.ndarray"]:
        """Набранный текст, закодированный целиком: коды (1, n, ⌈L/8⌉) — фаза одна — и признак полноты (n,).

        Позиция полна, когда её окна не выходят за набранное: её код обязан совпасть с кодом места книги целиком; у
        неполной (ближе most символов к краю набранного) — входить в него."""
        tail = list(symbols)
        count = len(tail)
        places = np.arange(count, dtype=np.int64)
        complete = (places >= self.most) & (places <= count - 1 - self.most)
        if not count:
            return np.zeros((1, 0, self.row_bytes), dtype=np.uint8), complete
        return self.encode_symbols(tail)[None, :, :], complete

    def fitted(self, symbols: Sequence[str]) -> "np.ndarray":
        """Код последнего символа набранного: (1, ⌈L/8⌉) — слева набранное, справа пусто."""
        return self.last(symbols)

    def log(self, packed: "np.ndarray", name: str) -> None:
        """Событие журнала о кодах уровня."""
        ones = np.bitwise_count(packed).sum(axis=1) if packed.shape[0] else np.zeros(0)
        LOGGER.event(
            "coding.text.centred",
            section=OUTSIDE_ARTICLE,
            data={
                "name": name,
                "width": self.width,
                "base": self.base,
                "fields": list(self.fields),
                "radii": list(self.radii),
                "positions": int(packed.shape[0]),
                "code_length": self.code_length,
                "ones_mean": float(ones.mean()) if ones.size else 0.0,
                "density": float(ones.mean()) / self.code_length if ones.size else 0.0,
                "method": self.signature,
                "note": "код позиции с окнами по центру: слой шириной w видит ⌊w/2⌋ символов в каждую сторону; символ "
                "позиции — все биты своего набора, символ слева и справа — первые k бит набора своей стороны, k — число "
                "слоёв, которые до него дотягиваются (ближайшее вхождение с этой стороны)",
            },
        )
