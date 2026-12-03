"""Этап 2: первичный код атома кругами на картинке (вне статьи; замысел автора проекта 2026-12-03).

Детекторы — круги на картинке 28×28 (как круги места §4.3, но на самой картинке), уровнями сверху вниз (автор
2026-12-03: «самый высокий уровень — 0, потом спускаемся всё ниже»):

    - уровень 0 (высший) — один круг, описанный вокруг всей картинки; каждый круг делится на 4 (его квадрат — на 2×2,
      круг описан вокруг своей четверти): четыре круга уровня ниже сходятся в центре родителя, соседние круги уровня
      перекрываются на 1 − 1/√2 ≈ 29.3 % диаметра (по диагонали касаются);
    - уровней — до уровня, чей круг ещё накрывает целый пиксель (r ≥ √2 / 2), и ещё CIRCLE_EXTRA_LAYERS ниже; нижний
      уровень — круги атомов;
    - CIRCLE_ANGLE_DETECTORS = "halving" (автор 2026-12-03): детекторы угла только на круге нижнего уровня, слоями, как
      круги, но в одном измерении — слой делится на 2: 180°, 90°, 45° … до первого не шире CIRCLE_ANGLE_STEP (2.8° при
      3°); каждый сработавший ставит 1 бит угла — у близких углов общие широкие детекторы (дальний порядок, §4.5);
      бит детектора угла общий для всех мест (одинаковый угол в разных местах — одинаковые биты); бит позиции — по
      одному на каждый уровень кругов цепочки. "flat" — прежнее, ниже:
    - угол круга — средний угол векторных палок середины линии, чьи центры внутри круга (RawMidline; вес — длина палки,
      направление без стрелки — среднее по удвоенным углам), 0…CIRCLE_ANGLE_PERIOD; палок нет — у круга нет сигнала;
    - на каждом круге детекторы угла через CIRCLE_ANGLE_STEP (на 180° через 3° — 60): срабатывает тот, в чей участок
      попал угол круга; у каждого детектора свои случайные биты из CIRCLE_CODE_LENGTH (биты угла), у каждого круга —
      свои случайные биты из тех же (биты позиции, общие для его детекторов угла; позиция абсолютная). Слой k ставит
      1 + k · CIRCLE_LAYER_BITS_STEP бит угла и столько же бит позиции (автор 2026-12-03: «если 0 уровень имел 1
      случайный бит, то 1 уровень имеет 2 случайных бита»);
    - атом — круг последнего слоя с сигналом. Его код — биты сработавших детекторов цепочки: сам круг и все его предки
      до слоя 0. При CIRCLE_NEIGHBOURS — ещё прилипающие соседи своего слоя (до 8: 4 перекрываются, 4 касаются), у
      каждого соседа — детектор своего угла; сосед без сигнала бита не даёт (автор 2026-12-03: «соседей теперь не
      берём» — выключено).

Близкие атомы проходят через одни и те же крупные круги — у них общие биты позиции и угла крупных слоёв; чем ближе,
тем глубже общая часть цепочки.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from damp import settings
from damp.article_refs import OUTSIDE_ARTICLE
from damp.logging import LOGGER
from damp.stimuli.raw_midline import MidlineSticks, RawMidline


@dataclass(frozen=True)
class CircleLayer:
    """Слой кругов: сетка n × n клеток картинки, круг описан вокруг своей клетки. Центры — (y, x) в пикселях (центр
    пикселя — целое), номер круга — j · n + i (j — строка, i — столбец)."""

    number: int
    grid: int
    radius: float
    centres: "np.ndarray"  # (n², 2)


@dataclass(frozen=True)
class CircleSight:
    """Что кодер кругов увидел на картинке: палки середины линии, угол каждого круга по слоям (NaN — нет сигнала),
    атомы (клетка последнего слоя: строка, столбец) и их коды (упакованы по 8 бит)."""

    sticks: MidlineSticks
    angles: "tuple[np.ndarray, ...]"  # по слою: (n²,) угол круга либо NaN
    weights: "tuple[np.ndarray, ...]"  # по слою: (n²,) суммарная длина палок в круге
    atom_cells: "np.ndarray"  # (A, 2) строка j и столбец i клетки атома в последнем слое
    packed: "np.ndarray"  # (A, ⌈L/8⌉)
    code_length: int

    @property
    def count(self) -> int:
        return int(self.atom_cells.shape[0])


class CircleAngleCoder:
    """Код атома кругами (вне статьи; замысел автора 2026-12-03): слои кругов на картинке, детекторы угла на каждом
    круге, бит угла детектора и бит позиции круга, цепочка предков и прилипающие соседи. Подробно — в описании модуля.

    Args:
        side: сторона картинки, пикселей.
        code_length: длина кода атома, бит.
        angle_step: ширина участка угла одного детектора, градусов.
        angle_period: круг угла (180 — без стрелки).
        extra_layers: сколько уровней после последнего, чей круг ещё накрывает пиксель (если atom_stick не задан).
        atom_stick: длина палки, пикс (автор 2026-12-03: «накрывать не пиксели, а палки»; «атом — последний, что
            накрывает палку»): нижний уровень — последний, у чьего круга диаметр не меньше atom_stick; extra_layers тогда
            не используется. None — прежнее правило по пикселю.
        neighbours: зажигают ли биты прилипающие соседи.
        position_bits: ставит ли зажжённый детектор бит позиции своего круга.
        seed: зерно случайных бит.
        midline: середина линии (палки).
        layer_bits_step: на сколько случайных бит больше у каждого следующего (более низкого) уровня: детектор
            уровня k ставит 1 + k · layer_bits_step бит угла, круг уровня k — столько же бит позиции (автор 2026-12-03:
            «если 0 уровень имел 1 случайный бит, то 1 уровень имеет 2 случайных бита»).
        angle_detectors: "flat" — на каждом круге каждого уровня детекторы угла шириной angle_step; "halving" —
            детекторы угла только на круге нижнего уровня (атома), слоями, как круги, но в одном измерении — каждый слой
            делится на 2: ширина angle_period / 2^j, до первого слоя не шире angle_step (на 180° и 3° — 180°, 90° … 2.8°,
            7 слоёв); каждый сработавший ставит 1 бит угла (автор 2026-12-03).
        place_overlap, angle_overlap: перекрытие детекторов позиции (кругов) и угла — доля ширины детектора, общая с
            соседним (как у детекторов проекта): ширина = шаг / (1 − перекрытие). place_overlap None — прежнее: круг
            описан вокруг своей клетки (перекрытие 1 − 1/√2 только геометрическое), бит позиции даёт один круг уровня —
            тот, в чьей клетке точка; число — у круга диаметр = клетка / (1 − place_overlap), бит позиции дают ВСЕ
            круги уровня, в которые попала точка. angle_overlap None — детекторы угла стыкуются без перекрытия; число —
            у детектора угла "halving" ширина = шаг слоя / (1 − angle_overlap), угол у границы зажигает два детектора
            слоя (автор 2026-12-03: «сделай обоим перекрытие по 1/3», затем «перекрытие позиции сделай 50%»). Число
            уровней от перекрытия не зависит: правило глубины считается по клетке (круг, описанный вокруг клетки).
        place_skip: сколько нижних уровней не ставят бит позиции (0 — все уровни). Автор 2026-12-03: «угол берём для
            самых-самых низких (красных), а позицию начинаем брать не с 6, а с 5» — place_skip = 1: угол — на кругах
            нижнего уровня (атомов), биты позиции — круги уровней 0 … предпоследний.
    """

    def __init__(self, *, side: int, code_length: int, angle_step: float, angle_period: float, extra_layers: int,
                 atom_stick: "float | None" = None, atom_nearest: bool = False,
                 neighbours: bool, position_bits: bool, seed: int, midline: RawMidline, layer_bits_step: int = 0,
                 angle_detectors: str = "flat", place_overlap: "float | None" = None,
                 angle_overlap: "float | None" = None, place_skip: int = 0) -> None:
        self.side = int(side)
        self.code_length = int(code_length)
        self.angle_step = float(angle_step)
        self.angle_period = float(angle_period)
        self.neighbours = bool(neighbours)
        self.position_bits = bool(position_bits)
        self.seed = int(seed)
        self.midline = midline
        self.layer_bits_step = int(layer_bits_step)
        self.angle_detectors = str(angle_detectors)
        self.place_overlap = None if place_overlap is None else float(place_overlap)
        self.angle_overlap = None if angle_overlap is None else float(angle_overlap)
        for name, value in (("CIRCLE_PLACE_OVERLAP", self.place_overlap), ("CIRCLE_ANGLE_OVERLAP", self.angle_overlap)):
            if value is not None and not 0.0 <= value < 1.0:
                raise ValueError(f"{name} должен быть в [0, 1)")
        if (self.place_overlap is not None or self.angle_overlap is not None) and (self.angle_detectors != "halving" or self.neighbours):
            raise ValueError("перекрытия CIRCLE_*_OVERLAP — только с CIRCLE_ANGLE_DETECTORS = halving и без соседей")
        if self.angle_detectors not in ("flat", "halving"):
            raise ValueError(f"CIRCLE_ANGLE_DETECTORS: flat либо halving, а не {self.angle_detectors!r}")
        if self.layer_bits_step < 0:
            raise ValueError("CIRCLE_LAYER_BITS_STEP не может быть отрицательным")
        self.bins = int(round(self.angle_period / self.angle_step))
        if self.bins < 1 or abs(self.bins * self.angle_step - self.angle_period) > 1e-9:
            raise ValueError("CIRCLE_ANGLE_PERIOD должен делиться на CIRCLE_ANGLE_STEP нацело")
        self.atom_stick = None if atom_stick is None else float(atom_stick)
        self.atom_nearest = bool(atom_nearest)  # палка — одному кругу нижнего уровня, ближайшему (CIRCLE_ATOM_NEAREST)
        last = 0
        if self.atom_stick is not None:
            # Нижний уровень (атом) — последний, чей круг ещё вмещает палку длины atom_stick: диаметр ≥ atom_stick.
            while 2.0 * self.radius_of(self.side / 2 ** (last + 1)) >= self.atom_stick:
                last += 1
            count = last + 1
        else:
            cover = math.sqrt(2.0) / 2.0  # круг накрывает целый пиксель, если r ≥ половины диагонали пикселя
            while self.side / 2 ** (last + 1) / math.sqrt(2.0) >= cover:  # по клетке: от перекрытия не зависит
                last += 1
            count = last + 1 + int(extra_layers)
        self.layers: tuple[CircleLayer, ...] = tuple(self._layer(k) for k in range(count))
        self.place_skip = int(place_skip)
        if not 0 <= self.place_skip < count:
            raise ValueError(f"CIRCLE_PLACE_SKIP_LOWEST должен быть в [0, {count - 1}]")
        self.place_levels = count - self.place_skip  # биты позиции ставят уровни 0 … place_levels − 1
        # Случайные биты: у детектора угла слоя k — bits_of(k) бит, у круга слоя k — bits_of(k) бит позиции.
        rng = np.random.default_rng(self.seed)
        self.angle_bit = tuple(rng.integers(0, self.code_length, size=(layer.grid**2, self.bins, self.bits_of(k)))
                               for k, layer in enumerate(self.layers))
        rng_place = np.random.default_rng([self.seed, 1])
        self.place_bit = tuple(rng_place.integers(0, self.code_length, size=(layer.grid**2, self.bits_of(k)))
                               for k, layer in enumerate(self.layers))
        # Слои детекторов угла "halving" на круге нижнего уровня: слой j — 2^j детекторов шириной angle_period / 2^j.
        # Бит детектора угла — общий для всех мест: одинаковый угол в разных местах ставит одинаковые биты (автор
        # 2026-12-03); место различают только биты позиции.
        widths = [self.angle_period]
        while widths[-1] > self.angle_step + 1e-9:
            widths.append(widths[-1] / 2.0)
        self.angle_widths = tuple(widths)
        # Слой угла j ставит bits_of(j) бит — как уровень кругов (автор 2026-12-03: «+1 бит на уровень»).
        rng_halving = np.random.default_rng([self.seed, 2])
        self.halving_bit = tuple(rng_halving.integers(0, self.code_length, size=(2**j, self.bits_of(j)))
                                 for j in range(len(widths))) if self.angle_detectors == "halving" else ()

    def radius_of(self, cell: float) -> float:
        """Радиус круга клетки со стороной cell: описанный (place_overlap None) либо диаметр = cell / (1 − place_overlap)."""
        return float(cell) / math.sqrt(2.0) if self.place_overlap is None else float(cell) / (2.0 * (1.0 - self.place_overlap))

    @staticmethod
    def _mark(bits: "np.ndarray", atoms: "np.ndarray", found: "np.ndarray") -> None:
        """Поставить биты found (матрица атом × бит; −1 — детектор не сработал) строкам atoms."""
        rows, cols = np.nonzero(found >= 0)
        bits[np.asarray(atoms)[rows], found[rows, cols]] = 1

    def covering(self, level: int, points: "np.ndarray") -> "list[tuple[np.ndarray, np.ndarray]]":
        """Круги уровня level, в которые попали точки points ((y, x), пиксели): [(номера точек, номера кругов), …]
        — по клетке точки и восьми соседним (круг шире клетки меньше чем на клетку)."""
        layer = self.layers[level]
        cell = self.side / layer.grid
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        row0 = np.clip(np.floor((points[:, 0] + 0.5) / cell).astype(np.int64), 0, layer.grid - 1)
        col0 = np.clip(np.floor((points[:, 1] + 0.5) / cell).astype(np.int64), 0, layer.grid - 1)
        hits = []
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                r, c = row0 + dr, col0 + dc
                inside = (r >= 0) & (r < layer.grid) & (c >= 0) & (c < layer.grid)
                circle = np.where(inside, r * layer.grid + c, 0)
                centre = layer.centres[circle]
                lit = inside & (np.hypot(centre[:, 0] - points[:, 0], centre[:, 1] - points[:, 1]) < layer.radius)
                if lit.any():
                    hits.append((np.flatnonzero(lit), circle[lit]))
        return hits

    def bits_of(self, layer: int) -> int:
        """Сколько случайных бит ставит детектор уровня layer (и сколько бит позиции у его круга)."""
        return 1 + int(layer) * self.layer_bits_step

    def angle_bits(self, level: int, circle: "np.ndarray", angle: "np.ndarray") -> "np.ndarray":
        """Биты угла сработавших детекторов: круги circle уровня level с углами angle → матрица (круг, бит)."""
        circle = np.asarray(circle, dtype=np.int64)
        angle = np.mod(np.asarray(angle, dtype=np.float64), self.angle_period)
        if self.angle_detectors == "flat":
            bin_ = np.minimum((angle // self.angle_step).astype(np.int64), self.bins - 1)
            return self.angle_bit[level][circle, bin_]
        if level != len(self.layers) - 1:
            return np.zeros((circle.shape[0], 0), dtype=np.int64)  # угол — только у круга нижнего уровня
        columns = []
        for j, width in enumerate(self.angle_widths):
            if self.angle_overlap is None:
                detector = np.minimum((angle // width).astype(np.int64), 2**j - 1)
                columns.append(self.halving_bit[j][detector])  # биты детектора угла не зависят от круга (места)
                continue
            # С перекрытием: детектор d слоя j — центр (d + 0.5) · шаг, ширина шаг / (1 − overlap), по кругу угла; угол
            # у границы зажигает и соседний детектор (−1 — не сработал).
            count, half = 2**j, width / (1.0 - self.angle_overlap) / 2.0
            own = np.floor(angle / width).astype(np.int64)
            for shift in (-1, 0, 1):
                detector = np.mod(own + shift, count)
                gap = np.abs(np.mod(angle - (detector + 0.5) * width + self.angle_period / 2.0, self.angle_period) - self.angle_period / 2.0)
                columns.append(np.where((gap <= half + 1e-12)[:, None], self.halving_bit[j][detector], -1))
        return np.concatenate(columns, axis=1)

    @classmethod
    def from_settings(cls) -> "CircleAngleCoder":
        """Кодер по настройкам CIRCLE_* (значения — в момент вызова)."""
        return cls(
            side=28,
            code_length=int(settings.CIRCLE_CODE_LENGTH),
            angle_step=float(settings.CIRCLE_ANGLE_STEP),
            angle_period=float(settings.CIRCLE_ANGLE_PERIOD),
            extra_layers=int(settings.CIRCLE_EXTRA_LAYERS),
            atom_stick=None if settings.CIRCLE_ATOM_STICK is None else float(settings.CIRCLE_ATOM_STICK),
            atom_nearest=bool(settings.CIRCLE_ATOM_NEAREST),
            neighbours=bool(settings.CIRCLE_NEIGHBOURS),
            position_bits=bool(settings.CIRCLE_POSITION_BITS),
            seed=int(settings.CIRCLE_RANDOM_SEED),
            midline=RawMidline(
                level=float(settings.CIRCLE_MIDLINE_LEVEL),
                rounds=int(settings.CIRCLE_MIDLINE_ROUNDS),
                split=int(settings.CIRCLE_MIDLINE_SPLIT),
            ),
            layer_bits_step=int(settings.CIRCLE_LAYER_BITS_STEP),
            angle_detectors=str(settings.CIRCLE_ANGLE_DETECTORS),
            place_overlap=None if settings.CIRCLE_PLACE_OVERLAP is None else float(settings.CIRCLE_PLACE_OVERLAP),
            angle_overlap=None if settings.CIRCLE_ANGLE_OVERLAP is None else float(settings.CIRCLE_ANGLE_OVERLAP),
            place_skip=int(settings.CIRCLE_PLACE_SKIP_LOWEST),
        )

    @property
    def signature(self) -> str:
        """Подпись способа для кеша."""
        return (f"circles(side={self.side},bits={self.code_length},step={self.angle_step:g},period={self.angle_period:g},"
                f"layers={len(self.layers)},neighbours={int(self.neighbours)},place={int(self.position_bits)},seed={self.seed},"
                f"layer_bits_step={self.layer_bits_step},angle={self.angle_detectors}/{len(self.angle_widths)},"
                f"atom_stick={'none' if self.atom_stick is None else format(self.atom_stick, '.6g')},nearest={int(self.atom_nearest)},"
                f"place_overlap={'none' if self.place_overlap is None else format(self.place_overlap, '.6g')},"
                f"angle_overlap={'none' if self.angle_overlap is None else format(self.angle_overlap, '.6g')},"
                + (f"place_skip={self.place_skip}," if self.place_skip else "")
                + f"{self.midline.signature})")

    def _layer(self, number: int) -> CircleLayer:
        grid = 2**number
        cell = self.side / grid
        middle = -0.5 + (np.arange(grid, dtype=np.float64) + 0.5) * cell
        rows, cols = np.meshgrid(middle, middle, indexing="ij")
        return CircleLayer(number=number, grid=grid, radius=self.radius_of(cell), centres=np.column_stack([rows.ravel(), cols.ravel()]))

    def holds(self, level: int, sticks: MidlineSticks) -> "np.ndarray":
        """Какие круги уровня level видят какие палки: (круг, палка) — середина палки внутри круга.

        На нижнем уровне (атомы) при CIRCLE_ATOM_NEAREST палка достаётся одному кругу — лучшему, чей центр ближе всего к
        её середине (автор 2026-12-03: середина в зоне перекрытия двух-трёх кругов — «тут надо выбирать лучшую»): одна
        палка — один атом, без двойников. Выше нижнего уровня круги видят палку все, перекрытие остаётся."""
        layer = self.layers[level]
        distance = np.hypot(layer.centres[:, :1] - sticks.y[None, :], layer.centres[:, 1:] - sticks.x[None, :])
        inside = distance < layer.radius
        if self.atom_nearest and level == len(self.layers) - 1 and sticks.count:
            nearest = np.zeros_like(inside)
            nearest[np.argmin(distance, axis=0), np.arange(distance.shape[1])] = True
            inside &= nearest
        return inside

    def circle_angles(self, sticks: MidlineSticks) -> "tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]":
        """Угол каждого круга каждого слоя — средний угол палок с центром внутри круга (NaN — палок нет) — и
        суммарная длина этих палок."""
        angles, weights = [], []
        doubled = np.radians(np.asarray(sticks.angle, dtype=np.float64)) * (360.0 / self.angle_period)
        length = np.asarray(sticks.length, dtype=np.float64)
        cos, sin = length * np.cos(doubled), length * np.sin(doubled)
        for layer in self.layers:
            if sticks.count == 0:
                angles.append(np.full(layer.grid**2, np.nan))
                weights.append(np.zeros(layer.grid**2))
                continue
            inside = self.holds(layer.number, sticks)
            weight = inside @ length
            c, s = inside @ cos, inside @ sin
            mean = np.mod(np.degrees(np.arctan2(s, c)) * (self.angle_period / 360.0), self.angle_period)
            angles.append(np.where((weight > 0.0) & (np.hypot(c, s) > 0.0), mean, np.nan))
            weights.append(weight)
        return tuple(angles), tuple(weights)

    def see(self, image: "np.ndarray") -> CircleSight:
        """Палки, углы кругов, атомы и их коды картинки image (28×28, 0…255)."""
        sticks = self.midline.sticks(image)
        angles, weights = self.circle_angles(sticks)
        bottom = self.layers[-1]  # нижний уровень — круги атомов
        alive = np.flatnonzero(~np.isnan(angles[-1]))
        cells = np.column_stack([alive // bottom.grid, alive % bottom.grid]).astype(np.int64)  # по строкам, слева направо
        bits = np.zeros((alive.shape[0], self.code_length), dtype=np.uint8)
        depth = len(self.layers) - 1
        if self.place_overlap is not None:
            # С перекрытием: биты позиции — все круги каждого уровня, в которые попала середина хотя бы одной палки
            # атома (палки атома — те, чьи середины в его круге; автор 2026-12-03: «зацепляет середину палки»); биты
            # угла — детекторы угла круга атома (угол — средний угол палок в нём).
            every = np.arange(alive.shape[0])
            if self.position_bits and self.atom_stick is None:
                # Прежнее (до «палок»): биты позиции — круги, в которые попал центр круга атома.
                for k in range(self.place_levels):
                    for atoms, circle in self.covering(k, bottom.centres[alive]):
                        bits[atoms[:, None], self.place_bit[k][circle]] = 1
            elif self.position_bits and sticks.count:
                own = self.holds(depth, sticks)[alive].astype(np.int64)  # (атом, палка)
                for k in range(self.place_levels):
                    atoms, circle = np.nonzero(own @ self.holds(k, sticks).T.astype(np.int64))
                    bits[atoms[:, None], self.place_bit[k][circle]] = 1
            self._mark(bits, every, self.angle_bits(depth, alive, angles[-1][alive]))
            return CircleSight(
                sticks=sticks, angles=angles, weights=weights, atom_cells=cells,
                packed=np.packbits(bits, axis=1) if bits.shape[0] else np.zeros((0, -(-self.code_length // 8)), dtype=np.uint8),
                code_length=self.code_length,
            )
        for k, layer in enumerate(self.layers):
            shift = depth - k
            row, col = cells[:, 0] >> shift, cells[:, 1] >> shift
            around = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)) if self.neighbours else ()
            for dr, dc in ((0, 0),) + around:
                r, c = row + dr, col + dc
                inside = (r >= 0) & (r < layer.grid) & (c >= 0) & (c < layer.grid)
                circle = np.where(inside, r * layer.grid + c, 0)
                angle = angles[k][circle]
                lit = inside & ~np.isnan(angle)
                if not lit.any():
                    continue
                atoms, circle = np.flatnonzero(lit), circle[lit]
                self._mark(bits, atoms, self.angle_bits(k, circle, angle[lit]))
                if self.position_bits and k < self.place_levels:
                    bits[atoms[:, None], self.place_bit[k][circle]] = 1
        return CircleSight(
            sticks=sticks, angles=angles, weights=weights, atom_cells=cells,
            packed=np.packbits(bits, axis=1) if bits.shape[0] else np.zeros((0, -(-self.code_length // 8)), dtype=np.uint8),
            code_length=self.code_length,
        )

    def stimulus_bits(self, angle: float, x: float, y: float) -> "np.ndarray":
        """Номера единиц кода одной палки с углом angle в точке (x, y) картинки (пиксели, центр пикселя — целое): тот же
        код, что у атома, если в его круге одна эта палка (эталонный тест пинвила). Цепочка — клетка нижнего уровня,
        в которой точка, и её предки вверх до уровня 0; соседи не участвуют (у одной палки их сигнал пуст)."""
        depth = len(self.layers) - 1
        bottom = self.layers[-1]
        if self.place_overlap is not None:
            # С перекрытием: биты позиции — все круги каждого уровня, в которые попала точка; биты угла — детекторы угла.
            point = np.asarray([[float(y), float(x)]])
            found = [self.angle_bits(depth, np.asarray([0]), np.asarray([float(angle)]))[0]]
            if self.position_bits:
                for k in range(self.place_levels):
                    found.extend(self.place_bit[k][circle].reshape(-1) for _, circle in self.covering(k, point))
            values = np.concatenate(found)
            return np.unique(values[values >= 0])
        cell = self.side / bottom.grid
        col = int(np.clip(math.floor((float(x) + 0.5) / cell), 0, bottom.grid - 1))
        row = int(np.clip(math.floor((float(y) + 0.5) / cell), 0, bottom.grid - 1))
        found: list["np.ndarray"] = []
        for k, layer in enumerate(self.layers):
            circle = (row >> (depth - k)) * layer.grid + (col >> (depth - k))
            found.append(self.angle_bits(k, np.asarray([circle]), np.asarray([float(angle)]))[0])
            if self.position_bits and k < self.place_levels:
                found.append(self.place_bit[k][circle])
        return np.unique(np.concatenate(found))

    def atom_rows(self, sight: CircleSight, *, scale: float, patch: float) -> "np.ndarray":
        """Атомы картинки строками этапа 1 (угол, x, y, сила, полудлина поля): место — центр круга атома в клетках
        сетки штрихов (клетка — patch пикселей картинки, увеличенной в scale раз; целое — середина клетки, как у
        штрихов), сила — суммарная длина палок в круге, полудлина поля — радиус круга в клетках."""
        bottom = self.layers[-1]
        index = sight.atom_cells[:, 0] * bottom.grid + sight.atom_cells[:, 1]
        centre = bottom.centres[index]
        to_cell = lambda pixel: ((pixel + 0.5) * scale - 0.5) / patch - 0.5  # noqa: E731
        return np.column_stack([
            sight.angles[-1][index],
            to_cell(centre[:, 1]),
            to_cell(centre[:, 0]),
            sight.weights[-1][index],
            np.full(index.shape[0], bottom.radius * scale / patch),
        ]).astype(np.float64)

    @staticmethod
    def image_of(pixels: "np.ndarray") -> "np.ndarray":
        """Картинка 0…255 (uint8) из пикселей: float в [0, 1] — округлением, uint8 — как есть."""
        values = np.asarray(pixels)
        if values.dtype == np.uint8:
            return values
        return np.clip(np.rint(values.astype(np.float64) * 255.0), 0, 255).astype(np.uint8)

    def log(self, sight: CircleSight) -> None:
        """Событие журнала одной картинки: сколько палок, кругов с сигналом по слоям, атомов и единиц в кодах."""
        ones = np.unpackbits(sight.packed, axis=1, count=self.code_length).sum(axis=1) if sight.count else np.zeros(0)
        LOGGER.event(
            "coding.circles",
            section=OUTSIDE_ARTICLE,
            data={
                "sticks": sight.sticks.count,
                "layers": len(self.layers),
                "alive_by_layer": [int(np.count_nonzero(~np.isnan(a))) for a in sight.angles],
                "atoms": sight.count,
                "ones_mean": float(ones.mean()) if sight.count else 0.0,
                "density": float(ones.mean()) / self.code_length if sight.count else 0.0,
                "method": self.signature,
                "note": "код атома кругами: цепочка круг + предки и прилипающие соседи, у каждого — бит детектора своего "
                "угла и бит позиции круга (замысел автора 2026-12-03)",
            },
        )


class CircleLevelCodes:
    """Коды атомов уровня 0 при кодере кругов (LADDER_LEVEL0_ENCODER = "circles"): вместо кода окна KeyholeCoder —
    код атома кругами той же картинки (вне статьи; замысел автора 2026-12-03). Строки — в порядке атомов этапа 1
    (CircleAtomExtractor): та же картинка, тот же кодер — те же атомы; место каждого сверяется."""

    @staticmethod
    def _codes(coder: CircleAngleCoder, image: "np.ndarray", y: "np.ndarray", x: "np.ndarray", picture: int) -> "np.ndarray":
        sight = coder.see(coder.image_of(image))
        scale = float(settings.MNIST_SOBEL_UPSCALE) if settings.MNIST_SOBEL_UPSCALE_ENABLED else 1.0
        rows = coder.atom_rows(sight, scale=scale, patch=float(settings.MNIST_PATCH_SIZE))
        if rows.shape[0] != y.shape[0] or not (np.allclose(rows[:, 1], x) and np.allclose(rows[:, 2], y)):
            raise ValueError(
                f"картинка {picture}: атомы кругов ({rows.shape[0]}) не совпали с атомами этапа 1 ({y.shape[0]}) — "
                "картинка или настройки кодера не те (сдвиг на клетки кодер кругов не поддерживает)"
            )
        return sight.packed

    @classmethod
    def of_images(cls, images: "np.ndarray", picture: "np.ndarray", y: "np.ndarray", x: "np.ndarray"):  # noqa: ANN206
        """Коды атомов всех картинок прогона: images — картинки (N × 28 × 28, 0…255), picture, y, x — номер картинки
        и место каждого атома (атомы картинки идут подряд)."""
        from damp.encoding.position_binding import KeyholeCodes

        coder = CircleAngleCoder.from_settings()
        picture = np.asarray(picture, dtype=np.int64)
        y, x = np.asarray(y, dtype=np.float64), np.asarray(x, dtype=np.float64)
        packed = np.zeros((picture.shape[0], -(-coder.code_length // 8)), dtype=np.uint8)
        if picture.shape[0]:
            if np.any(np.diff(picture) < 0):
                raise ValueError("атомы картинки должны идти подряд")
            numbers, starts = np.unique(picture, return_index=True)
            ends = np.append(starts[1:], picture.shape[0])
            for number, first, last in zip(numbers.tolist(), starts.tolist(), ends.tolist()):
                packed[first:last] = cls._codes(coder, images[number], y[first:last], x[first:last], number)
        return KeyholeCodes(packed=packed, code_length=coder.code_length, place_length=0, content_length=coder.code_length)

    @classmethod
    def of_pixels(cls, pixels: "np.ndarray", y: "np.ndarray", x: "np.ndarray"):  # noqa: ANN206
        """Коды атомов одной новой картинки (pixels — float в [0, 1] либо uint8), y, x — места её атомов."""
        from damp.encoding.position_binding import KeyholeCodes

        coder = CircleAngleCoder.from_settings()
        packed = cls._codes(coder, pixels, np.asarray(y, dtype=np.float64), np.asarray(x, dtype=np.float64), -1)
        return KeyholeCodes(packed=packed, code_length=coder.code_length, place_length=0, content_length=coder.code_length)
