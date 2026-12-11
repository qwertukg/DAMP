"""Граф иерархии обученного цикла: биты детекторов → углопозиции → точки карт уровней → классы (вне статьи: показ).

Узлы — то, из чего собран обученный цикл (§6.6), связи идут сверху вниз, «из чего собран узел»:

| Ярус | Узел | Связи вниз |
|---|---|---|
| биты | бит детектора кодера кругов уровня 0: пара «детектор — номер бита кода»; детектор — круг места слоя k либо детектор угла слоя j (замысел автора 2026-12-03, `damp.encoding.circle_code`) | — |
| уровень 0 | точка карты уровня 0 — штрих (углопозиция) обучающей картинки | биты детекторов, сработавших на штрихе: их OR — ровно код точки (сверяется до бита) |
| уровень n ≥ 1 | точка карты уровня n — окно обучающей картинки, образец словаря карты (§5) | узлы элементов окна (П.2): на уровне 1 — точки уровня 0 его штрихов, выше — точки уровня n − 1 окон прошлого уровня (деталь окна — элемент следующего, П.1) |
| классы | цифра | точки верхнего уровня с этой цифрой |

Связей снимок не хранит: их даёт проход обучающих картинок через обученный цикл (TrainedLadder.see_many) — окна и их
элементы те же, что в прогоне (tests/test_trained_ladder.py). Узел элемента окна — точка карты, которая его хранит:

- сама точка, если элемент — её образец (та же картинка, то же место и поле окна; у уровня 0 — тот же штрих);
- у уровня 0 — точка с тем же кодом (коды штрихов сливаются только одинаковые, LADDER_PRIMARY_MERGE_SIMILARITY);
- иначе код элемента слился с чужим образцом (LADDER_MERGE_SIMILARITY): его узел — сильнейшая точка, которую он
  зажигает на карте своего уровня (§6.1).

Связи вниз у точки — от её образца: окно-образец и его элементы. Пятна (П.3, LADDER_INHIBITION_RADIUS) учитываются:
номера элементов окна — среди оставшихся деталей, они переводятся в номера окон прошлого уровня.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from damp import settings
from damp.article_refs import OUTSIDE_ARTICLE
from damp.logging import LOGGER

PLACE, ANGLE = 0, 1  # вид детектора бита: круг места либо детектор угла


@dataclass(frozen=True)
class LadderGraph:
    """Граф иерархии обученного цикла (вне статьи: показ). Ярусы снизу вверх: биты, уровень 0, уровни 1…N, классы.

    Связи яруса t (t ≥ 1) — узлы яруса t − 1, из которых собран его узел i: children[t − 1][offsets[t − 1][i] :
    offsets[t − 1][i + 1]]. Узлы ярусов уровней — точки карт в порядке раскладки (как LevelMap и PrimaryMap).
    """

    FORMAT = 1  # формат файла графа (save / load)

    tiers: tuple[str, ...]  # имена ярусов снизу вверх: "bits", "level0", "level1", …, "classes"
    counts: tuple[int, ...]  # узлов в ярусе
    offsets: tuple["np.ndarray", ...]  # по ярусу выше битов: (узлов + 1,) int64
    children: tuple["np.ndarray", ...]  # по ярусу выше битов: номера узлов яруса ниже, int32
    bit_kind: "np.ndarray"  # (B,) PLACE — бит круга места, ANGLE — бит детектора угла
    bit_layer: "np.ndarray"  # (B,) слой круга (0 — круг на всю картинку) либо слой детекторов угла (0 — самый широкий)
    bit_detector: "np.ndarray"  # (B,) номер круга в слое (строка · n + столбец) либо номер детектора угла в слое
    bit_index: "np.ndarray"  # (B,) номер бита в коде углопозиции
    bit_y: "np.ndarray"  # (B,) центр круга, пиксели картинки 28×28 (NaN у детекторов угла)
    bit_x: "np.ndarray"
    bit_angle: "np.ndarray"  # (B,) середина участка детектора угла, градусы (NaN у кругов места)
    circle_layers: int  # слоёв кругов кодера (детекторы угла — на кругах нижнего слоя)
    angle_layers: int  # слоёв детекторов угла
    angle_period: float  # круг угла, градусов
    side: int  # сторона картинки, пикселей
    classes: "np.ndarray"  # (C,) цифра каждого узла-класса
    stats: dict = field(default_factory=dict)  # мерки сборки: сколько элементов нашли свою точку и как

    def save(self, path: "str | Path", *, source: str = "") -> None:
        """Граф в файл npz (source — чей это граф: снимок, его подпись и дата)."""
        arrays = {
            "bit_kind": self.bit_kind, "bit_layer": self.bit_layer, "bit_detector": self.bit_detector, "bit_index": self.bit_index,
            "bit_y": self.bit_y, "bit_x": self.bit_x, "bit_angle": self.bit_angle, "classes": self.classes,
        }
        for number, (offsets, children) in enumerate(zip(self.offsets, self.children)):
            arrays[f"offsets_{number}"], arrays[f"children_{number}"] = offsets, children
        meta = {"format": self.FORMAT, "source": str(source), "tiers": list(self.tiers), "counts": list(self.counts),
                "circle_layers": self.circle_layers, "angle_layers": self.angle_layers, "angle_period": self.angle_period,
                "side": self.side, "stats": self.stats}
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".part")
        with open(partial, "wb") as handle:
            np.savez_compressed(handle, meta=np.frombuffer(json.dumps(meta, ensure_ascii=False).encode("utf-8"), dtype=np.uint8),
                                **arrays)
        partial.replace(path)

    @classmethod
    def load(cls, path: "str | Path") -> "tuple[LadderGraph, str]":
        """Граф из файла save и его source; файл другого формата — ValueError."""
        with np.load(Path(path)) as found:
            meta = json.loads(bytes(found["meta"]).decode("utf-8"))
            if meta.get("format") != cls.FORMAT:
                raise ValueError(f"граф {path}: формат {meta.get('format')}, нужен {cls.FORMAT}")
            links = len(meta["tiers"]) - 1
            graph = cls(
                tiers=tuple(meta["tiers"]), counts=tuple(int(value) for value in meta["counts"]),
                offsets=tuple(found[f"offsets_{number}"] for number in range(links)),
                children=tuple(found[f"children_{number}"] for number in range(links)),
                bit_kind=found["bit_kind"], bit_layer=found["bit_layer"], bit_detector=found["bit_detector"],
                bit_index=found["bit_index"], bit_y=found["bit_y"], bit_x=found["bit_x"], bit_angle=found["bit_angle"],
                circle_layers=int(meta["circle_layers"]), angle_layers=int(meta["angle_layers"]),
                angle_period=float(meta["angle_period"]), side=int(meta["side"]), classes=found["classes"],
                stats=dict(meta.get("stats", {})),
            )
        return graph, str(meta.get("source", ""))


class CircleBitDetectors:
    """Какие детекторы кодера кругов сработали на каждом атоме картинки и какие биты они поставили (вне статьи: показ).

    Повторяет CircleAngleCoder.see для его нынешнего способа (перекрытие кругов места, детекторы угла "halving", без
    соседей) и помнит детектор каждого бита; OR бит сработавших детекторов сверяется с кодом атома до бита.
    """

    def __init__(self) -> None:
        from damp.encoding.circle_code import CircleAngleCoder

        coder = CircleAngleCoder.from_settings()
        if coder.place_overlap is None or coder.atom_stick is not None or coder.angle_detectors != "halving" or coder.neighbours:
            raise ValueError(
                "граф битов: кодер кругов с CIRCLE_PLACE_OVERLAP, CIRCLE_ANGLE_DETECTORS = halving, без CIRCLE_ATOM_STICK "
                "и CIRCLE_NEIGHBOURS — другой способ не поддержан"
            )
        self.coder = coder

    def see(self, image: "np.ndarray") -> "tuple[np.ndarray, list[list[tuple[int, int, int]]]]":
        """Коды атомов картинки (упакованы, как у CircleAngleCoder.see) и по атому — сработавшие детекторы (вид, слой,
        номер в слое). Сверка: OR бит этих детекторов — код атома; иначе RuntimeError."""
        coder = self.coder
        sight = coder.see(coder.image_of(image))
        bottom = coder.layers[-1]
        alive = sight.atom_cells[:, 0] * bottom.grid + sight.atom_cells[:, 1]
        fired: list[list[tuple[int, int, int]]] = [[] for _ in range(alive.shape[0])]
        if coder.position_bits:
            for layer in range(coder.place_levels):
                for atoms, circle in coder.covering(layer, bottom.centres[alive]):
                    for atom, number in zip(atoms.tolist(), circle.tolist()):
                        fired[atom].append((PLACE, layer, int(number)))
        angle = np.mod(np.asarray(sight.angles[-1][alive], dtype=np.float64), coder.angle_period)
        for layer, width in enumerate(coder.angle_widths):
            count = 2**layer
            if coder.angle_overlap is None:
                detector = np.minimum((angle // width).astype(np.int64), count - 1)
                for atom, number in enumerate(detector.tolist()):
                    fired[atom].append((ANGLE, layer, int(number)))
                continue
            half = width / (1.0 - coder.angle_overlap) / 2.0
            own = np.floor(angle / width).astype(np.int64)
            for shift in (-1, 0, 1):
                detector = np.mod(own + shift, count)
                gap = np.abs(np.mod(angle - (detector + 0.5) * width + coder.angle_period / 2.0, coder.angle_period) - coder.angle_period / 2.0)
                for atom in np.flatnonzero(gap <= half + 1e-12).tolist():
                    fired[atom].append((ANGLE, layer, int(detector[atom])))
        fired = [sorted(set(found)) for found in fired]
        bits = np.zeros((alive.shape[0], coder.code_length), dtype=np.uint8)
        for atom, found in enumerate(fired):
            for kind, layer, number in found:
                bits[atom, self.bits(kind, layer, number)] = 1
        expected = np.unpackbits(sight.packed, axis=1, count=coder.code_length) if alive.shape[0] else bits
        if not np.array_equal(bits, expected):
            raise RuntimeError("граф битов: биты сработавших детекторов не дали код атома — кодер кругов устроен иначе")
        return sight.packed, fired

    def bits(self, kind: int, layer: int, number: int) -> "np.ndarray":
        """Номера бит детектора (без повторов)."""
        table = self.coder.place_bit if kind == PLACE else self.coder.halving_bit
        return np.unique(np.asarray(table[layer][number], dtype=np.int64))

    def where(self, kind: int, layer: int, number: int) -> "tuple[float, float, float]":
        """Место детектора: центр круга (y, x) в пикселях и NaN — у круга места; NaN, NaN и середина участка угла,
        градусы, — у детектора угла."""
        if kind == PLACE:
            y, x = self.coder.layers[layer].centres[number]
            return float(y), float(x), float("nan")
        return float("nan"), float("nan"), float((number + 0.5) * self.coder.angle_widths[layer])


class LadderGraphBuilder:
    """Сборка графа иерархии обученного цикла по картинке (вне статьи: показ; связи — §6.6, П.1, П.2).

    pictures — обучающие картинки, чьи окна и штрихи стали точками карт; add(i) проводит i-ю из них через обученный
    цикл и записывает связи её точек; finish() — граф. Картинки идут по одной: вызывающий может пропускать между
    ними другую работу (дашборд — рисунки).
    """

    ROUND = 1e6  # место и поле окна сравниваются с точностью до миллионной клетки

    def __init__(self, ladder) -> None:  # noqa: ANN001 — damp.cycle.trained.TrainedLadder
        from damp.cycle.primary import StrokeLevel

        primary = ladder.primary
        if not isinstance(primary, StrokeLevel) or primary.encoder != "circles":
            raise ValueError("граф: нужен уровень 0 цикла из штрихов с кодером кругов (LADDER_LEVEL0, LADDER_LEVEL0_ENCODER = circles)")
        self.ladder = ladder
        self.atoms = ladder.groups.atoms
        self.detectors = CircleBitDetectors()
        started = time.perf_counter()
        # Уровень 0: точка ↔ штрих-образец (картинка и место) и точка ↔ код (одинаковые коды сливаются в одну точку).
        self._points0 = int(primary.memory.points)
        self._codes0 = np.asarray(primary.memory.layout.code_table.packed, dtype=np.uint8)
        self._by_place0 = {
            self._key(picture, y, x): point
            for point, (picture, y, x) in enumerate(zip(primary.point_picture.tolist(), primary.point_y.tolist(), primary.point_x.tolist()))
            if picture >= 0
        }
        self._by_code0: dict[bytes, int] = {}
        for point in range(self._points0):
            self._by_code0.setdefault(self._codes0[point].tobytes(), point)
        # Уровни: точка ↔ окно-образец (картинка, центр, поле).
        self._by_window = []
        for level in ladder.levels:
            found = {}
            centre, extent = np.asarray(level.point_centre, dtype=np.float64), np.asarray(level.point_extent, dtype=np.float64)
            for point, picture in enumerate(np.asarray(level.point_picture, dtype=np.int64).tolist()):
                if picture >= 0:
                    found[self._key(picture, centre[point, 0], centre[point, 1], extent[point])] = point
            self._by_window.append(found)
        pictures = set(np.asarray(primary.point_picture, dtype=np.int64)[np.asarray(primary.point_picture) >= 0].tolist())
        for level in ladder.levels:
            picture = np.asarray(level.point_picture, dtype=np.int64)
            pictures |= set(picture[picture >= 0].tolist())
        self.pictures = np.asarray(sorted(pictures), dtype=np.int64)
        # Связи вниз: по точке — номера узлов яруса ниже (None — образец точки ещё не встретился).
        self._bits: dict[tuple[int, int, int, int], int] = {}
        self._down0: list["np.ndarray | None"] = [None] * self._points0
        self._down = [[None] * int(level.memory.points) for level in ladder.levels]
        self._stats = {
            "level0": {"atoms": 0, "own": 0, "same_code": 0, "strongest": 0, "silent": 0, "code_mismatch": 0},
            "levels": [{"windows": 0, "own": 0, "repeated": 0, "strongest": 0, "silent": 0, "own_is_strongest": 0}
                       for _ in ladder.levels],
        }
        self._seconds = {"index": time.perf_counter() - started, "pictures": 0.0}

    @classmethod
    def _key(cls, picture: int, *values: float) -> tuple:
        return (int(picture),) + tuple(int(round(float(value) * cls.ROUND)) for value in values)

    @property
    def total(self) -> int:
        """Сколько картинок пройти."""
        return int(self.pictures.shape[0])

    def add(self, index: int) -> None:
        """Провести index-ю картинку (из pictures) через обученный цикл и записать связи её точек."""
        from damp.cycle.trained import TrainedLadder

        started = time.perf_counter()
        picture = int(self.pictures[int(index)])
        atoms = self.atoms
        rows = np.flatnonzero(np.asarray(atoms.picture) == picture)
        image = atoms.images[picture]
        # Окна, элементы и зажжённые точки — тем же путём, что у картинки прогона (номер картинки не нужен: −1).
        sight = self.ladder.see_many([image], sticks=[TrainedLadder.atom_sticks(atoms, picture)])[0]
        with LOGGER.quiet():  # разбор картинки кодером кругов пишет событие на картинку — граф его не повторяет
            packed, fired = self.detectors.see(image)
        if packed.shape[0] != rows.shape[0]:
            raise RuntimeError(f"граф: у картинки {picture} атомов кругов {packed.shape[0]}, штрихов {rows.shape[0]}")
        # Уровень 0: узел каждого штриха и биты точки-образца.
        stats0 = self._stats["level0"]
        strongest0 = self._strongest0(sight.primary, rows.shape[0])
        nodes = np.full(rows.shape[0], -1, dtype=np.int64)
        y, x = np.asarray(atoms.y, dtype=np.float64), np.asarray(atoms.x, dtype=np.float64)
        for stick, row in enumerate(rows.tolist()):
            stats0["atoms"] += 1
            code = packed[stick]
            point = self._by_place0.get(self._key(picture, y[row], x[row]))
            if point is not None:
                stats0["own"] += 1
                if not np.array_equal(self._codes0[point], code):
                    stats0["code_mismatch"] += 1
                if self._down0[point] is None:
                    self._down0[point] = self._bit_nodes(fired[stick])
            else:
                point = self._by_code0.get(code.tobytes())
                if point is not None:
                    stats0["same_code"] += 1
                else:
                    point = int(strongest0[stick])
                    stats0["strongest" if point >= 0 else "silent"] += 1
            nodes[stick] = point
        # Точка уровня 0, чей штрих-образец не найден по месту, берёт биты штриха с тем же кодом.
        for stick, point in enumerate(nodes.tolist()):
            if point >= 0 and self._down0[point] is None and np.array_equal(self._codes0[point], packed[stick]):
                self._down0[point] = self._bit_nodes(fired[stick])
        # Уровни 1…N: узел каждого окна и элементы окон-образцов.
        below = nodes
        for number, (trained, level) in enumerate(zip(self.ladder.levels, sight.levels)):
            stats = self._stats["levels"][number]
            kept = self._kept(sight, number, below.shape[0])
            windows = int(np.asarray(level.keyhole_extent).shape[0])
            strongest = self._strongest(level, windows)
            centre, extent = np.asarray(level.keyhole_centre, dtype=np.float64), np.asarray(level.keyhole_extent, dtype=np.float64)
            entry_keyhole = np.asarray(level.entry_keyhole, dtype=np.int64)
            entry_element = np.asarray(level.entry_element, dtype=np.int64)
            order = np.argsort(entry_keyhole, kind="stable")
            bounds = np.searchsorted(entry_keyhole[order], np.arange(windows + 1))
            found = np.full(windows, -1, dtype=np.int64)
            for keyhole in range(windows):
                stats["windows"] += 1
                point = self._by_window[number].get(self._key(picture, centre[keyhole, 0], centre[keyhole, 1], extent[keyhole]))
                if point is not None:
                    stats["own"] += 1
                    stats["own_is_strongest"] += int(strongest[keyhole] == point)
                    if self._down[number][point] is None:
                        elements = kept[entry_element[order[bounds[keyhole] : bounds[keyhole + 1]]]]
                        children = below[elements]
                        self._down[number][point] = np.unique(children[children >= 0]).astype(np.int32)
                    else:
                        stats["repeated"] += 1
                else:
                    point = int(strongest[keyhole])
                    stats["strongest" if point >= 0 else "silent"] += 1
                found[keyhole] = point
            below = found
        self._seconds["pictures"] += time.perf_counter() - started

    def _bit_nodes(self, fired: "list[tuple[int, int, int]]") -> "np.ndarray":
        """Узлы-биты сработавших детекторов штриха (новые пары «детектор — бит» заводятся)."""
        nodes = []
        for kind, layer, number in fired:
            for bit in self.detectors.bits(kind, layer, number).tolist():
                nodes.append(self._bits.setdefault((kind, layer, number, bit), len(self._bits)))
        return np.unique(np.asarray(nodes, dtype=np.int32))

    @staticmethod
    def _strongest0(primary, sticks: int) -> "np.ndarray":  # noqa: ANN001 — PrimarySight
        """Сильнейшая точка карты уровня 0, которую зажёг каждый штрих (при равных — с большим номером); −1 — ни одной."""
        found = np.full(int(sticks), -1, dtype=np.int64)
        if primary is None:
            return found
        summary = primary.summary
        if summary is not None:
            best = np.asarray(summary.last_best, dtype=np.int64)
            found[: best.shape[0]] = best[: found.shape[0]]
            return found
        stick, point = np.asarray(primary.lit_stick, dtype=np.int64), np.asarray(primary.lit_point, dtype=np.int64)
        value = np.asarray(primary.lit_value, dtype=np.float32)
        order = np.lexsort((point, value))  # по возрастанию активации, при равных — по номеру точки: последняя — сильнейшая
        found[stick[order]] = point[order]
        return found

    @staticmethod
    def _strongest(level, windows: int) -> "np.ndarray":  # noqa: ANN001 — SightLevel
        """Сильнейшая точка карты, которую зажгло каждое окно (при равных — с меньшим номером); −1 — ни одной."""
        found = np.full(int(windows), -1, dtype=np.int64)
        summary = level.summary
        if summary is not None:
            top_point, top_value = np.asarray(summary.top_point), np.asarray(summary.top_value)
            if top_point.shape[1]:
                found = np.where(top_value[:, 0] > 0, top_point[:, 0], -1).astype(np.int64)
            return found
        keyhole, point = np.asarray(level.lit_keyhole, dtype=np.int64), np.asarray(level.lit_point, dtype=np.int64)
        value = np.asarray(level.lit_value, dtype=np.float32)
        order = np.lexsort((-point, value))  # последняя запись окна — сильнейшая, при равных — с меньшим номером
        found[keyhole[order]] = point[order]
        return found

    def _kept(self, sight, number: int, count: int) -> "np.ndarray":  # noqa: ANN001 — Sight
        """Номера элементов окон уровня number + 1 (с нуля: number) среди элементов прошлого уровня: после пятен (П.3)
        остаются не все детали, и номер элемента окна — номер среди оставшихся."""
        from damp.cycle.lateral_inhibition import LateralInhibition

        level = number + 1
        share = LateralInhibition.radius_share(level)
        if level <= 1 or share is None:
            return np.arange(int(count), dtype=np.int64)
        from damp.activation.details import DetailCoder

        previous = sight.levels[number - 1]
        details = DetailCoder.elements(
            np.asarray(previous.detail_codes), int(previous.detail_length), np.zeros(int(count), dtype=np.int64),
            np.asarray(previous.keyhole_centre, dtype=np.float64), np.asarray(previous.keyhole_extent, dtype=np.float64),
            np.asarray(previous.strength, dtype=np.float64),
        )
        similarity = settings.LADDER_INHIBITION_SIMILARITY
        chooser = LateralInhibition(radius_share=share, similarity=None if similarity is None else float(similarity),
                                    name=f"details{number}")
        codes = None if similarity is None else (details.codes(), int(details.what_length))
        with LOGGER.quiet():
            keep = chooser.survivors(details.picture, details.y, details.x, details.power(), details.reach(), codes=codes)
        return np.flatnonzero(keep).astype(np.int64)

    def finish(self) -> LadderGraph:
        """Граф по пройденным картинкам; мерки сборки — в stats и событием журнала dashboard.graph."""
        ladder = self.ladder
        count = len(self._bits)
        kind, layer, detector, bit = (np.zeros(count, dtype=np.int64) for _ in range(4))
        where = np.zeros((count, 3), dtype=np.float64)
        for key, node in self._bits.items():
            kind[node], layer[node], detector[node], bit[node] = key
            where[node] = self.detectors.where(*key[:3])
        offsets, children = [], []
        missing = []
        for down in [self._down0, *self._down]:
            sizes = np.asarray([0 if item is None else item.shape[0] for item in down], dtype=np.int64)
            missing.append(int(sum(item is None for item in down)))
            offsets.append(np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64))
            children.append(np.concatenate([item for item in down if item is not None]).astype(np.int32)
                            if sizes.sum() else np.zeros(0, dtype=np.int32))
        top = np.asarray([int(label) for label in ladder.levels[-1].memory.layout.code_table.labels()], dtype=np.int64)
        classes = np.unique(top)
        order = np.argsort(top, kind="stable")
        offsets.append(np.searchsorted(top[order], np.append(classes, classes[-1] + 1 if classes.size else 0)).astype(np.int64)
                       if classes.size else np.zeros(1, dtype=np.int64))
        children.append(order.astype(np.int32))
        coder = self.detectors.coder
        tiers = ("bits", "level0", *(f"level{level.number}" for level in ladder.levels), "classes")
        counts = (count, self._points0, *(int(level.memory.points) for level in ladder.levels), int(classes.shape[0]))
        stats = {
            "pictures": self.total, "missing": dict(zip(tiers[1:-1], missing)), "level0": dict(self._stats["level0"]),
            "levels": {f"level{level.number}": dict(found) for level, found in zip(ladder.levels, self._stats["levels"])},
            "links": int(sum(part.shape[0] for part in children)), "seconds": dict(self._seconds),
        }
        LOGGER.event(
            "dashboard.graph",
            section=OUTSIDE_ARTICLE,
            data={
                "tiers": list(tiers), "counts": list(counts), **stats,
                "note": "граф иерархии обученного цикла для показа: биты детекторов кругов → точки уровня 0 → точки карт "
                "уровней (элементы окна-образца, П.1, П.2) → классы; узел элемента — его точка-образец, точка с тем же "
                "кодом либо сильнейшая зажжённая им точка карты (§6.1)",
            },
        )
        return LadderGraph(
            tiers=tiers, counts=counts, offsets=tuple(offsets), children=tuple(children),
            bit_kind=kind.astype(np.uint8), bit_layer=layer.astype(np.uint8), bit_detector=detector.astype(np.int32),
            bit_index=bit.astype(np.int32), bit_y=where[:, 0].astype(np.float32), bit_x=where[:, 1].astype(np.float32),
            bit_angle=where[:, 2].astype(np.float32), circle_layers=len(coder.layers), angle_layers=len(coder.angle_widths),
            angle_period=float(coder.angle_period), side=int(coder.side), classes=classes, stats=stats,
        )
