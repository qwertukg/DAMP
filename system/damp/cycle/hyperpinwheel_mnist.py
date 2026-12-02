"""Полный эталонный тест гиперпинвила: карта уровня 0 MNIST при тех же перекрытиях детекторов угла, что у теста 4 × 4.

Вне статьи; слово автора 2026-12-02: «зафиксируй это как полный тест! 0.7 - 0.9, 4x4 и МНИСТ. стандартный тест: 0.7 - 0.9
для 4x4 без МНИСТ. быстрый тест: только гиперпинвил на 0.8». Быстрый и стандартный тесты — HyperpinwheelReference
(layout/pinwheel.py); здесь — часть MNIST полного.

На каждое перекрытие детекторов угла (MNIST_ANGLE_OVERLAP) учится цикл дашборда (TrainedLadder, HYPERPINWHEEL_MNIST_TRAIN
обучающих цифр; шаги — из кеша, если такой цикл уже был), и берётся его уровень 0 (StrokeLevel): карта штрихов, угол
каждой точки и её место. Место — то, что записывает код штриха (LADDER_LEVEL0_PLACE = "digit"): смещение штриха от
центра цифры в долях радиуса окна с шагом PlaneFieldBuilder.OFFSET_STEP, как в StrokeLevel.pieces, — а не место на
картинке 28 × 28. Так же, как у теста, место и угол в раскладке не участвуют: по ним только раскрашивается карта.

Вес угла и места в коде штриха — та же мерка, что у теста (PinwheelExperiment.code_balance): доля единиц кода от угла
(сегмент содержания — код угла под маской места, П.5) и «место / угол» — насколько меняется код от сдвига места через
всё окно, делённое на то же от поворота угла на полкруга.

Модуль нарочно отдельный: от текста модулей цикла зависит ключ кеша его шагов, а этот модуль в шаги не входит.
"""

from __future__ import annotations

import colorsys
import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from damp import settings
from damp.article_refs import OUTSIDE_ARTICLE
from damp.logging import LOGGER


class _CellGrid:
    """Столько от раскладки, сколько нужно PinwheelPlaceMap: ячейки точек и размер сетки."""

    def __init__(self, cells: "np.ndarray", height: int, width: int) -> None:
        self._cells = np.asarray(cells, dtype=np.int64).reshape(-1, 2)
        self.height, self.width = int(height), int(width)

    def labels(self) -> range:
        return range(self._cells.shape[0])

    def cells_array(self) -> "np.ndarray":
        return self._cells


def stroke_code_places(
    stick_picture: "np.ndarray", stick_y: "np.ndarray", stick_x: "np.ndarray",
    point_picture: "np.ndarray", point_y: "np.ndarray", point_x: "np.ndarray",
) -> "np.ndarray":
    """Место из кода уровня 0 у каждой точки карты: (dy, dx) — смещение штриха от центра цифры (середина штрихов её
    картинки) в долях R (до самого дальнего штриха картинки), с шагом PlaneFieldBuilder.OFFSET_STEP — как StrokeLevel.pieces.

    stick_* — штрихи обучающих картинок (по ним центр и R каждой картинки); point_* — картинка и место штриха точки.
    """
    from damp.cycle.plane_fields import PlaneFieldBuilder

    picture = np.asarray(stick_picture, dtype=np.int64)
    y, x = np.asarray(stick_y, dtype=np.float64), np.asarray(stick_x, dtype=np.float64)
    pictures, inverse = np.unique(picture, return_inverse=True)
    inverse = inverse.reshape(-1)
    sizes = np.bincount(inverse).astype(np.float64)
    centre_y, centre_x = np.bincount(inverse, y) / sizes, np.bincount(inverse, x) / sizes
    radius = np.zeros(pictures.shape[0], dtype=np.float64)
    np.maximum.at(radius, inverse, np.hypot(y - centre_y[inverse], x - centre_x[inverse]))
    radius = np.where(radius > 0.0, radius, 1.0)
    point_picture = np.asarray(point_picture, dtype=np.int64)
    slot = np.searchsorted(pictures, point_picture)
    if np.any(slot >= pictures.shape[0]) or not np.array_equal(pictures[np.minimum(slot, pictures.shape[0] - 1)], point_picture):
        raise ValueError("у точки карты картинка без штрихов обучения")
    step = float(PlaneFieldBuilder.OFFSET_STEP)
    shift = np.stack([
        (np.asarray(point_y, dtype=np.float64) - centre_y[slot]) / radius[slot],
        (np.asarray(point_x, dtype=np.float64) - centre_x[slot]) / radius[slot],
    ], axis=1)
    return np.round(shift / step) * step


def stroke_code_balance(content_length: int) -> dict[str, float]:
    """Вес угла и места в коде штриха уровня 0 (настройки — нынешние): та же мерка, что PinwheelExperiment.code_balance.

    Окно из одного штриха кодируется кодером уровня 0 с длиной содержания content_length (как у обученного уровня).
    angle_share — доля единиц от угла (сегмент содержания), среднее по 8 углам в местах окна −1…1 с шагом 0.5 внутри
    круга радиуса 1; place_angle_ratio — (1 − косинус) от сдвига места через всё окно (dx −1 → +1), делённое на то же от
    поворота угла на полкруга.
    """
    from damp.encoding.elements import StickCoder
    from damp.encoding.keyhole_code import KeyholeCoder

    sticks = StickCoder()
    span = float(settings.MNIST_ANGLE_MAX) - float(settings.MNIST_ANGLE_MIN)
    period = span / 2.0 if (settings.MNIST_STROKE_DETECTORS and settings.MNIST_STROKE_MIDLINE) else span
    encoder = KeyholeCoder().fixed_encoder(0, int(content_length))
    place_length = int(encoder.place_length)
    unit = float(settings.LADDER_CLUSTER_PLACE_UNIT)

    def codes(rows: Sequence[tuple[float, float, float]]) -> "np.ndarray":
        """Код окна из одного штриха на строку (угол, dy, dx): биты 0/1, место — первыми place_length."""
        angle = np.asarray([row[0] for row in rows], dtype=np.float64)
        shift = np.asarray([(row[1], row[2]) for row in rows], dtype=np.float64)
        what, what_index, _ = sticks._angle_codes(angle)
        offsets, offset_index = np.unique(shift, axis=0, return_inverse=True)
        count = len(rows)
        found = encoder.encode(what, int(sticks.encoder.code_length), what_index, offsets, offset_index.reshape(-1),
                               np.arange(count), count, unit=unit, strength=np.ones(count), calibration=1)
        return np.unpackbits(np.asarray(found.packed), axis=1)[:, : int(found.code_length)].astype(bool)

    def cosine(first: "np.ndarray", second: "np.ndarray") -> float:
        return float((first & second).sum() / math.sqrt(first.sum() * second.sum()))

    low = float(settings.MNIST_ANGLE_MIN)
    angles = [low + period * k / 8 for k in range(8)]
    grid = [k * 0.5 for k in range(-2, 3)]
    places = [(dy, dx) for dy in grid for dx in grid if dy * dy + dx * dx <= 1.0 + 1e-9]
    every = codes([(a, dy, dx) for dy, dx in places for a in angles])
    ones = every.sum(axis=1)
    here = codes([(a, 0.0, -1.0) for a in angles])
    moved = codes([(a, 0.0, 1.0) for a in angles])
    turned = codes([((a - low + period / 2) % period + low, 0.0, -1.0) for a in angles])
    place_change = float(np.mean([1.0 - cosine(h, m) for h, m in zip(here, moved)]))
    angle_change = float(np.mean([1.0 - cosine(h, t) for h, t in zip(here, turned)]))
    return {
        "angle_overlap": float(settings.MNIST_ANGLE_OVERLAP),
        "angle_share": float((every[:, place_length:].sum(axis=1) / ones).mean()),
        "place_angle_ratio": place_change / angle_change,
        "place_change": place_change,
        "angle_change": angle_change,
        "ones": float(ones.mean()),
    }


def angle_quality(cells: "np.ndarray", height: int, width: int, angle: "np.ndarray", period: float) -> tuple[int, float]:
    """Особые точки (обход 2 × 2 занятых ячеек на ≥ 0.75 периода) и средняя разница угла соседей — те же правила, что у
    PinwheelQualityEvaluator, на массивах."""
    cells = np.asarray(cells, dtype=np.int64).reshape(-1, 2)
    hue = np.full((int(height), int(width)), np.nan)
    hue[cells[:, 0], cells[:, 1]] = np.asarray(angle, dtype=np.float64)

    def delta(first: "np.ndarray", second: "np.ndarray") -> "np.ndarray":
        return (second - first + period / 2.0) % period - period / 2.0

    pairs = [delta(hue[:, :-1], hue[:, 1:]), delta(hue[:-1, :], hue[1:, :])]
    flat = np.concatenate([np.abs(pair[~np.isnan(pair)]) for pair in pairs])
    a, b, c, d = hue[:-1, :-1], hue[:-1, 1:], hue[1:, 1:], hue[1:, :-1]
    winding = delta(a, b) + delta(b, c) + delta(c, d) + delta(d, a)
    full = ~(np.isnan(a) | np.isnan(b) | np.isnan(c) | np.isnan(d))
    return int(np.count_nonzero(np.abs(winding[full]) >= 0.75 * period)), float(flat.mean()) if flat.size else 0.0


@dataclass
class MnistLevel0Run:
    """Карта уровня 0 MNIST при одном перекрытии детекторов угла: точки, их угол и место из кода, вес угла в коде."""

    angle_overlap: float
    height: int
    width: int
    cells: "np.ndarray"  # (N, 2): строка и столбец ячейки точки
    angle: "np.ndarray"  # (N,) угол штриха точки, градусы
    period: float  # период угла: 180° у штрихов по середине линии
    places: "np.ndarray"  # (N, 2): место из кода (X, Y) = (dx, dy) в долях радиуса окна, X вправо, Y вниз
    balance: Mapping[str, float]
    singularities: int
    mean_neighbour_delta: float
    place_fragments: float  # связных кусков на место (PinwheelPlaceMap.fragments)
    distinct_places: int

    @property
    def points(self) -> int:
        return int(self.cells.shape[0])

    def place_map(self):  # noqa: ANN201
        """PinwheelPlaceMap карты: цвета мест (та же шкала по углам, что у теста), сетка мест для границ."""
        from damp.layout.pinwheel import PinwheelPlaceMap

        return PinwheelPlaceMap(_CellGrid(self.cells, self.height, self.width), [tuple(place) for place in self.places])

    def angle_image(self) -> "np.ndarray":
        """Карта в цветах угла (uint8 H × W × 3, пустые — чёрные): hsv(угол / период), как Layout.render_component_image."""
        hue = np.mod(self.angle, self.period) / self.period
        values, inverse = np.unique(hue, return_inverse=True)
        palette = np.asarray([[int(c * 255) for c in colorsys.hsv_to_rgb(float(v), 1.0, 1.0)] for v in values], dtype=np.uint8)
        image = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        image[self.cells[:, 0], self.cells[:, 1]] = palette[inverse.reshape(-1)]
        return image


class MnistLevel0Reference:
    """Часть MNIST полного эталонного теста: карта уровня 0 цикла дашборда на каждое перекрытие детекторов угла."""

    def __init__(self, overlaps: Sequence[float] | None = None, *, count: int | None = None) -> None:
        # None — из настроек в момент создания: перекрытия — HYPERPINWHEEL_ANGLE_OVERLAPS, обучающих — HYPERPINWHEEL_MNIST_TRAIN.
        self._overlaps = tuple(float(v) for v in (settings.HYPERPINWHEEL_ANGLE_OVERLAPS if overlaps is None else overlaps))
        if not self._overlaps:
            raise ValueError("HYPERPINWHEEL_ANGLE_OVERLAPS must not be empty")
        self._count = int(settings.HYPERPINWHEEL_MNIST_TRAIN if count is None else count)

    @property
    def overlaps(self) -> tuple[float, ...]:
        return self._overlaps

    def run(self) -> list[MnistLevel0Run]:
        runs = [self._one(overlap) for overlap in self._overlaps]
        LOGGER.event(
            "pinwheel.mnist_reference",
            section=OUTSIDE_ARTICLE,
            data={
                "overlaps": list(self._overlaps),
                "train": self._count,
                "angle_share": [run.balance["angle_share"] for run in runs],
                "place_angle_ratio": [run.balance["place_angle_ratio"] for run in runs],
                "points": [run.points for run in runs],
                "places": [run.distinct_places for run in runs],
                "place_fragments": [run.place_fragments for run in runs],
                "singularities": [run.singularities for run in runs],
                "note": "полный эталонный тест гиперпинвила, часть MNIST: карта уровня 0 цикла дашборда; место — из кода "
                "штриха (смещение от центра цифры в долях радиуса окна)",
            },
        )
        return runs

    def _one(self, overlap: float) -> MnistLevel0Run:
        from damp.cycle.primary import StrokeLevel
        from damp.cycle.trained import TrainedLadder

        with settings.overridden({"MNIST_ANGLE_OVERLAP": overlap}):
            if str(settings.LADDER_LEVEL0_PLACE) != "digit":
                raise ValueError("место из кода уровня 0 есть только при LADDER_LEVEL0_PLACE = \"digit\"")
            ladder = TrainedLadder.train(self._count, map_points=settings.DASHBOARD_MAP_POINTS,
                                         decay=float(settings.DASHBOARD_LINEAR_DECAY))
            try:
                level = ladder.primary
                if not isinstance(level, StrokeLevel):
                    raise ValueError("у цикла нет уровня 0 со штрихами (LADDER_LEVEL0)")
                atoms = ladder.groups.atoms
                taught = np.asarray(atoms.picture) < int(ladder.groups.train_pictures)
                offsets = stroke_code_places(
                    np.asarray(atoms.picture)[taught], np.asarray(atoms.y)[taught], np.asarray(atoms.x)[taught],
                    level.point_picture, level.point_y, level.point_x,
                )
                balance = stroke_code_balance(level.content_length)
                layout = level.memory.layout
                cells = np.asarray(layout.cells_array(), dtype=np.int64)
                period = (float(settings.MNIST_ANGLE_MAX) - float(settings.MNIST_ANGLE_MIN)) / (2.0 if level.axial() else 1.0)
                angle = np.asarray(level.point_angle, dtype=np.float64)
                height, width = int(layout.height), int(layout.width)
            finally:
                _release(ladder)
        singularities, neighbour = angle_quality(cells, height, width, angle, period)
        run = MnistLevel0Run(
            angle_overlap=overlap, height=height, width=width, cells=cells, angle=angle, period=period,
            places=offsets[:, ::-1].copy(), balance=balance, singularities=singularities, mean_neighbour_delta=neighbour,
            place_fragments=0.0, distinct_places=int(np.unique(offsets, axis=0).shape[0]),
        )
        run.place_fragments = float(run.place_map().fragments())
        LOGGER.event(
            "pinwheel.mnist",
            section=OUTSIDE_ARTICLE,
            data={
                "angle_overlap": overlap, "train": self._count, "points": run.points, "grid": [height, width],
                "places": run.distinct_places, "place_fragments": run.place_fragments, "singularities": singularities,
                "mean_neighbour_delta": neighbour, **{key: value for key, value in balance.items() if key != "angle_overlap"},
            },
        )
        return run


def _release(ladder) -> None:  # noqa: ANN001
    """Видеопамять обученного цикла — следующему перекрытию: уровень 0, карты и детекторы уровней."""
    parts = [ladder.primary] + [getattr(level, name, None) for level in ladder.levels for name in ("memory", "detectors")]
    for part in parts:
        release = getattr(part, "release", None)
        if callable(release):
            release()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
