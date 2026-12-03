"""Тесты пинвила: по 360 кодов угла на место раскладываются в пинвилы (§4.6, §5.2–§5.6, §5.13.2).

Два теста одного опыта: «pinwheel» — места PINWHEEL_POSITIONS (2 × 2), «hyperpinwheel» — матрица мест 4 × 4
(HYPERPINWHEEL_AXIS по X и по Y). Гиперпинвил — ожидание по устройству V1 (гиперколонки), вне статьи: пинвилы мест
сложены в карту по месту, угол непрерывен и через границы мест.
"""

from __future__ import annotations
import math
import os
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from PIL import Image

from damp import settings
from damp.article_refs import LONG_RANGE_IMPORTANCE, MULTI_DIM_CODES
from damp.article_refs import MAPPING_CONTINUITY
from damp.article_refs import OUTSIDE_ARTICLE
from damp.encoding.damp_encoder import Encoder, EncoderCodeColorizer
from damp.encoding.mnist_codes import _build_encoder
from damp.layout.damp_layout import AdaptiveLayoutConfig, Layout, ShortLayoutOptimConfig
from damp.layout.mnist_layout import LayoutParameterTuner, TunedLayoutParams, _sparse_layout_options
from damp.layout.payload import LayoutEncodedCode, LayoutPayloadBuilder
from damp.logging import LOGGER, RerunViewerBlueprint


class PinwheelEncoderFactory:
    """Тот же кодер Angle || X || Y, что и в конвейере MNIST (§2.2.3, §4.6)."""

    @staticmethod
    def create() -> Encoder:
        return _build_encoder()


@dataclass(frozen=True)
class PinwheelQuality:
    mean_neighbour_delta: float
    sharp_transition_ratio: float
    singularities: int
    long_range_similarity_floor: float
    # Ретинотопия (вне статьи): средний сдвиг места стимула между соседними ячейками, клеток сетки углопозиций,
    # и среднее число связных кусков на место (1 — каждое место одной областью).
    mean_neighbour_shift: float = 0.0
    place_fragments: float = 0.0

    def as_mapping(self) -> Mapping[str, float | int]:
        return {
            "mean_neighbour_delta": self.mean_neighbour_delta,
            "sharp_transition_ratio": self.sharp_transition_ratio,
            "singularities": self.singularities,
            "long_range_similarity_floor": self.long_range_similarity_floor,
            "mean_neighbour_shift": self.mean_neighbour_shift,
            "place_fragments": self.place_fragments,
        }


class PinwheelPlaceMap:
    """Карта мест стимулов на раскладке (вне статьи): какое место у точки в каждой ячейке.

    Место, как и угол, в раскладке не участвует — только для проверки ретинотопии: соседние ячейки
    должны держать близкие места, а каждое место — лежать одной областью.
    """

    def __init__(self, layout: Layout, places: Sequence[tuple[float, float]]) -> None:
        if len(places) != len(layout.labels()):
            raise ValueError("places must match the number of layout points")
        self._places = np.asarray(places, dtype=np.float64).reshape(-1, 2)
        self._cells = layout.cells_array()
        self._height, self._width = int(layout.height), int(layout.width)
        distinct, self._place_ids = np.unique(self._places, axis=0, return_inverse=True)
        self._distinct = distinct
        self._place_ids = self._place_ids.reshape(-1)
        # Номер точки в каждой ячейке, −1 — пустая.
        self._grid = np.full((self._height, self._width), -1, dtype=np.int64)
        self._grid[self._cells[:, 0], self._cells[:, 1]] = np.arange(len(self._places))

    def neighbour_shift(self) -> float:
        """Средний сдвиг места между соседними (справа и снизу) занятыми ячейками, клеток сетки углопозиций."""
        shifts = []
        for first, second in ((self._grid[:, :-1], self._grid[:, 1:]), (self._grid[:-1, :], self._grid[1:, :])):
            both = (first >= 0) & (second >= 0)
            delta = self._places[first[both]] - self._places[second[both]]
            shifts.append(np.sqrt((delta ** 2).sum(axis=1)))
        joined = np.concatenate(shifts)
        return float(joined.mean()) if joined.size else 0.0

    def fragments(self) -> float:
        """Среднее число связных (по стороне ячейки) кусков на место."""
        from scipy import ndimage

        ids = self.place_grid()
        counts = [int(ndimage.label(ids == place)[1]) for place in range(len(self._distinct))]
        return float(np.mean(counts)) if counts else 0.0

    def colors(self) -> np.ndarray:
        """Цвет места каждой точки (uint8 N × 3)."""
        return PinwheelPlaceMap._palette(self._places, self._distinct)

    @staticmethod
    def _palette(places: np.ndarray, distinct: np.ndarray) -> np.ndarray:
        """Двумерная шкала мест по X и Y: углы матрицы — синий, красный, зелёный, жёлтый."""
        low, high = distinct.min(axis=0), distinct.max(axis=0)
        span = np.where(high > low, high - low, 1.0)
        u, v = ((places - low) / span).T
        corners = np.asarray(
            [[40.0, 90.0, 255.0], [255.0, 60.0, 40.0], [40.0, 200.0, 80.0], [250.0, 220.0, 40.0]]
        )
        colors = (
            ((1 - u) * (1 - v))[:, None] * corners[0]
            + (u * (1 - v))[:, None] * corners[1]
            + ((1 - u) * v)[:, None] * corners[2]
            + (u * v)[:, None] * corners[3]
        )
        return np.rint(colors).astype(np.uint8)

    @property
    def places(self) -> np.ndarray:
        """Различные места теста, (X, Y) по строкам."""
        return self._distinct.copy()

    def place_grid(self) -> np.ndarray:
        """Номер места (строка `places`) в каждой ячейке, −1 — пустая ячейка."""
        ids = np.full_like(self._grid, -1)
        occupied = self._grid >= 0
        ids[occupied] = self._place_ids[self._grid[occupied]]
        return ids

    def place_colors(self) -> np.ndarray:
        """Цвет каждого места `places` (uint8 M × 3) — те же цвета, что у точек на `image`."""
        return PinwheelPlaceMap._palette(self._distinct, self._distinct)

    def image(self) -> np.ndarray:
        """Раскладка в цветах мест: пиксель — ячейка, чёрное — пустая."""
        image = np.zeros((self._height, self._width, 3), dtype=np.uint8)
        image[self._cells[:, 0], self._cells[:, 1]] = self.colors()
        return image


class PinwheelQualityEvaluator:
    """Диагностика раскладки по известному углу точки (ср. рис. 13–16, §5.13.2).

    Угол не участвует в раскладке: он нужен только для проверки, что соседние
    ячейки получили близкие углы; также измеряется число сингулярностей.
    С местами точек — ещё ретинотопия (`PinwheelPlaceMap`, вне статьи).
    """

    def __init__(self, *, period: float, smooth_delta: float) -> None:
        if period <= 0.0 or not 0.0 < smooth_delta < period / 2.0:
            raise ValueError("invalid pinwheel quality parameters")
        self._period = period
        self._smooth_delta = smooth_delta

    def _signed_delta(self, first: float, second: float) -> float:
        half = self._period / 2.0
        return (second - first + half) % self._period - half

    def evaluate(
        self, layout: Layout, codes: Sequence, places: Sequence[tuple[float, float]] | None = None
    ) -> PinwheelQuality:
        """Качество карты по углу; places — место (X, Y) каждой точки в порядке точек раскладки."""
        hues = layout.hues()
        deltas: list[float] = []
        singularities = 0
        for y in range(layout.height):
            for x in range(layout.width):
                index = layout.grid[y][x]
                if index is None:
                    continue
                for ny, nx in ((y, x + 1), (y + 1, x)):
                    if ny >= layout.height or nx >= layout.width:
                        continue
                    neighbour = layout.grid[ny][nx]
                    if neighbour is None:
                        continue
                    deltas.append(abs(self._signed_delta(hues[index], hues[neighbour])))
                if y + 1 < layout.height and x + 1 < layout.width:
                    corners = (
                        layout.grid[y][x],
                        layout.grid[y][x + 1],
                        layout.grid[y + 1][x + 1],
                        layout.grid[y + 1][x],
                    )
                    if any(corner is None for corner in corners):
                        continue
                    winding = sum(
                        self._signed_delta(hues[corners[k]], hues[corners[(k + 1) % 4]])
                        for k in range(4)
                    )
                    if abs(winding) >= 0.75 * self._period:
                        singularities += 1
        half_turn = len(codes) // 2
        floor = sum(
            codes[k].common(codes[(k + half_turn) % len(codes)])
            / math.sqrt(codes[k].count() * codes[(k + half_turn) % len(codes)].count())
            for k in range(len(codes))
        ) / len(codes)
        place_map = None if places is None else PinwheelPlaceMap(layout, places)
        quality = PinwheelQuality(
            mean_neighbour_delta=sum(deltas) / len(deltas) if deltas else 0.0,
            sharp_transition_ratio=(
                sum(delta > self._smooth_delta for delta in deltas) / len(deltas) if deltas else 0.0
            ),
            singularities=singularities,
            long_range_similarity_floor=floor,
            mean_neighbour_shift=0.0 if place_map is None else place_map.neighbour_shift(),
            place_fragments=0.0 if place_map is None else place_map.fragments(),
        )
        LOGGER.event(
            "pinwheel.quality",
            section=MAPPING_CONTINUITY,
            data={**quality.as_mapping(), "neighbour_pairs": len(deltas)},
        )
        LOGGER.event(
            "pinwheel.long_range",
            section=LONG_RANGE_IMPORTANCE,
            data={
                "opposite_angle_similarity": floor,
                "lambda_threshold": settings.LAYOUT_LAMBDA_THRESHOLD,
                "note": "Противоположные углы сравниваются внутри каждой позиции по полному коду Angle || X || Y",
            },
        )
        return quality


class PinwheelExperiment:
    """Кодирует по 360 стимулов (угол, X, Y) для каждого места теста и раскладывает их вместе (§4.6, §5.2–§5.6).

    test — «pinwheel» (места PINWHEEL_POSITIONS) или «hyperpinwheel» (матрица мест HYPERPINWHEEL_POSITIONS);
    от него же — пути картинок и раскладки по умолчанию (ключи PINWHEEL_* и HYPERPINWHEEL_*).
    """

    TESTS = ("pinwheel", "hyperpinwheel")

    @staticmethod
    def _defaults(test: str) -> dict[str, object]:
        """Места и пути теста из настроек — в момент вызова."""
        if test == "hyperpinwheel":
            return {
                "positions": settings.HYPERPINWHEEL_POSITIONS,
                "empty_ratio": settings.LAYOUT_EMPTY_RATIO,
                "output_path": settings.HYPERPINWHEEL_OUTPUT_PATH,
                "component_output_path": settings.HYPERPINWHEEL_COMPONENT_OUTPUT_PATH,
                "energy_output_path": settings.HYPERPINWHEEL_ENERGY_OUTPUT_PATH,
                "place_output_path": settings.HYPERPINWHEEL_PLACE_OUTPUT_PATH,
                "layout_path": settings.HYPERPINWHEEL_LAYOUT_PATH,
            }
        return {
            "positions": settings.PINWHEEL_POSITIONS,
            "empty_ratio": settings.LAYOUT_EMPTY_RATIO,
            "output_path": settings.PINWHEEL_OUTPUT_PATH,
            "component_output_path": settings.PINWHEEL_COMPONENT_OUTPUT_PATH,
            "energy_output_path": settings.PINWHEEL_ENERGY_OUTPUT_PATH,
            "place_output_path": settings.PINWHEEL_PLACE_OUTPUT_PATH,
            "layout_path": settings.PINWHEEL_LAYOUT_PATH,
        }

    def __init__(
        self,
        *,
        test: str = "pinwheel",
        encoder: Encoder | None = None,
        output_path: str | None = None,
        component_output_path: str | None = None,
        energy_output_path: str | None = None,
        place_output_path: str | None = None,
        layout_path: str | None = None,
        angle_overlap: float | None = None,
    ) -> None:
        """angle_overlap — своё перекрытие детекторов угла (MNIST_ANGLE_OVERLAP) для кодера теста; None — как в настройках.
        С ним к именам файлов добавляется «-ov<значение>» (эталонный тест гиперпинвила, HyperpinwheelReference)."""
        if test not in self.TESTS:
            raise ValueError(f"unknown pinwheel test {test!r}: expected one of {self.TESTS}")
        defaults = self._defaults(test)
        self._test = test
        self._angle_overlap = None if angle_overlap is None else float(angle_overlap)
        if encoder is None and self._angle_overlap is not None:
            with settings.overridden({"MNIST_ANGLE_OVERLAP": self._angle_overlap}):
                encoder = PinwheelEncoderFactory.create()
        self._encoder = encoder or PinwheelEncoderFactory.create()
        self._positions = tuple((float(x), float(y)) for x, y in defaults["positions"])
        self._empty_ratio = float(defaults["empty_ratio"])
        self._payload: LayoutPayloadBuilder | None = None
        self._places: dict[str, tuple[float, float]] = {}
        self._layout_tuner = LayoutParameterTuner()
        # None — путь из настроек в момент создания.
        self._output_path = defaults["output_path"] if output_path is None else output_path
        self._component_output_path = defaults["component_output_path"] if component_output_path is None else component_output_path
        self._energy_output_path = defaults["energy_output_path"] if energy_output_path is None else energy_output_path
        self._place_output_path = defaults["place_output_path"] if place_output_path is None else place_output_path
        self._layout_path = defaults["layout_path"] if layout_path is None else layout_path
        if self._angle_overlap is not None:
            tag = f"-ov{self._angle_overlap:g}"
            self._output_path, self._component_output_path, self._energy_output_path, self._place_output_path, self._layout_path = (
                self._tagged(path, tag) for path in (self._output_path, self._component_output_path, self._energy_output_path,
                                                     self._place_output_path, self._layout_path)
            )
        self._quality = PinwheelQualityEvaluator(
            period=settings.MNIST_ANGLE_MAX - settings.MNIST_ANGLE_MIN,
            smooth_delta=settings.PINWHEEL_SMOOTH_DELTA,
        )

    @property
    def encoder(self) -> Encoder:
        return self._encoder

    @property
    def test(self) -> str:
        return self._test

    @property
    def positions(self) -> tuple[tuple[float, float], ...]:
        return self._positions

    @property
    def angle_overlap(self) -> float:
        """Перекрытие детекторов угла у кодера теста."""
        return float(settings.MNIST_ANGLE_OVERLAP) if self._angle_overlap is None else self._angle_overlap

    @staticmethod
    def _tagged(path: str, tag: str) -> str:
        """«data/hyperpinwheel_test.angle.png» + «-ov0.8» → «data/hyperpinwheel_test-ov0.8.angle.png»."""
        folder, name = os.path.split(path)
        stem, dot, rest = name.partition(".")
        return os.path.join(folder, f"{stem}{tag}{dot}{rest}").replace("\\", "/")

    def code_balance(self) -> dict[str, float]:
        """Вес угла и места в коде стимула (вне статьи; эталонный тест гиперпинвила показывает его переход).

        angle_share — доля единиц кода, которые ставят детекторы угла: среднее по всем кодам теста (PINWHEEL_ANGLE_COUNT
        углов в каждом месте) — 8 углов через 45° не видят сдвига краёв детекторов при мелком шаге перекрытия (у 0.839…0.841
        по 8 углам доля одна, 50.45 %; по всем — 50.20…50.40 %, замер 2026-12-03); place_angle_ratio — насколько меняется
        код от сдвига места через всю матрицу мест, делённое на то, насколько он меняется от поворота угла на полкруга
        (1 − косинус, по 8 углам); меньше 1 — угол весит больше места."""
        period = float(settings.MNIST_ANGLE_MAX - settings.MNIST_ANGLE_MIN)
        angles = [settings.MNIST_ANGLE_MIN + period * k / 8 for k in range(8)]
        count = int(settings.PINWHEEL_ANGLE_COUNT)
        every = np.asarray([float(settings.MNIST_ANGLE_MIN) + period * k / count for k in range(count)], dtype=np.float64)

        def cosine(first, second) -> float:  # noqa: ANN001
            return first.common(second) / math.sqrt(first.count() * second.count())

        place_changes, angle_changes = [], []
        (x0, y0), (x1, _) = min(self._positions), max(self._positions)
        angle_bits = np.asarray([len(self._encoder.dimension_bits("Angle", float(a))) for a in every], dtype=np.float64)
        rows = np.asarray([(a, x, y) for x, y in self._positions for a in every], dtype=np.float64)
        ones = np.asarray(self._encoder.encode_matrix(rows), dtype=bool).sum(axis=1).reshape(len(self._positions), count)
        shares = angle_bits[None, :] / np.maximum(ones, 1)
        for angle in angles:
            _, here = self._encoder.encode(angle, x0, y0)
            _, moved = self._encoder.encode(angle, x1, y0)
            _, turned = self._encoder.encode((angle - settings.MNIST_ANGLE_MIN + period / 2) % period + settings.MNIST_ANGLE_MIN, x0, y0)
            place_changes.append(1.0 - cosine(here, moved))
            angle_changes.append(1.0 - cosine(here, turned))
        balance = {
            "angle_overlap": self.angle_overlap,
            "angle_share": float(np.mean(shares)),
            "place_angle_ratio": float(np.mean(place_changes) / np.mean(angle_changes)),
            "ones": float(np.mean([self._encoder.encode(a, x0, y0)[1].count() for a in angles])),
        }
        LOGGER.event("pinwheel.code_balance", section=OUTSIDE_ARTICLE, data={"test": self._test, **balance})
        return balance

    @property
    def empty_ratio(self) -> float:
        """Доля пустых ячеек раскладки теста — LAYOUT_EMPTY_RATIO, как у всех раскладок (§7.1.6)."""
        return self._empty_ratio

    @property
    def images(self) -> tuple[str, str, str, str]:
        """Пути картинок: псевдоцвета кода, угол, энергия, место."""
        return (self._output_path, self._component_output_path, self._energy_output_path, self._place_output_path)

    def places(self, layout: Layout) -> list[tuple[float, float]]:
        """Место (X, Y) каждой точки раскладки, в порядке её точек (по подписи кода)."""
        return [self._places[label] for label in layout.labels()]

    def encode_codes(self) -> dict[float, list[LayoutEncodedCode]]:
        segments = {dim.title: self._encoder.segment(dim.title) for dim in self._encoder.dimensions}
        self._payload = LayoutPayloadBuilder(
            similarity=settings.LAYOUT_SIMILARITY,
            lambda_threshold=settings.LAYOUT_LAMBDA_THRESHOLD,
            eta=settings.LAYOUT_ETA,
            metadata={
                settings.ENCODER_SIGNATURE_KEY: self._encoder.signature,
                "test": self._test,
                "stimulus_positions": [{"x": x, "y": y} for x, y in self._positions],
                "angles_per_position": settings.PINWHEEL_ANGLE_COUNT,
                "code_segments": segments,
            },
        )
        LOGGER.event(
            "pinwheel.stimulus",
            section=MULTI_DIM_CODES,
            data={
                "test": self._test,
                "positions": self._positions,
                "segments": segments,
                "angles_per_position": settings.PINWHEEL_ANGLE_COUNT,
                "stimuli": settings.PINWHEEL_ANGLE_COUNT * len(self._positions),
            },
        )
        period = settings.MNIST_ANGLE_MAX - settings.MNIST_ANGLE_MIN
        self._places = {}
        for index in range(settings.PINWHEEL_ANGLE_COUNT):
            angle = settings.MNIST_ANGLE_MIN + period * index / settings.PINWHEEL_ANGLE_COUNT
            for x, y in self._positions:
                _, code = self._encoder.encode(angle, x, y)
                label = f"angle={angle:.3f}, x={x:g}, y={y:g}"
                self._places[label] = (x, y)
                self._payload.add_code(label=label, hue=angle, code=code)
        LOGGER.event(
            "pinwheel.codes",
            section=MULTI_DIM_CODES,
            data={
                "test": self._test,
                "angles": settings.PINWHEEL_ANGLE_COUNT,
                "positions": len(self._positions),
                "stimuli": len(self._payload.records),
                "code_length": self._encoder.code_length,
                "expected_density": self._encoder.expected_density(),
            },
        )
        return self._payload.codes_by_hue()

    def build_layout(
        self, codes: Mapping[float, Sequence[LayoutEncodedCode]], *, params: TunedLayoutParams | None = None
    ) -> Layout:
        run_params = params or self._layout_tuner.tune(sum(len(bucket) for bucket in codes.values()))
        return Layout(
            codes,
            empty_ratio=self._empty_ratio,
            similarity=settings.LAYOUT_SIMILARITY,
            lambda_threshold=settings.LAYOUT_LAMBDA_THRESHOLD,
            eta=settings.LAYOUT_ETA,
            seed=settings.LAYOUT_RANDOM_SEED,
            use_gpu=settings.LAYOUT_USE_GPU,
            long_subset_size=run_params.long_subset_size,
            long_subset_refresh=run_params.long_subset_refresh,
            colorizer=EncoderCodeColorizer(
                min_hue=settings.LAYOUT_PSEUDO_COLOR_MIN_HUE,
                max_hue=settings.LAYOUT_PSEUDO_COLOR_MAX_HUE,
            ),
            long_distance=settings.LAYOUT_LONG_DISTANCE,
            short_distance=settings.LAYOUT_SHORT_DISTANCE,
            long_kernel=settings.LAYOUT_LONG_KERNEL,
            long_kernel_radius_min=settings.LAYOUT_LONG_KERNEL_RADIUS_MIN,
            long_kernel_width=settings.LAYOUT_LONG_KERNEL_WIDTH,
            component_period=settings.MNIST_ANGLE_MAX - settings.MNIST_ANGLE_MIN,
            **_sparse_layout_options(),
        )

    def run(self, *, save: bool = True) -> tuple[Layout, PinwheelQuality]:
        codes = self.encode_codes()
        run_params = self._layout_tuner.tune(sum(len(bucket) for bucket in codes.values()))
        layout = self.build_layout(codes, params=run_params)
        long_radius = max(
            settings.LAYOUT_ADAPTIVE_RADIUS_MIN,
            int(layout.width * settings.LAYOUT_ADAPTIVE_RADIUS_START_FACTOR),
        )
        adaptive_long = AdaptiveLayoutConfig(
            start_radius=long_radius,
            end_radius=settings.LAYOUT_ADAPTIVE_RADIUS_MIN,
            swap_ratio_trigger=settings.LAYOUT_ADAPTIVE_SWAP_TRIGGER,
            lambda_step=settings.LAYOUT_ADAPTIVE_LAMBDA_STEP,
            lambda_max=settings.LAYOUT_ADAPTIVE_LAMBDA_MAX,
            radius_schedule=settings.LAYOUT_ADAPTIVE_RADIUS_SCHEDULE,
            radius_factor=settings.LAYOUT_ADAPTIVE_RADIUS_TRIGGER_FACTOR,
            swap_window=settings.LAYOUT_ADAPTIVE_SWAP_WINDOW,
            temperature=settings.LAYOUT_ANNEAL_TEMPERATURE,
            temperature_radius_max=int(layout.width * settings.LAYOUT_ANNEAL_RADIUS_MAX_FACTOR),
            temperature_radius_min=settings.LAYOUT_ANNEAL_RADIUS_MIN,
        )
        layout.run(
            steps=run_params.long_steps,
            pairs_per_step=run_params.long_pairs_per_step,
            pair_radius=long_radius,
            mode="long",
            min_swap_ratio=settings.LAYOUT_MIN_SWAP_RATIO,
            min_swap_window=settings.LAYOUT_MIN_SWAP_WINDOW,
            log_every=settings.LAYOUT_LOG_EVERY_LONG,
            step_offset=1,
            adaptive_params=adaptive_long,
            energy_radius=settings.LAYOUT_ENERGY_RADIUS,
            energy_every=settings.LAYOUT_ENERGY_EVAL_EVERY,
            energy_target=settings.LAYOUT_ENERGY_TARGET,
            log_visuals=settings.LAYOUT_LOG_VISUALS,
        )
        step_offset = 1 + layout.last_steps
        short_local_radius = run_params.short_local_radius
        short_radius_start = max(
            settings.LAYOUT_ADAPTIVE_RADIUS_MIN,
            min(
                int(max(1, round(short_local_radius * settings.LAYOUT_SHORT_ADAPTIVE_RADIUS_FACTOR))),
                int(layout.width * settings.LAYOUT_ADAPTIVE_RADIUS_START_FACTOR),
            ),
        )
        adaptive_short = AdaptiveLayoutConfig(
            start_radius=short_radius_start,
            end_radius=settings.LAYOUT_ADAPTIVE_RADIUS_MIN,
            swap_ratio_trigger=settings.LAYOUT_ADAPTIVE_SWAP_TRIGGER,
            lambda_step=settings.LAYOUT_ADAPTIVE_LAMBDA_STEP,
            lambda_max=settings.LAYOUT_ADAPTIVE_LAMBDA_MAX,
            radius_schedule=settings.LAYOUT_SHORT_ADAPTIVE_RADIUS_SCHEDULE,
            radius_factor=settings.LAYOUT_ADAPTIVE_RADIUS_TRIGGER_FACTOR,
            swap_window=settings.LAYOUT_ADAPTIVE_SWAP_WINDOW,
        )
        short_optim = ShortLayoutOptimConfig(
            energy_radius=run_params.short_energy_radius,
            energy_recalc_every=run_params.short_energy_recalc_every,
            energy_eps=settings.LAYOUT_SHORT_ENERGY_EPS,
            use_weighted_first_point=settings.LAYOUT_SHORT_WEIGHTED_FIRST,
            similarity_cutoff=settings.LAYOUT_SHORT_SIMILARITY_CUTOFF,
            partitions=settings.LAYOUT_SHORT_PARTITIONS,
        )
        layout.run(
            steps=run_params.short_steps,
            pairs_per_step=run_params.short_pairs_per_step,
            pair_radius=short_radius_start,
            mode="short",
            local_radius=short_local_radius,
            min_swap_ratio=settings.LAYOUT_SHORT_MIN_SWAP_RATIO,
            min_swap_window=settings.LAYOUT_MIN_SWAP_WINDOW,
            log_every=settings.LAYOUT_LOG_EVERY_SHORT,
            step_offset=step_offset,
            adaptive_params=adaptive_short,
            short_optim=short_optim,
            log_visuals=settings.LAYOUT_LOG_VISUALS,
        )
        flat_codes = [entry.code for angle in sorted(codes) for entry in codes[angle]]
        quality = self._quality.evaluate(layout, flat_codes, self.places(layout))
        LOGGER.event(
            "pinwheel.result",
            section=MAPPING_CONTINUITY,
            data={
                "test": self._test,
                "positions": len(self._positions),
                "points": len(flat_codes),
                "grid": [int(layout.width), int(layout.height)],
                "empty_ratio": self._empty_ratio,
                "angle_overlap": self.angle_overlap,
                "smooth_mode": bool(settings.LAYOUT_SMOOTH_PINWHEELS),
                **quality.as_mapping(),
            },
        )
        if save:
            self._save(layout)
        return layout, quality

    def _save(self, layout: Layout) -> None:
        if self._payload is None:
            raise RuntimeError("encode_codes must be called before saving the pinwheel layout")
        for path in self.images + (self._layout_path,):
            directory = os.path.dirname(path)
            if directory:
                os.makedirs(directory, exist_ok=True)
        Image.fromarray(layout.render_image()).save(self._output_path)
        Image.fromarray(
            layout.render_component_image(period=settings.MNIST_ANGLE_MAX - settings.MNIST_ANGLE_MIN)
        ).save(self._component_output_path)
        Image.fromarray(
            layout.render_energy_image(layout.point_energies(settings.ACTIVATION_POINT_ENERGY_RADIUS))
        ).save(self._energy_output_path)
        place_image = PinwheelPlaceMap(layout, self.places(layout)).image()
        Image.fromarray(place_image).save(self._place_output_path)
        self._payload.save_base(self._layout_path)
        layout.save_json(self._layout_path)
        LOGGER.event(
            "pinwheel.image.save",
            section=OUTSIDE_ARTICLE,
            data={
                "test": self._test,
                "image": self._output_path,
                "component_image": self._component_output_path,
                "energy_image": self._energy_output_path,
                "place_image": self._place_output_path,
                "layout": self._layout_path,
            },
            visuals=[LOGGER.visual_image(RerunViewerBlueprint.PLACE_MAP, place_image, static=True)],
        )


@dataclass
class HyperpinwheelRun:
    """Одна раскладка эталонного теста: перекрытие детекторов угла, опыт, его карта, качество и вес угла и места в коде."""

    angle_overlap: float
    experiment: PinwheelExperiment
    layout: Layout
    quality: PinwheelQuality
    balance: Mapping[str, float]


class HyperpinwheelReference:
    """Эталонный тест гиперпинвила (вне статьи; слово автора 2026-12-02: «это будет эталонный тест — так и должно
    раскладываться пространство; этим тестом мы показываем переход влияния битов в коде от позиции к углу»).

    Матрица мест 4 × 4 по 360 углов (тест «hyperpinwheel») раскладывается при каждом перекрытии детекторов угла из
    HYPERPINWHEEL_ANGLE_OVERLAPS (0.8, 0.85, 0.9). Чем шире детекторы угла, тем больше бит угла в общем коде:
    при 0.8 места лежат решёткой и в каждом свой пинвил (гиперпинвил), при 0.85 угол перевешивает место — один
    пинвил угла, места кольцами, при 0.9 — один пинвил на всю карту. Раскладка — как у пинвила (§5.13.2).
    """

    def __init__(self, overlaps: Sequence[float] | None = None, **paths: str | None) -> None:
        # None — перекрытия из настроек в момент создания; paths — пути PinwheelExperiment (к ним добавится «-ov…»).
        self._overlaps = tuple(float(v) for v in (settings.HYPERPINWHEEL_ANGLE_OVERLAPS if overlaps is None else overlaps))
        if not self._overlaps:
            raise ValueError("HYPERPINWHEEL_ANGLE_OVERLAPS must not be empty")
        self._paths = paths

    @property
    def overlaps(self) -> tuple[float, ...]:
        return self._overlaps

    def experiments(self) -> list[PinwheelExperiment]:
        return [PinwheelExperiment(test="hyperpinwheel", angle_overlap=v, **self._paths) for v in self._overlaps]

    def run(self, *, save: bool = True) -> list[HyperpinwheelRun]:
        runs = []
        for experiment in self.experiments():
            balance = experiment.code_balance()
            layout, quality = experiment.run(save=save)
            layout.release_device()  # видеопамять — следующей раскладке; клетки и подписи карта держит в памяти
            runs.append(HyperpinwheelRun(experiment.angle_overlap, experiment, layout, quality, balance))
        LOGGER.event(
            "pinwheel.reference",
            section=MAPPING_CONTINUITY,
            data={
                "overlaps": list(self._overlaps),
                "angle_share": [run.balance["angle_share"] for run in runs],
                "place_angle_ratio": [run.balance["place_angle_ratio"] for run in runs],
                "singularities": [run.quality.singularities for run in runs],
                "place_fragments": [run.quality.place_fragments for run in runs],
                "mean_neighbour_shift": [run.quality.mean_neighbour_shift for run in runs],
                "note": "эталонный тест гиперпинвила: переход влияния бит в коде от места к углу",
            },
        )
        return runs
