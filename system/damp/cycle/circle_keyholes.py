"""Этап 6: размер окон внимания по уровням — от круга кодера кругов до всей картинки (вне статьи; замысел автора 2026-12-03).

Автор: «начинать с окна размером с минимальный первичный детектор позиции (наши круги) и увеличивать до уровня 0»,
«начиная с уровня 4», «надо только рост размера поменять»; затем «ростить окно, возможно, нужно плавнее, возможно,
сильно плавнее и больше уровней — небольшой прирост атомарных деталей на уровень, медленное выделение кластеров
классов». Окна строятся как прежде (KeyholeBuilder, PlaneFieldBuilder: окно на элементе, по кластеру похожих соседей,
§6.4), меняется только их радиус: у уровня цикла n — радиус круга кодера уровня LADDER_KEYHOLE_CIRCLES_FROM, умноженный
на LADDER_KEYHOLE_GROWTH^(n − 1), пока не дорастёт до круга уровня 0 (на всю картинку) — это последний уровень цикла.
При LADDER_KEYHOLE_GROWTH = 2 радиусы окон — ровно круги кодера уровней LADDER_KEYHOLE_CIRCLES_FROM … 0.
"""

from __future__ import annotations

import math

from damp import settings
from damp.encoding.circle_code import CircleAngleCoder


class CircleKeyholePlan:
    """Радиус окон уровня цикла по кругам кодера и рост за уровень (LADDER_KEYHOLE_CIRCLES_FROM, LADDER_KEYHOLE_GROWTH)."""

    @staticmethod
    def start() -> "int | None":
        """Уровень кругов кодера у окон уровня цикла 1; None — радиус по кластеру (прежнее)."""
        value = settings.LADDER_KEYHOLE_CIRCLES_FROM
        if value is None or not settings.LADDER_LEVEL0 or settings.LADDER_LEVEL0_ENCODER != "circles":
            return None
        return int(value)

    @staticmethod
    def _cell_radius(level: int) -> float:
        """Радиус круга кодера уровня level в клетках сетки штрихов (как места элементов, CircleAngleCoder.atom_rows)."""
        coder = CircleAngleCoder.from_settings()
        if not 0 <= int(level) < len(coder.layers):
            raise ValueError(f"LADDER_KEYHOLE_CIRCLES_FROM: у кодера кругов уровни 0…{len(coder.layers) - 1}, а не {level}")
        scale = float(settings.MNIST_SOBEL_UPSCALE) if settings.MNIST_SOBEL_UPSCALE_ENABLED else 1.0
        return float(coder.layers[int(level)].radius) * scale / float(settings.MNIST_PATCH_SIZE)

    @classmethod
    def radii(cls) -> "tuple[float, ...] | None":
        """Радиусы окон всех уровней цикла (клетки): старт × рост^k, последний — круг уровня 0; None — по кластеру."""
        start = cls.start()
        if start is None:
            return None
        growth = float(settings.LADDER_KEYHOLE_GROWTH)
        if growth <= 1.0:
            raise ValueError("LADDER_KEYHOLE_GROWTH должен быть больше 1")
        first, whole = cls._cell_radius(start), cls._cell_radius(0)
        count = max(1, int(math.ceil(math.log(whole / first) / math.log(growth) - 1e-9))) if whole > first else 0
        return tuple(min(first * growth**k, whole) for k in range(count)) + (whole,)

    @classmethod
    def levels(cls) -> "int | None":
        """Сколько уровней цикла: до окна на всю картинку включительно; None — по LADDER_CLUSTER_LEVELS."""
        radii = cls.radii()
        return None if radii is None else len(radii)

    @classmethod
    def radius(cls, number: int) -> "float | None":
        """Радиус окон уровня цикла number в клетках; None — по кластеру."""
        radii = cls.radii()
        if radii is None:
            return None
        if not 1 <= int(number) <= len(radii):
            raise ValueError(f"уровень цикла {number}: окна растут до круга на всю картинку за {len(radii)} уровней")
        return radii[int(number) - 1]

    @classmethod
    def circle_level(cls, number: int) -> "float | None":
        """Для ключа кеша окон: радиус окон уровня цикла (клетки) либо None."""
        return cls.radius(number)
