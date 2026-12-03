"""Этап 1 при кодере кругов (LADDER_LEVEL0_ENCODER = "circles"): атомы картинки — круги последнего слоя с сигналом
(вне статьи; замысел автора проекта 2026-12-03).

Вместо штрихов (детекторы над точками середины линии увеличенной картинки) — круги кодера CircleAngleCoder над палками
середины линии голой картинки 28×28 (RawMidline). Строка атома — как у штриха: угол (средний угол палок в круге,
0…180°), место (центр круга в клетках сетки штрихов, чтобы окна уровней мерили места в прежних единицах), сила
(суммарная длина палок в круге; нормируется внутри картинки в DigitAtoms.from_rows), полудлина поля (радиус круга).
Код атома (биты кругов цепочки и соседей) считается на уровне 0 по той же картинке (StrokeLevel, CircleLevelCodes).
"""
from __future__ import annotations

import numpy as np

from damp import settings
from damp.encoding.circle_code import CircleAngleCoder


class CircleAtomExtractor:
    """Атомы картинки кругами — тот же вид, что у извлечения штрихов (extract, stimulus_mode, patch_size)."""

    def __init__(self, coder: "CircleAngleCoder | None" = None) -> None:
        self.coder = coder if coder is not None else CircleAngleCoder.from_settings()
        self.patch_size = int(settings.MNIST_PATCH_SIZE)
        self.scale = int(settings.MNIST_SOBEL_UPSCALE) if settings.MNIST_SOBEL_UPSCALE_ENABLED else 1

    @property
    def stimulus_mode(self) -> str:
        """Подпись способа для кеша раскладки."""
        return f"{self.coder.signature},cells(scale={self.scale},patch={self.patch_size})"

    def extract(self, image: "np.ndarray", label: int, with_magnitude: bool = False) -> dict[int, list]:
        """Атомы картинки: {label: [(угол, x, y, сила, полудлина поля), …]} (без with_magnitude — (угол, x, y)).
        Картинка переводится в 0…255 так же, как на уровне 0 (CircleAngleCoder.image_of)."""
        sight = self.coder.see(self.coder.image_of(image))
        self.coder.log(sight)
        rows = self.coder.atom_rows(sight, scale=float(self.scale), patch=float(self.patch_size))
        found = [tuple(float(v) for v in row) for row in rows]
        if not with_magnitude:
            found = [row[:3] for row in found]
        return {int(label): found}
