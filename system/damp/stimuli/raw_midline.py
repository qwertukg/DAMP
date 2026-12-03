"""Этап 1: середина линии на голой картинке MNIST 28×28 — векторные палки для кодера кругов (вне статьи; доработка).

Замысел автора проекта (2026-12-03): тот же смысл, что у StrokeMidline (середина линии — след ручки, а не два края), но
на голой картинке — без увеличения, контраста и сглаживания; упрощённый вариант: «получаем точки, соединяем их».

    1. чернила — пиксели не темнее level (как у контура, MNIST_CONTOUR_LEVEL);
    2. утоньшение Чжана — Суена стягивает чернила до линии в 1 пиксель (связность сохраняется);
    3. точка линии сдвигается в центр тяжести яркости пикселей во вписанном в линию круге (радиус — расстояние до края
       + 0.5 пикселя): края MNIST полупрозрачны и сами показывают, где середина, — точка встаёт подпиксельно;
    4. выравнивание вдоль линии: точка с двумя соседями по линии подтягивается к ним, p ← (a + 2p + b) / 4, rounds раз;
       концы и развилки на месте. Картинка не сглаживается — только ход самой линии;
    5. палка — отрезок между соседними точками линии (соседи по стороне или углу; диагональ, у которой есть общий сосед
       по стороне, лишняя). Угол палки — поперёк линии, 0…180° без стрелки (как у штрихов середины линии), ось Y вверх.

Известное: утоньшение укорачивает концы линий (на 1–2 пикселя) и изгибает линию у развилки (правая палочка четвёрки
у перекладины уходит в сторону, а не идёт прямо в ножку).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from damp.article_refs import OUTSIDE_ARTICLE
from damp.logging import LOGGER


@dataclass(frozen=True)
class MidlineSticks:
    """Палки середины линии одной картинки: центр (y, x) в пикселях (центр пикселя — целое), угол поперёк линии
    0…180° (ось Y вверх) и длина в пикселях."""

    y: "np.ndarray"
    x: "np.ndarray"
    angle: "np.ndarray"
    length: "np.ndarray"

    @property
    def count(self) -> int:
        return int(self.y.shape[0])


@dataclass(frozen=True)
class RawMidline:
    """Середина линии на голой картинке 28×28: утоньшение, подпиксельный сдвиг по яркости, выравнивание вдоль линии
    (вне статьи; замысел автора 2026-12-03).

    Args:
        level: чернила — пиксели не темнее этого (доля от 255).
        rounds: сколько раз точка подтягивается к двум соседям по линии (0 — не подтягивается).
        split: на сколько равных частей делится отрезок между соседними точками (1 — не делится); у частей угол
            отрезка (автор 2026-12-03: «векторные отрезки слишком крупные, надо сделать меньше — на изломе появится
            штрих и красных детекторов больше задействуется»).
    """

    level: float
    rounds: int
    split: int = 1

    # Соседи по стороне и углу, у каждой пары — один раз: вправо, вниз, вниз-вправо, вниз-влево.
    STEPS = ((0, 1), (1, 0), (1, 1), (1, -1))

    @property
    def signature(self) -> str:
        """Подпись способа для кеша."""
        text = f"raw_midline(level={self.level:g},rounds={int(self.rounds)}"
        return text + (f",split={int(self.split)})" if int(self.split) > 1 else ")")

    @staticmethod
    def thin(mask: "np.ndarray") -> "np.ndarray":
        """Утоньшение Чжана — Суена: граничные пиксели снимаются двумя подшагами, пока не останется линия в 1 пиксель."""
        m = np.pad(np.asarray(mask, dtype=np.uint8), 1)
        while True:
            changed = False
            for step in (0, 1):
                p2, p3, p4 = m[:-2, 1:-1], m[:-2, 2:], m[1:-1, 2:]
                p5, p6, p7 = m[2:, 2:], m[2:, 1:-1], m[2:, :-2]
                p8, p9 = m[1:-1, :-2], m[:-2, :-2]
                ring = (p2, p3, p4, p5, p6, p7, p8, p9, p2)
                neighbours = sum(part.astype(np.int16) for part in ring[:8])
                turns = sum(((ring[k] == 0) & (ring[k + 1] == 1)).astype(np.int16) for k in range(8))
                first, second = (p2 * p4 * p6, p4 * p6 * p8) if step == 0 else (p2 * p4 * p8, p2 * p6 * p8)
                drop = (m[1:-1, 1:-1] == 1) & (neighbours >= 2) & (neighbours <= 6) & (turns == 1) & (first == 0) & (second == 0)
                if drop.any():
                    m[1:-1, 1:-1][drop] = 0
                    changed = True
            if not changed:
                return m[1:-1, 1:-1].astype(bool)

    def sticks(self, image: "np.ndarray") -> MidlineSticks:
        """Палки середины линии картинки image (28×28, 0…255, белая цифра на чёрном)."""
        from scipy import ndimage

        values = np.asarray(image, dtype=np.float64) / 255.0
        ink = values >= float(self.level)
        line = self.thin(ink)
        rows, cols = np.nonzero(line)
        index = {(int(r), int(c)): k for k, (r, c) in enumerate(zip(rows.tolist(), cols.tolist()))}
        edges: list[tuple[int, int]] = []
        for (r, c), k in index.items():
            for dr, dc in self.STEPS:
                other = index.get((r + dr, c + dc))
                if other is None:
                    continue
                if dr and dc and ((r + dr, c) in index or (r, c + dc) in index):
                    continue  # диагональ при общем соседе по стороне — лишняя
                edges.append((k, other))
        nothing = np.zeros(0, dtype=np.float64)
        if not edges:
            self._log(int(ink.sum()), int(rows.shape[0]), 0)
            return MidlineSticks(nothing, nothing, nothing, nothing)
        # Подпиксельный сдвиг: центр тяжести яркости во вписанном круге.
        distance = ndimage.distance_transform_edt(ink)
        grid_r, grid_c = np.mgrid[0 : values.shape[0], 0 : values.shape[1]]
        points = np.column_stack([rows, cols]).astype(np.float64)
        for k, (r, c) in enumerate(zip(rows.tolist(), cols.tolist())):
            weight = values * (np.hypot(grid_r - r, grid_c - c) <= distance[r, c] + 0.5)
            total = float(weight.sum())
            if total > 0.0:
                points[k] = (float((weight * grid_r).sum()) / total, float((weight * grid_c).sum()) / total)
        # Выравнивание вдоль линии: точки с двумя соседями по линии.
        pairs = np.asarray(edges, dtype=np.int64)
        neighbours: list[list[int]] = [[] for _ in range(points.shape[0])]
        for a, b in edges:
            neighbours[a].append(b)
            neighbours[b].append(a)
        middle = np.asarray([k for k, near in enumerate(neighbours) if len(near) == 2], dtype=np.int64)
        if middle.shape[0]:
            left = np.asarray([neighbours[k][0] for k in middle], dtype=np.int64)
            right = np.asarray([neighbours[k][1] for k in middle], dtype=np.int64)
            for _ in range(int(self.rounds)):
                moved = points.copy()
                moved[middle] = (points[left] + 2.0 * points[middle] + points[right]) / 4.0
                points = moved
        start, end = points[pairs[:, 0]], points[pairs[:, 1]]
        dy, dx = end[:, 0] - start[:, 0], end[:, 1] - start[:, 1]
        along = np.degrees(np.arctan2(-dy, dx))  # ось Y вверх
        parts = max(1, int(self.split))
        if parts == 1:
            centre_y, centre_x = (start[:, 0] + end[:, 0]) / 2.0, (start[:, 1] + end[:, 1]) / 2.0
        else:
            share = (np.arange(parts, dtype=np.float64) + 0.5) / parts  # центры частей вдоль отрезка
            centre_y = (start[:, 0:1] + share[None, :] * dy[:, None]).ravel()
            centre_x = (start[:, 1:2] + share[None, :] * dx[:, None]).ravel()
        found = MidlineSticks(
            y=centre_y,
            x=centre_x,
            angle=np.repeat(np.mod(along + 90.0, 180.0), parts),
            length=np.repeat(np.hypot(dy, dx) / parts, parts),
        )
        self._log(int(ink.sum()), int(points.shape[0]), found.count)
        return found

    def _log(self, ink: int, points: int, sticks: int) -> None:
        LOGGER.event(
            "stimuli.raw_midline",
            section=OUTSIDE_ARTICLE,
            data={
                "ink_pixels": ink,
                "line_points": points,
                "sticks": sticks,
                "method": self.signature,
                "note": "середина линии на голой картинке 28×28: утоньшение, центр яркости во вписанном круге, "
                "выравнивание вдоль линии; палка — отрезок между соседними точками, угол поперёк линии 0…180° "
                "(замысел автора 2026-12-03)",
            },
        )
