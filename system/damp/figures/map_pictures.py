"""Карты уровней цикла картинками — то же, что цикл показывает в Rerun (figures/rerun_cycle.py).

Rerun рисует карту только в своём окне и файлов картинок сам не пишет. Поэтому карта каждого уровня сохраняется рядом:
те же точки и те же цвета, что уходят в Rerun по путям `pipeline/s3_layout/map` (карта памяти уровня, этап 3) и
`pipeline/s7_recognition/top_map` (карта верхних деталей, этап 7). Файлы пишутся по ходу прогона, как только карта
готова, — и при открытом окне Rerun, и без него (RERUN=off), и при повторе шагов из кеша.

Вне статьи: показ итога раскладки (§5); на счёт не влияет.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from damp import settings
from damp.article_refs import OUTSIDE_ARTICLE
from damp.cycle.ladder_trace import LadderObserver, LadderTopTrace
from damp.logging import LOGGER


class MapPictures(LadderObserver):
    """Наблюдатель прогона цикла: карта каждого уровня и карта верхних деталей — файлами PNG (LADDER_SAVE_MAP_PICTURES).

    Папка прогона — root/<время>-<число обучающих цифр>-<имя файла настроек>, где root — папка LADDER_MAP_PICTURES_DIR рядом
    с рабочими файлами прогона (LADDER_FILE_PREFIX): каждый прогон пишет в свою папку и прежних картинок не затирает. Файлы: `level<N>-map.png` — карта памяти уровня N (цвет точки — цифра;
    у карты уровня 0 — угол штриха, как в Rerun, §5.13.2), `top-map.png` — карта верхних деталей.
    """

    RADIUS = 0.45  # радиус точки карты в клетках — как у точек карты в Rerun (CycleRerunView._show_memory)
    BACKGROUND = (14, 15, 18)  # фон двумерных видов Rerun (CycleBlueprint)

    def __init__(self, count: int, root: "str | Path") -> None:
        self.count = int(count)
        self.root = Path(root)  # папка, в которой лежат папки прогонов
        self.saved: list[str] = []  # файлы этого прогона, по порядку записи
        self._folder: Path | None = None

    @property
    def folder(self) -> Path:
        """Папка картинок прогона; создаётся при первой записи."""
        if self._folder is None:
            stem = f"{time.strftime('%Y%m%d-%H%M%S')}-{self.count}-{Path(settings.CONFIG_PATH).stem}"
            folder, number = self.root / stem, 1
            while folder.exists():  # два прогона в одну секунду: вторая папка — с номером
                number += 1
                folder = self.root / f"{stem}-{number}"
            folder.mkdir(parents=True)
            self._folder = folder
        return self._folder

    @staticmethod
    def cell_size(height: int, width: int) -> int:
        """Сторона клетки на картинке, пикселей: LADDER_MAP_PICTURE_CELL, но не больше, чем даёт предел стороны
        картинки LADDER_MAP_PICTURE_MAX_SIDE (большие карты рисуются мельче), и не меньше 1."""
        limit = int(settings.LADDER_MAP_PICTURE_MAX_SIDE) // max(1, int(height), int(width))
        return max(1, min(int(settings.LADDER_MAP_PICTURE_CELL), limit))

    @classmethod
    def render(cls, cells: "np.ndarray", colours: "np.ndarray", size: tuple[int, int], cell: int) -> "np.ndarray":
        """Карта картинкой: точка карты — кружок радиуса RADIUS клетки в своей клетке (строка, столбец), цвет — её
        цвет; пустые клетки — фон. Возвращает массив (высота · cell) × (ширина · cell) × 3, uint8."""
        height, width, cell = int(size[0]), int(size[1]), int(cell)
        image = np.empty((height * cell, width * cell, 3), dtype=np.uint8)
        image[:] = cls.BACKGROUND
        cells = np.asarray(cells, dtype=np.int64).reshape(-1, 2)
        colours = np.asarray(colours, dtype=np.uint8).reshape(-1, 3)
        offset = (np.arange(cell, dtype=np.float64) + 0.5) / cell - 0.5  # центр пикселя от центра клетки, в клетках
        inside = offset[:, None] ** 2 + offset[None, :] ** 2 <= cls.RADIUS ** 2
        if not inside.any():
            inside[cell // 2, cell // 2] = True
        rows, columns = cells[:, 0] * cell, cells[:, 1] * cell
        for dy, dx in zip(*np.nonzero(inside)):
            image[rows + int(dy), columns + int(dx)] = colours
        return image

    @staticmethod
    def class_colours(labels: "np.ndarray") -> "np.ndarray":
        """Цвет точки по её цифре — как в Rerun: оттенок = цифра · LADDER_CLASS_HUE_STEP (AnnotationContext цикла)."""
        from damp.figures.rerun_cycle import hue_colour

        labels = np.asarray(labels, dtype=np.int64)
        step = float(settings.LADDER_CLASS_HUE_STEP)
        table = np.asarray([hue_colour(k * step) for k in range(int(labels.max()) + 1 if labels.size else 1)], dtype=np.uint8)
        return table[labels]

    @staticmethod
    def angle_colours(angles: "np.ndarray") -> "np.ndarray":
        """Цвет точки карты уровня 0 по углу её штриха — как в Rerun и у штрихов этапа 1 (пинвил, §5.13.2)."""
        from damp.figures.rerun_cycle import hue_colour
        from damp.figures.style import stick_hue

        return np.asarray([hue_colour(stick_hue(angle)) for angle in np.asarray(angles, dtype=np.float64)], dtype=np.uint8)

    def save(self, name: str, level: int, cells: "np.ndarray", colours: "np.ndarray", size: tuple[int, int], colour: str) -> str:
        """Пишет карту в файл name папки прогона и отмечает это в журнале; возвращает путь файла."""
        from PIL import Image

        cell = self.cell_size(int(size[0]), int(size[1]))
        path = self.folder / name
        Image.fromarray(self.render(cells, colours, size, cell)).save(path)
        self.saved.append(str(path))
        LOGGER.event(
            "figures.map_picture",
            section=OUTSIDE_ARTICLE,
            data={
                "level": int(level),
                "points": int(np.asarray(cells).reshape(-1, 2).shape[0]),
                "map_size": [int(size[0]), int(size[1])],
                "cell": cell,
                "colour": colour,
                "path": path.as_posix(),
                "note": "карта уровня картинкой — те же точки и цвета, что в Rerun; пишется и без окна Rerun",
            },
        )
        return str(path)

    # ------------------------------------------------------------------ наблюдатель
    def part(self, number: int, name: str, values: dict) -> None:
        """Карта памяти уровня number готова (часть «memory», этап 3) — в файл `level<N>-map.png`."""
        if name != "memory":
            return
        angle = values.get("map_angle")
        if int(number) == 0 and angle is not None:
            colours, colour = self.angle_colours(angle), "угол штриха"
        else:
            colours, colour = self.class_colours(values["map_labels"]), "цифра"
        self.save(f"level{int(number)}-map.png", int(number), values["map_cells"], colours, values["map_size"], colour)

    def top(self, trace: LadderTopTrace) -> None:
        """Карта верхних деталей готова (этап 7) — в файл `top-map.png`."""
        if trace.map_cells is None:
            return
        self.save("top-map.png", int(trace.level), trace.map_cells, self.class_colours(trace.map_labels), trace.map_size, "цифра")
