"""Карты уровней цикла картинками — то же, что цикл показывает в Rerun (figures/rerun_cycle.py).

Rerun рисует карту только в своём окне и файлов картинок сам не пишет. Поэтому карта каждого уровня сохраняется рядом:
те же точки и те же цвета, что уходят в Rerun по путям `pipeline/s3_layout/map` (карта памяти уровня, этап 3) и
`pipeline/s7_recognition/top_map` (карта верхних деталей, этап 7). Файлы пишутся по ходу прогона, как только карта
готова, — и при открытом окне Rerun, и без него (RERUN=off), и при повторе шагов из кеша. В конце прогона все карты
собираются на один лист — коллаж `collage.png` с подписями карт и паспортом прогона (настройки, число цифр, время).

Вне статьи: показ итога раскладки (§5); на счёт не влияет.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from damp import settings
from damp.article_refs import OUTSIDE_ARTICLE
from damp.cycle.ladder_trace import LadderObserver, LadderRunTrace, LadderTopTrace
from damp.logging import LOGGER


class MapPictures(LadderObserver):
    """Наблюдатель прогона цикла: карта каждого уровня и карта верхних деталей — файлами PNG (LADDER_SAVE_MAP_PICTURES).

    Папка прогона — root/<время>-<число обучающих цифр>-<имя файла настроек>, где root — папка LADDER_MAP_PICTURES_DIR рядом
    с рабочими файлами прогона (LADDER_FILE_PREFIX): каждый прогон пишет в свою папку и прежних картинок не затирает. Файлы: `level<N>-map.png` — карта памяти уровня N (цвет точки — цифра;
    у карты уровня 0 — угол штриха, как в Rerun, §5.13.2), `top-map.png` — карта верхних деталей, `collage.png` — все
    карты прогона на одном листе: над каждой — уровень, число точек, сетка, доля соседних клеток той же цифры и узнавание
    по уровню; в шапке — файл настроек, число цифр, время, версия и значения настроек из LADDER_MAP_COLLAGE_SETTINGS
    (автор 2026-12-04: «для каждого прогона делай коллаж из этих картинок, с подписями и параметрами прогона»).
    """

    RADIUS = 0.45  # радиус точки карты в клетках — как у точек карты в Rerun (CycleRerunView._show_memory)
    BACKGROUND = (14, 15, 18)  # фон двумерных видов Rerun (CycleBlueprint)

    def __init__(self, count: int, root: "str | Path") -> None:
        self.count = int(count)
        self.root = Path(root)  # папка, в которой лежат папки прогонов
        self.saved: list[str] = []  # файлы этого прогона, по порядку записи
        self.maps: list[dict] = []  # записанные карты: файл, уровень, число точек, сетка, чем раскрашена, согласие соседей
        self.ranges: dict[str, tuple[int, int]] = {}  # группы картинок прогона (обучающие, проверочные)
        self._folder: Path | None = None
        self._stamp = ""
        missing = [name for name in settings.LADDER_MAP_COLLAGE_SETTINGS if not hasattr(settings, name)]
        if missing:  # сразу, а не в конце прогона
            raise ValueError(f"LADDER_MAP_COLLAGE_SETTINGS: нет таких настроек — {missing}")

    @property
    def folder(self) -> Path:
        """Папка картинок прогона; создаётся при первой записи."""
        if self._folder is None:
            self._stamp = time.strftime("%Y-%m-%d %H:%M:%S")
            stem = f"{self._stamp.replace('-', '').replace(':', '').replace(' ', '-')}-{self.count}-{Path(settings.CONFIG_PATH).stem}"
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

    @staticmethod
    def same_label(cells: "np.ndarray", labels: "np.ndarray", size: tuple[int, int]) -> float:
        """Доля пар соседних занятых клеток (по горизонтали и вертикали) с одной цифрой — та же мерка, что
        LabelMapQuality (decode/map_quality.py; ср. рис. 16, §5.13.2), по клеткам и цифрам точек карты."""
        grid = np.full((int(size[0]), int(size[1])), -1, dtype=np.int64)
        cells = np.asarray(cells, dtype=np.int64).reshape(-1, 2)
        grid[cells[:, 0], cells[:, 1]] = np.asarray(labels, dtype=np.int64)
        pairs = same = 0
        for first, second in ((grid[:, :-1], grid[:, 1:]), (grid[:-1, :], grid[1:, :])):
            occupied = (first >= 0) & (second >= 0)
            pairs += int(np.count_nonzero(occupied))
            same += int(np.count_nonzero(occupied & (first == second)))
        return same / pairs if pairs else 0.0

    def save(self, name: str, level: int, cells: "np.ndarray", colours: "np.ndarray", size: tuple[int, int], colour: str,
             labels: "np.ndarray | None" = None, top: bool = False) -> str:
        """Пишет карту в файл name папки прогона и отмечает это в журнале; возвращает путь файла. labels — цифры точек
        (для подписи коллажа: согласие соседей), top — это карта верхних деталей."""
        from PIL import Image

        cell = self.cell_size(int(size[0]), int(size[1]))
        path = self.folder / name
        Image.fromarray(self.render(cells, colours, size, cell)).save(path)
        self.saved.append(str(path))
        self.maps.append({
            "path": str(path), "level": int(level), "top": bool(top), "colour": colour,
            "points": int(np.asarray(cells).reshape(-1, 2).shape[0]), "size": (int(size[0]), int(size[1])),
            "same_label": None if labels is None else self.same_label(cells, labels, size),
        })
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
            colours, colour, labels = self.angle_colours(angle), "угол штриха", None
        else:
            colours, colour, labels = self.class_colours(values["map_labels"]), "цифра", values["map_labels"]
        self.save(f"level{int(number)}-map.png", int(number), values["map_cells"], colours, values["map_size"], colour, labels)

    def top(self, trace: LadderTopTrace) -> None:
        """Карта верхних деталей готова (этап 7) — в файл `top-map.png`."""
        if trace.map_cells is None:
            return
        self.save("top-map.png", int(trace.level), trace.map_cells, self.class_colours(trace.map_labels), trace.map_size, "цифра",
                  trace.map_labels, top=True)

    def start(self, trace: LadderRunTrace) -> None:
        """Группы картинок прогона — для паспорта в шапке коллажа."""
        self.ranges = {name: (int(first), int(last)) for name, (first, last) in dict(trace.ranges).items()}

    def finish(self, reports: list, accuracy: dict | None) -> None:
        """Конец прогона: все записанные карты — на один лист `collage.png`."""
        if self.maps:
            self.collage(reports, accuracy)

    # ------------------------------------------------------------------ коллаж
    @staticmethod
    def _percent(values: dict | None) -> str | None:
        """Точность при k = 1 (либо при наименьшем k) в процентах; None — мерки нет."""
        if not values:
            return None
        key = 1 if 1 in values else sorted(values)[0]
        return f"{100.0 * float(values[key]):.1f} %"

    def passport(self) -> tuple[str, list[str]]:
        """Заголовок и строки паспорта прогона: файл настроек, число цифр, время, версия; значения настроек."""
        from damp import __version__

        groups = {"train": "обучающих", "validation": "отложенных", "test": "проверочных"}
        pictures = [f"{last - first} {groups[name]}" for name, (first, last) in self.ranges.items() if name in groups and last > first]
        title = " · ".join(["Карты уровней прогона", Path(settings.CONFIG_PATH).stem, ", ".join(pictures) or f"{self.count} обучающих",
                            self._stamp, f"DAMP {__version__}"])
        return title, [f"{name} = {self._value(getattr(settings, name))}" for name in settings.LADDER_MAP_COLLAGE_SETTINGS]

    @staticmethod
    def _value(value: object) -> str:
        """Значение настройки для паспорта: строка — в кавычках, кортеж — списком, как в файле настроек."""
        if isinstance(value, str):
            return f'"{value}"'
        if isinstance(value, (tuple, list)):
            return "[" + ", ".join(MapPictures._value(item) for item in value) + "]"
        return str(value)

    def captions(self, item: dict, reports: list, accuracy: dict | None) -> list[str]:
        """Подпись карты в коллаже: что за карта; точки и сетка; согласие соседей и узнавание."""
        height, width = item["size"]
        first = f"Карта верхних деталей (уровень {item['level']})" if item["top"] else f"Уровень {item['level']}"
        second = f"точек {item['points']} · сетка {height} × {width} · цвет — {item['colour']}"
        third = [] if item["same_label"] is None else [f"та же цифра у соседних клеток: {item['same_label']:.3f}"]
        if item["top"]:
            voted = self._percent(accuracy)
            third += [] if voted is None else [f"голосование верхних деталей: {voted}"]
        else:
            report = next((r for r in reports if int(getattr(r, "number", -1)) == item["level"]), None)
            alone = self._percent(getattr(report, "alone", None))
            third += [] if alone is None else [f"узнавание по уровню: {alone}"]
        return [first, second, " · ".join(third)]

    def collage(self, reports: list, accuracy: dict | None) -> str:
        """Все карты прогона на одном листе: шапка-паспорт, под ней карты рядами по LADDER_MAP_COLLAGE_COLUMNS в ряд,
        каждая — в клетке со стороной LADDER_MAP_COLLAGE_TILE пикселей, над картой — её подпись. Возвращает путь файла."""
        from PIL import Image, ImageDraw

        from damp.figures.style import figure_style, wrap

        style = figure_style()
        tile = int(settings.LADDER_MAP_COLLAGE_TILE)
        columns = max(1, min(len(self.maps), int(settings.LADDER_MAP_COLLAGE_COLUMNS)))
        rows = -(-len(self.maps) // columns)
        gap = max(6, tile // 26)
        title_font, name_font = style.font(max(13, tile // 18), bold=True), style.font(max(11, tile // 26), bold=True)
        text_font = style.font(max(10, tile // 32))
        line = int(text_font.size * 1.45)
        width = columns * tile + (columns + 1) * gap
        probe = ImageDraw.Draw(Image.new("RGB", (8, 8)))
        title, parameters = self.passport()
        title_lines = wrap(probe, title, width - 2 * gap, title_font)
        parameter_lines = wrap(probe, "   ·   ".join(parameters), width - 2 * gap, text_font)
        head = gap + len(title_lines) * int(title_font.size * 1.4) + len(parameter_lines) * line + gap
        caption = int(name_font.size * 1.5) + 2 * line + gap // 2
        sheet = Image.new("RGB", (width, head + rows * (caption + tile + gap)), tuple(style.background))
        draw = ImageDraw.Draw(sheet)
        top = gap
        for text in title_lines:
            draw.text((gap, top), text, font=title_font, fill=tuple(style.ink))
            top += int(title_font.size * 1.4)
        for text in parameter_lines:
            draw.text((gap, top), text, font=text_font, fill=tuple(style.second))
            top += line
        for index, item in enumerate(self.maps):
            left = gap + (index % columns) * (tile + gap)
            top = head + (index // columns) * (caption + tile + gap)
            first, second, third = self.captions(item, reports, accuracy)
            draw.text((left, top), first, font=name_font, fill=tuple(style.ink))
            draw.text((left, top + int(name_font.size * 1.5)), second, font=text_font, fill=tuple(style.second))
            draw.text((left, top + int(name_font.size * 1.5) + line), third, font=text_font, fill=tuple(style.second))
            with Image.open(item["path"]) as picture:
                picture = picture.convert("RGB")
                picture.thumbnail((tile, tile), Image.LANCZOS)
                frame = Image.new("RGB", (tile, tile), self.BACKGROUND)
                frame.paste(picture, ((tile - picture.width) // 2, (tile - picture.height) // 2))
            sheet.paste(frame, (left, top + caption))
        path = self.folder / "collage.png"
        sheet.save(path)
        self.saved.append(str(path))
        LOGGER.event(
            "figures.map_collage",
            section=OUTSIDE_ARTICLE,
            data={
                "maps": len(self.maps),
                "columns": columns,
                "tile": tile,
                "path": path.as_posix(),
                "note": "коллаж карт прогона: все карты уровней и карта верхних деталей на одном листе, с подписями и "
                        "паспортом прогона (настройки, число цифр, время)",
            },
        )
        return str(path)
