"""Рисунки карт памяти книги: в ячейке точки — её кусок текста (вне статьи, наглядность; ср. §5.13.2, §5.14).

Цвет уровня — по слову автора проекта (2026-12-05): от красного — низший, узкое окно, — до фиолетового — высший,
широкое окно; между ними радуга (как на картинках кругов кодера зрения).
"""
from __future__ import annotations

import colorsys
import os
from pathlib import Path

from damp.cycle.text_levels import BookMemory, TextLevel
from damp.layout.glyph_map import LayoutGlyphMap


class TextMapPicture:
    """Карта уровня памяти книги с содержимым точек: последние символы окна внимания точки, последний — ярче.

    Фон ячейки — цвет последнего символа точки (у одного символа — один цвет): по нему видно, собрала ли раскладка
    похожие куски рядом.
    """

    VIOLET = 271.0  # тон фиолетового (#8a2be2) — высший уровень; красный (0°) — низший
    FONTS = ("consola.ttf", "DejaVuSansMono.ttf", "cour.ttf")
    SYMBOL_FONTS = ("seguisym.ttf", "DejaVuSans.ttf")
    SHOWN = {" ": "·", "\n": "¶", "\f": "‡", "\t": "→"}
    COLUMNS = 4  # символов в строке ячейки
    ROWS = 2  # строк в ячейке: показываются последние COLUMNS · ROWS символов окна

    @classmethod
    def level_hue(cls, number: int, levels: int) -> float:
        """Тон цвета уровня number из levels (0 — самый узкий): от красного к фиолетовому по радуге."""
        return 0.0 if levels <= 1 else cls.VIOLET * float(number) / float(levels - 1)

    @classmethod
    def level_rgb(cls, number: int, levels: int) -> tuple[int, int, int]:
        """Цвет уровня: тон level_hue, насыщенность и яркость фиолетового #8a2be2."""
        r, g, b = colorsys.hsv_to_rgb(cls.level_hue(number, levels) / 360.0, 0.81, 0.886)
        return int(round(r * 255)), int(round(g * 255)), int(round(b * 255))

    @staticmethod
    def symbol_rgb(label: int, value: float) -> tuple[int, int, int]:
        """Цвет символа с номером label в алфавите: тона идут через золотой угол, соседние номера — разные цвета."""
        r, g, b = colorsys.hsv_to_rgb(((int(label) * 137.508) % 360.0) / 360.0, 0.75, float(value))
        return int(r * 255), int(g * 255), int(b * 255)

    @classmethod
    def _font(cls, names: tuple[str, ...], size: int):  # noqa: ANN206
        from PIL import ImageFont

        for name in names:
            try:
                return ImageFont.truetype(name, size)
            except OSError:
                continue
        return ImageFont.load_default()

    @classmethod
    def next_path(cls, folder: str | Path, stem: str) -> str:
        """Новый файл картинки: прежние версии не перезаписываются — номер в имени растёт."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        number = 1
        while (folder / f"{stem}-{number:02d}.png").exists():
            number += 1
        return str(folder / f"{stem}-{number:02d}.png")

    @classmethod
    def save(cls, memory: BookMemory, level: TextLevel, path: str, *, tile: int = 44) -> str:
        """Картинка карты уровня level в файл path; tile — сторона ячейки в пикселях."""
        glyphs = LayoutGlyphMap(level.memory.layout, level.memory.dictionary.packed)
        tile = glyphs.tile_size(tile)
        shown = min(level.width, cls.COLUMNS * cls.ROWS)
        rows = -(-shown // cls.COLUMNS)
        size = max(7, int(tile * 0.92 / max(cls.COLUMNS * 0.62, rows * 1.15)))
        plain, symbol = cls._font(cls.FONTS, size), cls._font(cls.SYMBOL_FONTS, size)
        positions = level.memory.rows  # место образца в книге — по строке словаря
        index = memory.line.index
        number = [item.width for item in memory.levels].index(level.width)

        def painter(canvas, draw, row: int, left: int, top: int, side: int) -> None:  # noqa: ANN001
            position = int(positions[row])
            label = int(index[position])
            draw.rectangle([left, top, left + side - 2, top + side - 2], fill=cls.symbol_rgb(label, 0.30))
            cells = memory.context(position, shown)
            cells = [None] * (shown - len(cells)) + cells
            step = (side - 4) / cls.COLUMNS
            for place, cell in enumerate(cells):
                if cell is None:
                    continue
                line, column = divmod(place + (rows * cls.COLUMNS - shown), cls.COLUMNS)
                text = cls.SHOWN.get(cell, cell)
                font = symbol if any(ord(char) >= 0x2000 for char in text) else plain
                last = place == shown - 1
                x = left + 2 + column * step
                y = top + 2 + line * (side - 4) / rows + ((side - 4) / rows - size) / 2 - 1
                draw.text((x, y), text, font=font, fill=(255, 255, 255) if last else (175, 175, 175))

        title = (f"{memory.line.name}: окно {level.width} — {level.points} точек из {level.distinct} разных кодов, "
                 f"сетка {int(level.memory.layout.height)}×{int(level.memory.layout.width)}; в ячейке — последние {shown} симв.")
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        glyphs.save(path, painter, tile=tile, title=title)
        # Полоса цвета уровня под подписью: красный — узкое окно, фиолетовый — широкое.
        from PIL import Image, ImageDraw

        with Image.open(path) as picture:
            picture = picture.convert("RGB")
            ImageDraw.Draw(picture).rectangle([0, LayoutGlyphMap.HEADER - 8, picture.width, LayoutGlyphMap.HEADER - 2],
                                              fill=cls.level_rgb(number, len(memory.levels)))
            picture.save(path)
        return path
