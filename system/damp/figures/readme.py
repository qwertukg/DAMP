"""Все рисунки README одним запуском: прогон цикла с наблюдателем, тесты пинвила и гиперпинвила, картинки детекторов."""

from __future__ import annotations
import os
import time
from pathlib import Path

from PIL import Image

from damp import settings
from damp.article_refs import OUTSIDE_ARTICLE
from damp.cycle.ladder import MnistLadderRunner
from damp.encoding.detector_view import DetectorLayerView
from damp.encoding.mnist_codes import _build_encoder
from damp.figures.charts import AccuracyChart
from damp.figures.cycle import CycleFigures
from damp.figures.overview import PipelineOverview
from damp.figures.recorder import LadderRecorder
from damp.figures.style import Sheet, crop_cells
from damp.figures.style import figure_style
from damp.layout.pinwheel import PinwheelExperiment
from damp.logging import LOGGER


class ReadmeFigures:
    """Рисунки этапов пайплайна для README."""

    def __init__(self) -> None:
        self.style = figure_style()
        self.docs = settings.README_FIGURES_DIR
        self.work = settings.README_FIGURES_WORK_DIR
        os.makedirs(self.docs, exist_ok=True)
        os.makedirs(self.work, exist_ok=True)
        self.prefix = os.path.join(self.work, "ladder").replace("\\", "/")
        upscale = settings.MNIST_SOBEL_UPSCALE if settings.MNIST_SOBEL_UPSCALE_ENABLED else 1
        self.side_cells = 28.0 * upscale / settings.MNIST_PATCH_SIZE

    def doc(self, name: str) -> str:
        return os.path.join(self.docs, name).replace("\\", "/")

    def views(self, encoder) -> DetectorLayerView:  # noqa: ANN001
        """Картинка детекторов кодера в стиле README: код по 32 клетки в строке."""
        return DetectorLayerView(
            encoder,
            style=self.style,
            min_hue=settings.LAYOUT_PSEUDO_COLOR_MIN_HUE,
            max_hue=settings.LAYOUT_PSEUDO_COLOR_MAX_HUE,
            inactive_alpha=settings.DETECTORS_VIEW_INACTIVE_ALPHA,
            panel=settings.README_FIGURES_PANEL,
            code_columns=32,
            code_cell=12,
        )

    def structure(self) -> str:
        """Рисунок устройства проекта по настоящим папкам (корень проекта — над system/)."""
        from damp.figures.structure import StructureFigure

        return StructureFigure(self.style, str(Path(__file__).resolve().parents[3])).save(self.doc("structure.png"))

    def run(self) -> None:
        self.structure()
        recorder = LadderRecorder()
        runner = MnistLadderRunner(
            count=settings.README_FIGURES_TRAIN,
            evaluate_limit=settings.README_FIGURES_TEST,
            map_max_points=settings.README_FIGURES_MAP_POINTS,
            shifts=(),
            file_prefix=self.prefix,
            observer=recorder,
        )
        started = time.time()
        runner.run()
        LOGGER.event(
            "readme.figures.ladder",
            section=OUTSIDE_ARTICLE,
            data={"seconds": time.time() - started, "levels": len(runner.reports), "top_vote": runner.top_accuracy},
        )
        count = settings.README_FIGURES_TRAIN
        glyphs = {level.number: f"{self.prefix}-level{level.number}-keyholes-{count}.glyphs.png" for level in recorder.levels}
        figures = CycleFigures(
            recorder,
            self.style,
            side_cells=self.side_cells,
            panel=settings.README_FIGURES_PANEL,
            strongest=settings.README_FIGURES_STRONGEST,
            digit=settings.LADDER_FIGURE_DIGIT,
            test_digits=settings.README_FIGURES_TEST_DIGITS,
        )
        figures.stimuli(self.doc("stage1-sticks.png"), self.doc("stage1-digits.png"))
        figures.primary_coding(self.doc("stage2-detectors.png"), self.views)
        if 0 in glyphs:
            # Уровень 0 (LADDER_LEVEL0): первичная раскладка штрихов — место штриха от центра цифры.
            figures.layout_crop(glyphs[0], self.doc("stage3-layout-level0.png"), columns=20, rows=8, number=0)
        figures.layout_crop(glyphs[1], self.doc("stage3-layout.png"), columns=26, rows=12)
        self.pinwheels()
        figures.hierarchy(self.doc("stage4-detectors.png"))
        figures.activation(self.doc("stage4-activation.png"))
        figures.embedding(self.doc("stage5-embedding.png"))
        figures.keyholes_growth(f"{self.prefix}-fields-{count}.png", self.doc("stage6-keyholes.png"))
        for level in recorder.levels:
            figures.step(level.number, self.doc(f"stage6-step-level{level.number}.png"))
        figures.level_maps(glyphs, self.doc("stage6-level-maps.png"), columns=28, rows=11)
        figures.class_clusters(self.doc("stage7-class-clusters.png"))
        figures.recognition(self.doc("stage7-fives.png"))
        figures.top_map(f"{self.prefix}-classes-{count}.glyphs.png", self.doc("stage7-top-map.png"), tile=settings.README_FIGURES_TILE, columns=28, rows=12)
        AccuracyChart(self.style).save(
            [
                {
                    "number": report.number,
                    "seen": report.picture_seen,
                    "alone": report.alone[min(report.alone)],
                    "peak": report.peak[min(report.peak)],
                    "glued": report.glued[min(report.glued)],
                }
                for report in runner.reports
            ],
            runner.top_accuracy[min(runner.top_accuracy)],
            self.doc("stage7-accuracy.png"),
            title=f"Узнавание цифр по уровням цикла: {settings.README_FIGURES_TRAIN} обучающих, {settings.README_FIGURES_TEST} проверочных",
        )
        self.layout_command_detectors(self.doc("layout-command-detectors.png"))
        self.overview(figures, glyphs, self.doc("pipeline-overview.png"))

    def pinwheel(self, path: str) -> None:
        """Тест пинвила текущим кодером: три раскраски одной раскладки (§5.14, рис. 16, рис. 18)."""
        from damp.layout.pinwheel import PinwheelExperiment

        names = ["pinwheel.png", "pinwheel.angle.png", "pinwheel.energy.png"]
        files = [os.path.join(self.work, name) for name in names]
        _, quality = PinwheelExperiment(
            output_path=files[0],
            component_output_path=files[1],
            energy_output_path=files[2],
            place_output_path=os.path.join(self.work, "pinwheel.place.png"),
            layout_path=os.path.join(self.work, "pinwheel.json"),
        ).run()
        panels = [Image.open(name).convert("RGB") for name in files]
        side = panels[0].width
        panels = [panel.resize((panel.width * 8, panel.height * 8), Image.NEAREST) for panel in panels]
        sheet = Sheet(self.style, 3 * panels[0].width + 4 * 20, "Тест пинвила: 4 позиции × 360 углов в одной раскладке")
        bottom = sheet.grid(
            list(
                zip(
                    ["Псевдоцвета битов кода (§5.14)", "Угол стимула", "Яркость — энергия точки (рис. 18)"],
                    [
                        f"сетка {side}×{side}, пиксель — ячейка",
                        f"средняя разница углов соседей {quality.mean_neighbour_delta:.1f}°, сингулярностей {quality.singularities}",
                        f"резких переходов {quality.sharp_transition_ratio:.0%}",
                    ],
                    panels,
                )
            ),
            columns=3,
        )
        sheet.save(path, bottom, note="тест пинвила", data=dict(quality.as_mapping()))

    def pinwheels(self, *, full: bool = False) -> list[str]:
        """Только рисунки тестов пинвила и гиперпинвила (без прогона цикла): пинвил и стандартный эталонный тест;
        full — ещё лист полного теста (4 × 4 и карта уровня 0 MNIST; учит цикл дашборда на каждое перекрытие)."""
        paths = [self.doc("stage3-pinwheel.png"), self.doc("stage3-hyperpinwheel.png")]
        self.pinwheel(paths[0])
        self.hyperpinwheel(paths[1])
        if full:
            paths.append(self.doc("stage3-hyperpinwheel-full.png"))
            self.hyperpinwheel_full(paths[2])
        return paths

    def _hyperpinwheel_runs(self, overlaps=None) -> list:  # noqa: ANN001
        """Раскладки эталонного теста 4 × 4 (рабочие файлы — в рабочей папке рисунков; раскладки — из кеша шагов)."""
        from damp.layout.pinwheel import HyperpinwheelReference

        return HyperpinwheelReference(
            overlaps,
            output_path=os.path.join(self.work, "hyperpinwheel.png"),
            component_output_path=os.path.join(self.work, "hyperpinwheel.angle.png"),
            energy_output_path=os.path.join(self.work, "hyperpinwheel.energy.png"),
            place_output_path=os.path.join(self.work, "hyperpinwheel.place.png"),
            layout_path=os.path.join(self.work, "hyperpinwheel.json"),
        ).run()

    def hyperpinwheel(self, path: str) -> None:
        """Стандартный эталонный тест гиперпинвила: матрица мест 4 × 4 по 360 углов при перекрытиях детекторов угла
        HYPERPINWHEEL_ANGLE_OVERLAPS (0.7…0.9) — переход влияния бит в коде от места к углу (§5.13.2; вне статьи, слово
        автора 2026-12-02)."""
        self.hyperpinwheel_sheet(path, self._hyperpinwheel_runs())

    def hyperpinwheel_full(self, path: str) -> None:
        """Полный эталонный тест гиперпинвила: стандартный тест 4 × 4 и карта уровня 0 MNIST (цикл дашборда на
        HYPERPINWHEEL_MNIST_TRAIN обучающих) при тех же перекрытиях детекторов угла (вне статьи, слово автора 2026-12-02)."""
        from damp.cycle.hyperpinwheel_mnist import MnistLevel0Reference

        runs = self._hyperpinwheel_runs()
        self.hyperpinwheel_sheet(path, runs, MnistLevel0Reference([run.angle_overlap for run in runs]).run())

    def hyperpinwheel_sheet(self, path: str, runs, mnist=None) -> str:  # noqa: ANN001
        """Лист эталонного теста (вид, принятый автором 2026-12-02): вверху таблица «перекрытие | угол | позиция» — доля
        единиц кода от детекторов угла и от детекторов места (у теста 4 × 4 и, если есть, у карты уровня 0 MNIST); на
        перекрытие — строка карт, сгруппированных по типу: угол, место, угол с белыми границами мест (тест, затем MNIST).
        Текст — только перекрытие и проценты. mnist — MnistLevel0Run по тем же перекрытиям либо None (стандартный тест)."""
        from damp.layout.pinwheel import PinwheelPlaceMap

        mnist = list(mnist or [])
        if mnist and [run.angle_overlap for run in mnist] != [run.angle_overlap for run in runs]:
            raise ValueError("перекрытия теста 4 × 4 и MNIST не совпадают")
        panel = 432
        side = max(run.layout.width for run in runs)
        scale = max(1, panel // side)
        mside = max((max(run.height, run.width) for run in mnist), default=0)
        mscale = max(1, round(panel / mside)) if mnist else 0
        kinds = 2 if mnist else 1
        width = 3 * side * scale + 3 * mside * mscale + (3 * kinds + 1) * 20 + 30
        first = runs[0].experiment
        axis = sorted({x for x, _ in first.positions})
        head = "Эталонный тест гиперпинвила — " + ("полный: тест 4 × 4 и карта уровня 0 MNIST" if mnist else "тест 4 × 4")
        sheet = Sheet(self.style, width, head + " — по перекрытию детекторов угла")
        about = ("Процент угла и процент позиции — доля единиц кода, которые ставят детекторы угла и детекторы места. "
                 f"Тест 4 × 4: код Angle‖X‖Y, место — матрица {len(axis)} × {len(axis)}, по {settings.PINWHEEL_ANGLE_COUNT} углов на место.")
        if mnist:
            about += (f" MNIST: карта уровня 0 цикла дашборда ({settings.HYPERPINWHEEL_MNIST_TRAIN} обучающих), код штриха — "
                      "биты места ‖ код угла под маской места (П.5); место — то, что записывает код: смещение штриха от центра "
                      f"цифры в долях радиуса окна ({mnist[0].distinct_places} мест). Цвета мест — та же шкала по углам, что у теста.")
        top = sheet.text(sheet.margin, sheet.top, about, width - 2 * sheet.margin)
        top = self._balance_table(sheet, top, runs, mnist)
        place_map, data = None, {}
        for number, run in enumerate(runs):
            experiment, layout, quality, balance = run.experiment, run.layout, run.quality, run.balance
            place_map = PinwheelPlaceMap(layout, experiment.places(layout))
            angle = Image.open(experiment.images[1]).convert("RGB")
            place = Image.open(experiment.images[3]).convert("RGB")
            big = [picture.resize((picture.width * scale, picture.height * scale), Image.NEAREST) for picture in (angle, place)]
            borders = self._place_borders(big[0].copy(), place_map.place_grid(), scale)
            current = " — как в конвейере" if abs(run.angle_overlap - float(settings.MNIST_ANGLE_OVERLAP)) < 1e-9 else ""
            line = f"Перекрытие детекторов угла {run.angle_overlap:g}{current}   |   угол: 4x4 {balance['angle_share']:.0%}"
            if mnist:
                other = mnist[number]
                own = other.balance["angle_share"]
                line += f", MNIST {own:.0%}   |   позиция: 4x4 {1 - balance['angle_share']:.0%}, MNIST {1 - own:.0%}"
                omap = other.place_map()
                obig = [Image.fromarray(array).resize((other.width * mscale, other.height * mscale), Image.NEAREST)
                        for array in (other.angle_image(), omap.image())]
                oborders = self._place_borders(obig[0].copy(), omap.place_grid(), mscale)
                panels = [("Тест: угол", "", big[0]), ("MNIST: угол штриха", "", obig[0]),
                          ("Тест: место", "", big[1]), ("MNIST: место штриха (в коде)", "", obig[1]),
                          ("Тест: угол и границы мест", "", borders), ("MNIST: угол и границы мест", "", oborders)]
                data[f"mnist_ov{run.angle_overlap:g}"] = {
                    "points": other.points, "places": other.distinct_places, "place_fragments": other.place_fragments,
                    "singularities": other.singularities, **dict(other.balance)}
            else:
                line += f"   |   позиция: 4x4 {1 - balance['angle_share']:.0%}"
                panels = [("Тест: угол", "", big[0]), ("Тест: место", "", big[1]), ("Тест: угол и границы мест", "", borders)]
            top = sheet.text(sheet.margin, top + 14, line, width - 2 * sheet.margin, size=22, colour=self.style.ink)
            top = sheet.grid(panels, columns=len(panels), top=top)
            data[f"ov{run.angle_overlap:g}"] = {**quality.as_mapping(), **balance}
        legend = self._place_legend(place_map.places, place_map.place_colors(), cell=40, width=side * scale)
        note = f"X {axis[0]:g}…{axis[-1]:g} — вправо, Y — вниз, как на картинке цифры (клетки сетки углопозиций)"
        if mnist:
            note += "; у MNIST — та же шкала по смещению от центра цифры (−1…1 радиуса окна)"
        bottom = sheet.grid([("Цвета мест", note, legend)], columns=1, top=top)
        return sheet.save(path, bottom, note="эталонный тест гиперпинвила" + (" — полный" if mnist else ""),
                          data={"positions": len(first.positions), "grid": side, **data})

    def _balance_table(self, sheet: Sheet, top: int, runs, mnist) -> int:  # noqa: ANN001
        """Таблица «перекрытие детекторов угла | угол | позиция»: под «угол» и «позиция» — колонки 4x4 и MNIST (если есть)."""
        font, bold = self.style.font(20), self.style.font(20, bold=True)
        ink, line = self.style.ink, self.style.second
        left = sheet.margin
        sub = ["4x4", "MNIST"] if mnist else ["4x4"]
        step = 120
        angle_left = left + 330
        place_left = angle_left + step * len(sub) + 40
        right = place_left + step * len(sub)
        bottom = top + 12 + 62 + 30 * len(runs)
        top += 12
        sheet.draw.text((left, top + 15), "перекрытие детекторов угла", fill=ink, font=bold)
        sheet.draw.text((angle_left, top), "угол", fill=ink, font=bold)
        sheet.draw.text((place_left, top), "позиция", fill=ink, font=bold)
        for x in (angle_left, place_left):
            sheet.draw.line([(x - 12, top - 4), (x - 12, bottom)], fill=line, width=1)
        sheet.draw.line([(angle_left - 12, top + 28), (right, top + 28)], fill=line, width=1)
        top += 32
        for k, name in enumerate(sub):
            sheet.draw.text((angle_left + k * step, top), name, fill=ink, font=bold)
            sheet.draw.text((place_left + k * step, top), name, fill=ink, font=bold)
        sheet.draw.line([(left, top + 28), (right, top + 28)], fill=line, width=1)
        for number, run in enumerate(runs):
            top += 30
            shares = [run.balance["angle_share"]] + ([mnist[number].balance["angle_share"]] if mnist else [])
            sheet.draw.text((left, top + 4), f"{run.angle_overlap:g}", fill=line, font=font)
            for k, share in enumerate(shares):
                sheet.draw.text((angle_left + k * step, top + 4), f"{share:.0%}", fill=line, font=font)
                sheet.draw.text((place_left + k * step, top + 4), f"{1 - share:.0%}", fill=line, font=font)
        return top + 50

    @staticmethod
    def _place_borders(image: Image.Image, place_grid, scale: int) -> Image.Image:  # noqa: ANN001
        """Белые линии по сторонам ячеек, где соседние занятые ячейки держат разные места."""
        from PIL import ImageDraw

        draw = ImageDraw.Draw(image)
        height, width = place_grid.shape
        for y in range(height):
            for x in range(width):
                here = place_grid[y, x]
                if here < 0:
                    continue
                if x + 1 < width and place_grid[y, x + 1] >= 0 and place_grid[y, x + 1] != here:
                    edge = (x + 1) * scale
                    draw.line([(edge, y * scale), (edge, (y + 1) * scale - 1)], fill=(255, 255, 255), width=1)
                if y + 1 < height and place_grid[y + 1, x] >= 0 and place_grid[y + 1, x] != here:
                    edge = (y + 1) * scale
                    draw.line([(x * scale, edge), ((x + 1) * scale - 1, edge)], fill=(255, 255, 255), width=1)
        return image

    def _place_legend(self, places, colors, *, cell: int, width: int = 0) -> Image.Image:  # noqa: ANN001
        """Матрица мест в их цветах: X вправо, Y вниз; подписи — координаты. width — ширина панели (подпись над ней)."""
        from PIL import ImageDraw

        xs = sorted({float(x) for x, _ in places})
        ys = sorted({float(y) for _, y in places})
        pad = 34
        image = Image.new("RGB", (max(width, pad + len(xs) * cell), pad + len(ys) * cell), self.style.background)
        draw = ImageDraw.Draw(image)
        font = self.style.font(14)
        for (x, y), colour in zip(places, colors):
            left, top = pad + xs.index(float(x)) * cell, pad + ys.index(float(y)) * cell
            draw.rectangle([left + 1, top + 1, left + cell - 2, top + cell - 2], fill=tuple(int(c) for c in colour))
        for column, x in enumerate(xs):
            draw.text((pad + column * cell + cell // 2 - 8, 8), f"{x:g}", fill=self.style.second, font=font)
        for row, y in enumerate(ys):
            draw.text((4, pad + row * cell + cell // 2 - 9), f"{y:g}", fill=self.style.second, font=font)
        return image

    def layout_command_detectors(self, path: str) -> None:
        """Детекторы кодера команды layout: угол, X и Y картинки, общий код (как detectors_visual.py)."""
        DetectorLayerView(
            _build_encoder(),
            style=self.style,
            min_hue=settings.LAYOUT_PSEUDO_COLOR_MIN_HUE,
            max_hue=settings.LAYOUT_PSEUDO_COLOR_MAX_HUE,
            inactive_alpha=settings.DETECTORS_VIEW_INACTIVE_ALPHA,
            panel=settings.DETECTORS_VIEW_PANEL,
            code_columns=settings.DETECTORS_VIEW_CODE_COLUMNS,
            code_cell=settings.DETECTORS_VIEW_CODE_CELL,
        ).save(path, settings.DETECTORS_VIEW_STIMULUS)

    def overview(self, figures: CycleFigures, glyphs: dict[int, str], path: str) -> None:
        """Полоса этапов с петлёй цикла."""
        picture = figures.picture
        side = 180
        y, x, angle = figures.sticks(picture)
        sticks = figures.view(side * 2, picture, backdrop=0.2)
        for row in range(y.shape[0]):
            sticks.stick(y[row], x[row], angle[row])
        level = figures.recorder.level_trace(1)
        ring = self.views(figures.run.angle_encoder).ring(0, figures.example_angle())
        image = Image.open(glyphs[1]).convert("RGB")
        tile = image.width // int(level.map_size[1])
        layout = crop_cells(image, 5 * tile, 5 * tile, tile=tile, top_skip=image.height - int(level.map_size[0]) * tile)
        panels = figures.keyhole_panels(1)
        recognition = Image.open(self.doc("stage7-fives.png")).convert("RGB")
        votes = Image.new("RGB", (300, 300), self.style.background)
        votes.paste(recognition.crop((436, 112, 736, 302)), (0, 55))
        tiles = [
            ("Картинка", "цифра 28×28", Image.fromarray(figures.run.images[picture]).convert("RGB")),
            ("1. Стимулы", "штрихи по середине линии", sticks.image),
            ("2. Код", "детекторы → биты", ring),
            ("3. Раскладка", "похожие коды рядом", layout),
            ("4. Детекторы", "и активации карты", panels["fired"]),
            ("5. Эмбеддинг", "код детали и её место", panels["detail"]),
            ("7. Распознавание", "голоса верхних деталей", votes),
        ]
        about = {0: "штрихи", 1: "обрывки контура", 2: "части цифр", 3: "цифры целиком"}
        levels = [
            (f"уровень {number}",
             f"{about.get(number, '')}\n" + ("место от центра цифры" if number == 0 else f"окно видит {100 * seen:.0f} % цифры"), thumb)
            for number, seen, thumb in figures.loop_thumbnails(glyphs, 150)
        ]
        PipelineOverview(self.style).save(
            tiles,
            levels,
            path,
            loop_from=5,
            loop_to=2,
            loop_title="6. Цикл: детали уровня — вход следующего",
            loop_notes=(["снова кодируется", "окно: что в нём", "и где"], ["наверху окно видит", "цифру целиком —", "детали голосуют"]),
        )
