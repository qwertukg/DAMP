"""Сервер живого дашборда: страница с холстом и путь рисунка через обученный цикл (только через damp_api).

    python client/run.py dashboard                 # учит цикл (шаги — из кеша), открывает http://127.0.0.1:8765/

Запросы страницы:

| Запрос | Что отдаёт |
|---|---|
| `GET /` | страница `static/index.html` |
| `GET /static/<файл>` | её стили и код (только файлы папки `static/`) |
| `GET /api/model` | один раз: первичная карта («уровень 0»: точки с углом и местом штриха, детекторы), карты уровней (точки, их окна, детекторы по слоям), углопозиции обучающих картинок, кисть |
| `GET /api/example` | пример: случайная пятёрка из первых `DASHBOARD_EXAMPLES` картинок MNIST t10k и её номер в MNIST; `?digit=7` — другая цифра, `?mnist=123` — картинка t10k с этим номером (любая из 10 000) |
| `GET /api/status` | сколько рабочих процессов готово считать рисунки (страница шлёт столько запросов сразу) |
| `POST /api/see` | рисунок 28×28 → путь по уровням: кусочки, зажжённые точки, сработавшие детекторы, детали (у штриха — его деталь уровня 0: сильнейшая точка первичной карты и сила); класс — ответ памяти (среднее долей голосов кусочков по уровням и согласие уровней, §7.1.13.3), голоса по уровням и вероятности линейного читателя (§9.3); с выбранной точкой карты — ещё и её кусочки |
| `POST /api/point` | рисунок и выбранная точка карты → все кусочки рисунка, которые её зажгли, по убыванию активации |
| `GET /api/snapshots` | карты на выбор: снимки из папки загруженного снимка (`--load`), какой загружен, их сверка в этом запуске и ход фоновой сверки (`checking`); можно ли менять и почему нет |
| `GET /api/settings` | настройки карты, которая сейчас отвечает: значение из снимка, значение своего `config.toml`, раздел, тег и пояснение из комментариев файла настроек; описание снимка |
| `POST /api/load` | `{"name": снимок}` → цикл другого снимка без перезапуска; сверка — только при первой загрузке снимка в этом запуске: первая картинка сразу, остальные в фоне |
| `GET /api/graph` | граф иерархии карты для страницы `static/graph3d.html` (3D): ярусы снизу вверх — биты детекторов кодера кругов, точки карт уровней 0…N, классы — и связи «из чего собран узел». Первый запрос запускает сборку в фоне (обучающие картинки по одной через обученный цикл, рисунки идут вперёд): пока она идёт — ход сборки (`ready: false`); у снимка граф пишется в `graph3d/<снимок>.npz` рядом с папкой снимка и при следующих запусках читается оттуда |

Рисунки считают рабочие процессы (`DASHBOARD_WORKERS`): у каждого свой обученный цикл, поэтому несколько рисунков
идут параллельно и страница обновляется чаще. Рисунок, которым штрих закончен, считает главный процесс: его итог
пишется в журнал; если этот рисунок главный процесс только что посчитал (кадр, пока кисть вели), заново он не
считается — пишется только итог. Пока рабочие процессы загружаются (и когда их нет), всё считает главный.

Ответ на рисунок собирается из сводки зажжённых точек (`SightLevel.lit` — `LitSummary`, считается на видеокарте), а
не из пар «окно — точка». Дашборд из снимка поднимается сразу: сверка снимка (кроме первой картинки) и примеры кнопки
«пример» идут в фоне, между рисунками.

Массивы идут строкой base64 своих байтов (little-endian, как у numpy и у типизированных массивов браузера); тип
каждого поля задан здесь и на странице одинаково. Сервер слушает только 127.0.0.1.
"""
from __future__ import annotations

import base64
import contextlib
import dataclasses
import gc
import json
import multiprocessing
import os
import queue
import random
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qs, urlparse

import numpy as np

from damp_api import (
    Damp, HierarchyGraph, LevelMap, PrimaryMap, PrimarySight, Sight, SnapshotReport, TrainedLadder, TrainingSticks,
)

STATIC = Path(__file__).resolve().parent / "static"
KINDS = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8"}
SIDE = 28  # сторона рисунка, как у MNIST
# Фоновая сверка снимка идёт, только когда рисунков не было столько секунд: пока кисть ведут, картинка сверки между
# двумя кадрами удваивала бы время кадра (замер 2026-12-08: рисунок 0.2–0.3 с, с картинкой сверки между кадрами — 0.5–0.6 с).
CHECK_IDLE_SECONDS = 2.0
BODY_LIMIT = 65536  # рисунок 28×28 в base64 — около килобайта
GRAPH_FOLDER = "graph3d"  # графы иерархии снимков: папка рядом со снимками (data/dashboard/graph3d/<снимок>.npz)


class ConfigNotes:
    """Пояснения настроек из файла настроек (client/config.toml): раздел, тег и комментарий над ключом.

    Файл идёт по значимости: разделы «# N. Заголовок», над ключом — пояснение в комментариях, в конце строки ключа —
    тег ([КАНОН], [РАСШИРЕНИЕ], [НЕ КАНОН]). Ключи, идущие подряд под одним пояснением, делят его.
    """

    KEY = re.compile(r"^([A-Z][A-Z0-9_]*)\s*=\s*(.*?)\s*(?:#\s*(\[[^\]]+\]).*)?$")
    SECTION = re.compile(r"^#\s*(\d+\.\s+.+?)\s*$")

    @classmethod
    def read(cls, path: "str | Path") -> "dict[str, dict]":
        """Имя настройки → {"section": раздел, "tag": тег, "note": пояснение}, в порядке файла."""
        found: dict[str, dict] = {}
        section, block, shared = "", [], ""
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            text = line.strip()
            if not text:
                block, shared = [], ""
                continue
            if text.startswith("#"):
                title = cls.SECTION.match(text)
                if title:
                    section, block, shared = title.group(1), [], ""
                elif not text.startswith("# ===") and text != "#":
                    block.append(text.lstrip("#").strip())
                continue
            key = cls.KEY.match(text)
            if key is None:
                continue  # заголовок раздела [..] и всё прочее
            if block:
                shared, block = " ".join(block), []
            found[key.group(1)] = {"section": section, "tag": (key.group(3) or "").strip("[]"), "note": shared}
        return found


def packed(values, dtype: str) -> str:  # noqa: ANN001
    """Массив строкой base64 его байтов в типе dtype."""
    return base64.b64encode(np.ascontiguousarray(np.asarray(values), dtype=dtype).tobytes()).decode("ascii")


class DashboardData:
    """Ответы сервера в JSON: карты обученного цикла (один раз) и путь рисунка (на каждый штрих)."""

    @staticmethod
    def primary_map(primary: "PrimaryMap | None") -> "dict | None":
        """Первичная карта — «уровень 0»: точки с углом и местом своей углопозиции и детекторы над картой."""
        if primary is None:
            return None
        return {
            "height": primary.height, "width": primary.width, "points": int(np.asarray(primary.angle).shape[0]),
            "cells": packed(primary.cells, "<i2"), "angle": packed(primary.angle, "<f4"), "y": packed(primary.y, "<f4"),
            "x": packed(primary.x, "<f4"), "labels": packed(primary.labels, "u1"), "period": primary.angle_period,
            "detectors": packed(primary.detectors, "<f4"), "count": int(np.asarray(primary.layer).shape[0]),
            "layer": packed(primary.layer, "u1"), "layerThresholds": list(primary.layer_thresholds),
            "activation": primary.activation_threshold,
            # Уровень 0 в цикле: элементы уровня 1 — его детали, страница рисует их, как детали уровней выше.
            "inCycle": bool(primary.in_cycle),
        }

    @staticmethod
    def primary_sight(found: "PrimarySight | None", sticks: int) -> "dict | None":
        """Отклик первичной карты на рисунок: у точки — её сильнейшая активация и сколько штрихов её зажгли, у
        детектора — сильнейший уровень и сколько штрихов в него набилось. У штриха — деталь уровня 0 (П.1): точка
        карты, которую он зажёг сильнее всего (−1 — ни одной), и уровень активации детали — сильнейший из сработавших
        на нём детекторов (§6.5); так же страница рисует детали уровней выше."""
        if found is None:
            return None
        summary = found.lit
        if summary is not None and int(np.asarray(summary.last_best).shape[0]) <= int(sticks):
            # Сводка с видеокарты (LitSummary): те же числа, что из пар ниже, без их разбора и сортировок.
            activation = np.asarray(summary.point_value, dtype=np.float32)
            stick_point = np.full(int(sticks), -1, dtype=np.int32)
            stick_point[: np.asarray(summary.last_best).shape[0]] = summary.last_best
            point_count, pairs = np.asarray(summary.point_count), int(np.asarray(summary.piece_count).sum())
        else:
            lit_stick = np.asarray(found.lit_stick, dtype=np.int64)
            lit_point, lit_value = np.asarray(found.lit_point), np.asarray(found.lit_value, dtype=np.float32)
            rising = np.argsort(lit_value, kind="stable")
            activation = np.zeros(found.points, dtype=np.float32)
            activation[lit_point[rising]] = lit_value[rising]
            # Пары идут от слабых к сильным: у штриха остаётся последняя запись — сильнейшая зажжённая им точка.
            stick_point = np.full(int(sticks), -1, dtype=np.int32)
            stick_point[lit_stick[rising]] = lit_point[rising]
            point_count, pairs = np.bincount(lit_point, minlength=found.points), int(lit_point.shape[0])
        fired_stick = np.asarray(found.fired_stick, dtype=np.int64)
        fired_detector, fired_level = np.asarray(found.fired_detector), np.asarray(found.fired_level, dtype=np.float32)
        rising = np.argsort(fired_level, kind="stable")
        strongest = np.zeros(found.detectors, dtype=np.float32)
        strongest[fired_detector[rising]] = fired_level[rising]
        stick_strength = np.zeros(int(sticks), dtype=np.float32)
        stick_strength[fired_stick[rising]] = fired_level[rising]
        return {
            "sticks": int(sticks),
            "pointActivation": packed(activation, "<f4"),
            "pointCount": packed(np.minimum(point_count, 65535), "<u2"),
            "litPairs": pairs, "fired": int(fired_detector.shape[0]),
            "detectorCount": packed(np.minimum(np.bincount(fired_detector, minlength=found.detectors), 65535), "<u2"),
            "detectorLevel": packed(strongest, "<f4"),
            "stickPoint": packed(stick_point, "<i4"), "stickStrength": packed(stick_strength, "<f4"),
        }

    @staticmethod
    def model(ladder: TrainedLadder, maps: tuple[LevelMap, ...], sticks: TrainingSticks, settings) -> dict:  # noqa: ANN001
        return {
            # Уровень 0 — первичная карта углопозиций (пинвилы); None — карты нет.
            "primary": DashboardData.primary_map(ladder.primary_map()),
            "train": ladder.train_pictures,
            "originals": sticks.originals,
            "decay": ladder.decay,
            "workers": int(settings["DASHBOARD_WORKERS"]),
            # Штрихи по середине линии: угол без стрелки, 0…180° (0° и 180° — одна линия).
            "axial": bool(settings["MNIST_STROKE_DETECTORS"]) and bool(settings["MNIST_STROKE_MIDLINE"]),
            "topClusters": int(settings["DASHBOARD_TOP_CLUSTERS"]),
            "litPerPiece": int(settings["DASHBOARD_LIT_PER_PIECE"]),
            "ownClusters": int(settings["DASHBOARD_OWN_CLUSTERS"]),
            "litFloor": float(settings["DASHBOARD_LIT_FLOOR"]),
            "brush": {"width": float(settings["DASHBOARD_BRUSH_WIDTH"]), "sigma": float(settings["DASHBOARD_BRUSH_SIGMA"]),
                      "centre": float(settings["DASHBOARD_CENTRE"])},
            "grid": {"cell": float(settings["MNIST_PATCH_SIZE"]) / float(settings["MNIST_SOBEL_UPSCALE"])
                     if settings["MNIST_SOBEL_UPSCALE_ENABLED"] else float(settings["MNIST_PATCH_SIZE"])},
            "sticks": {
                "picture": packed(sticks.picture, "<i4"), "y": packed(sticks.y, "<f4"), "x": packed(sticks.x, "<f4"),
                "angle": packed(sticks.angle, "<f4"), "span": packed(sticks.span, "<f4"),
                "labels": packed(sticks.labels, "u1"), "index": packed(sticks.index, "<i4"),
                "pictures": int(np.asarray(sticks.labels).shape[0]),
            },
            "levels": [
                {
                    "number": level.number, "height": level.height, "width": level.width,
                    "points": int(np.asarray(level.labels).shape[0]),
                    "cells": packed(level.cells, "<i2"), "labels": packed(level.labels, "u1"),
                    "energies": packed(level.energies, "<f4"),
                    "pointPicture": packed(level.point_picture, "<i4"), "pointCentre": packed(level.point_centre, "<f4"),
                    "pointExtent": packed(level.point_extent, "<f4"),
                    "detectors": packed(level.detectors, "<f4"), "count": int(np.asarray(level.layer).shape[0]),
                    "layer": packed(level.layer, "u1"), "layerThresholds": list(level.layer_thresholds),
                    "activation": level.activation_threshold, "fieldHalf": level.field_half,
                }
                for level in maps
            ],
        }

    @staticmethod
    def sight(sight: Sight, maps: tuple[LevelMap, ...], lit_per_piece: int) -> dict:
        """Путь рисунка для страницы. Зажжённых пар «кусочек — точка» сотни тысяч: по точке идёт её сильнейшая
        активация и число зажёгших её кусочков, по кусочку — lit_per_piece его сильнейших точек; срабатывания — все."""
        levels = []
        for level, built in zip(sight.levels, maps):
            points, detectors = int(np.asarray(built.labels).shape[0]), int(np.asarray(built.layer).shape[0])
            keyholes = int(np.asarray(level.keyhole_extent).shape[0])
            summary = level.lit
            if summary is not None and int(np.asarray(summary.top_value).shape[1]) >= min(int(lit_per_piece), points):
                # Сводка с видеокарты (LitSummary): те же числа, что из пар ниже, без их разбора и сортировок.
                activation = np.asarray(summary.point_value, dtype=np.float32)
                point_count, piece_count = np.asarray(summary.point_count), np.asarray(summary.piece_count)
                top_value = np.asarray(summary.top_value, dtype=np.float32)[:, : int(lit_per_piece)]
                shown = top_value > 0  # по кусочку, внутри — сильнейшие первыми
                top_keyhole = np.nonzero(shown)[0]
                top_point, top_value = np.asarray(summary.top_point)[:, : int(lit_per_piece)][shown], top_value[shown]
            else:
                lit_keyhole, lit_point = np.asarray(level.lit_keyhole), np.asarray(level.lit_point)
                lit_value = np.asarray(level.lit_value, dtype=np.float32)
                # Сильнейшая активация точки: пары идут от слабых к сильным, при повторе точки остаётся последняя
                # запись — наибольшая. То же, что np.maximum.at, но в разы быстрее (пар — десятки тысяч на уровень).
                rising = np.argsort(lit_value, kind="stable")
                activation = np.zeros(points, dtype=np.float32)
                activation[lit_point[rising]] = lit_value[rising]
                order = np.lexsort((-lit_value, lit_keyhole))  # по кусочку, внутри — сильнейшие первыми
                ordered = lit_keyhole[order]
                rank = np.arange(order.shape[0]) - np.searchsorted(ordered, np.arange(keyholes))[ordered]
                top = order[rank < int(lit_per_piece)]
                top_keyhole, top_point, top_value = lit_keyhole[top], lit_point[top], lit_value[top]
                point_count, piece_count = np.bincount(lit_point, minlength=points), np.bincount(lit_keyhole, minlength=keyholes)
            fired_detector = np.asarray(level.fired_detector)
            fired_level = np.asarray(level.fired_level, dtype=np.float32)
            rising = np.argsort(fired_level, kind="stable")
            strongest = np.zeros(detectors, dtype=np.float32)
            strongest[fired_detector[rising]] = fired_level[rising]
            levels.append({
                "number": level.number, "keyholes": keyholes,
                "centre": packed(level.keyhole_centre, "<f4"), "extent": packed(level.keyhole_extent, "<f4"),
                "entryKeyhole": packed(level.entry_keyhole, "<u2"), "entryElement": packed(level.entry_element, "<u2"),
                "pointActivation": packed(activation, "<f4"),
                "pointCount": packed(np.minimum(point_count, 65535), "<u2"),
                "litKeyhole": packed(top_keyhole, "<u2"), "litPoint": packed(top_point, "<u4"),
                "litValue": packed(top_value, "<f4"),
                # Сколько точек зажёг каждый кусочек всего (сильнейших из них страница получает lit_per_piece).
                "litCount": packed(piece_count, "<u4"),
                "firedKeyhole": packed(level.fired_keyhole, "<u2"), "firedDetector": packed(fired_detector, "<u2"),
                "firedLevel": packed(fired_level, "<f4"),
                "detectorCount": packed(np.minimum(np.bincount(fired_detector, minlength=detectors), 65535), "<u2"),
                "detectorLevel": packed(strongest, "<f4"),
                "litPairs": int(piece_count.sum()), "fired": int(fired_detector.shape[0]),
                "strength": packed(level.strength, "<f4"), "detailLength": level.detail_length,
            })
        return {
            # Ответ памяти (§2.2.5, §7.1.13.3): цифра по среднему долей голосов уровней, согласие уровней и сами голоса.
            "memory": {"kind": sight.verdict, "digit": sight.memory_digit, "share": sight.memory_share,
                       "agreed": sight.memory_agreed, "votes": list(sight.memory_votes)},
            "votes": [
                {"number": level.number, "votes": list(level.votes), "digit": level.digit, "share": level.share,
                 "knowledge": level.knowledge, "threshold": level.threshold, "knows": level.knows,
                 "keyholes": level.keyholes, "voted": level.voted}
                for level in sight.votes
            ],
            # Уровень 0: отклик первичной карты на штрихи рисунка.
            "primary": DashboardData.primary_sight(sight.primary, int(np.asarray(sight.stick_angle).shape[0])),
            # Линейный читатель (§9.3) — мерка для целых цифр.
            "digit": sight.digit,
            "probabilities": list(sight.probabilities),
            "ms": sight.seconds * 1000.0,
            "sticks": {"angle": packed(sight.stick_angle, "<f4"), "y": packed(sight.stick_y, "<f4"), "x": packed(sight.stick_x, "<f4"),
                       "strength": packed(sight.stick_strength, "<f4"), "span": packed(sight.stick_span, "<f4"),
                       "count": int(np.asarray(sight.stick_angle).shape[0])},
            "levels": levels,
        }


    @staticmethod
    def point(sight: Sight, level: int, index: int) -> dict:
        """Кусочки рисунка, зажёгшие точку карты index уровня level (с нуля), по убыванию её активации. Страница
        получает у кусочка только его сильнейшие точки (DASHBOARD_LIT_PER_PIECE), поэтому для выбранной точки карты
        список кусочков идёт отдельно и целиком."""
        if not 0 <= int(level) < len(sight.levels):
            return {"keyholes": packed([], "<u2"), "values": packed([], "<f4")}
        found = sight.levels[int(level)]
        if found.lit is not None:  # сводка: столбец таблицы активации с видеокарты — те же кусочки в том же порядке
            keyholes, values = found.lit.of_point(int(index))
            return {"keyholes": packed(keyholes, "<u2"), "values": packed(values, "<f4")}
        chosen = np.flatnonzero(np.asarray(found.lit_point) == int(index))
        values = np.asarray(found.lit_value, dtype=np.float32)[chosen]
        order = np.argsort(-values, kind="stable")
        return {"keyholes": packed(np.asarray(found.lit_keyhole)[chosen][order], "<u2"), "values": packed(values[order], "<f4")}


    @staticmethod
    def graph(graph: HierarchyGraph, maps: tuple[LevelMap, ...], primary: "PrimaryMap | None", sticks: TrainingSticks) -> dict:
        """Граф иерархии для страницы 3D: по ярусу — узлы и связи вниз (начало связей узла и номера узлов яруса ниже);
        у ярусов уровней — клетки точек на карте и цифры, у битов — детектор, номер бита и место детектора."""
        shown: dict[str, object] = {f"level{level.number}": level for level in maps}
        if primary is not None:
            shown["level0"] = primary
        tiers = []
        for number, name in enumerate(graph.tiers):
            tier: dict = {"name": name, "count": int(graph.counts[number])}
            if number:
                tier["offsets"] = packed(graph.offsets[number - 1], "<u4")
                tier["children"] = packed(graph.children[number - 1], "<u4")
            layout = shown.get(name)
            if layout is not None:
                tier.update({"height": int(layout.height), "width": int(layout.width), "cells": packed(layout.cells, "<i2"),
                             "labels": packed(layout.labels, "u1")})
                if isinstance(layout, LevelMap):
                    tier["picture"] = packed(layout.point_picture, "<i4")
            tiers.append(tier)
        return {
            "ok": True, "ready": True, "tiers": tiers, "classes": [int(value) for value in graph.classes],
            "bits": {"kind": packed(graph.bit_kind, "u1"), "layer": packed(graph.bit_layer, "u1"),
                     "detector": packed(graph.bit_detector, "<i4"), "bit": packed(graph.bit_index, "<i4"),
                     "y": packed(graph.bit_y, "<f4"), "x": packed(graph.bit_x, "<f4"), "angle": packed(graph.bit_angle, "<f4"),
                     "circleLayers": graph.circle_layers, "angleLayers": graph.angle_layers, "anglePeriod": graph.angle_period,
                     "side": graph.side},
            # Картинка точки — номер среди обучающих: её цифра и номер в MNIST train.
            "pictureLabel": packed(sticks.labels, "u1"), "pictureIndex": packed(sticks.index, "<i4"),
            "stats": graph.stats,
        }


def encoded(payload: dict) -> bytes:
    """Ответ страницы байтами JSON."""
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


class SightAnswers:
    """Ответы на рисунок в одном процессе: путь через обученный цикл и его упаковка для страницы.

    Последний путь помнится вместе со своим рисунком: запрос точки того же рисунка его не пересчитывает.
    """

    def __init__(self, ladder: TrainedLadder, maps: tuple[LevelMap, ...], lit_per_piece: int) -> None:
        self._ladder = ladder
        self._maps = maps
        self._lit = int(lit_per_piece)
        self._image: bytes = b""
        self._sight: Sight | None = None
        self._lock = threading.Lock()  # один рисунок за раз: системный слой и видеокарта общие

    def _path(self, image: bytes, final: bool) -> Sight:
        with self._lock:
            if self._sight is None or self._image != image:
                pixels = np.frombuffer(image, dtype=np.uint8).reshape(SIDE, SIDE)
                self._sight = self._ladder.see(pixels, log=final)
                self._image = image
            elif final:
                # Последний кадр штриха уже посчитан, пока кисть вели: итог пишется в журнал без повторного пути.
                self._ladder.log(self._sight)
            return self._sight

    def see(self, image: bytes, final: bool, point: "tuple[int, int] | None") -> bytes:
        """Путь рисунка для страницы; point — выбранная точка карты (уровень, номер): её кусочки идут в том же ответе."""
        sight = self._path(image, final)
        answer = {"ok": True, **DashboardData.sight(sight, self._maps, self._lit)}
        if point is not None:
            answer["point"] = DashboardData.point(sight, int(point[0]), int(point[1]))
        return encoded(answer)

    def point(self, image: bytes, level: int, index: int) -> bytes:
        return encoded({"ok": True, **DashboardData.point(self._path(image, False), level, index)})


def worker(connection, changes: dict, count: "int | None", map_points: "int | None", load: "str | None" = None) -> None:  # noqa: ANN001
    """Рабочий процесс: свой обученный цикл (шаги — из кеша; load — из снимка, без сверки) и ответы на рисунки по
    запросам главного процесса.

    Запрос — ("see", рисунок, точка) или ("point", рисунок, уровень, номер точки); ответ — ("ok", байты JSON) или
    ("error", причина). Главный процесс закрылся — соединение рвётся, и рабочий выходит сам.
    """
    try:
        damp = Damp(changes=changes or None, log_file=False)
        ladder = damp.cycle.load(load, check=0) if load else damp.cycle.trained(count, map_points=map_points)
        answers = SightAnswers(ladder, ladder.maps(), int(damp.settings["DASHBOARD_LIT_PER_PIECE"]))
        connection.send(("ready", ""))
    except Exception as error:  # noqa: BLE001 — причину видит главный процесс
        connection.send(("failed", f"{type(error).__name__}: {error}"))
        return
    while True:
        try:
            request = connection.recv()
        except (EOFError, OSError):
            return
        try:
            if request[0] == "see":
                connection.send(("ok", answers.see(request[1], False, request[2])))
            else:
                connection.send(("ok", answers.point(request[1], request[2], request[3])))
        except Exception as error:  # noqa: BLE001 — странице нужна причина
            connection.send(("error", f"{type(error).__name__}: {error}"))


class SightWorkers:
    """Рабочие процессы пути рисунка: в каждом свой обученный цикл, рисунки считаются параллельно.

    Процессы поднимаются по одному в фоне (цикл каждого — из кеша шагов; рабочие файлы у них общие, поэтому не
    разом). Они — копии главного цикла: в окно Rerun и в журнал не пишут. Процессы — не «демоны»: раскладка малой
    карты заводит свои параллельные процессы, а «демону» это запрещено. Поэтому сервер закрывает их сам (stop); если
    главный процесс убит, соединение рвётся и рабочие выходят сами.
    """

    def __init__(self, count: int, changes: dict, train: "int | None", map_points: "int | None",
                 load: "str | None" = None, notify: "Callable[[str], None] | None" = None) -> None:
        self.count = int(count)
        self._load = load
        self._notify = notify
        self.ready = 0
        self.failed = ""
        self._changes = dict(changes)
        self._train = train
        self._map_points = map_points
        self._idle: "queue.Queue[int]" = queue.Queue()
        self._connections: dict[int, object] = {}
        self._processes: list = []
        self._stopped = False

    def start(self) -> None:
        threading.Thread(target=self._launch, daemon=True).start()

    def _launch(self) -> None:
        context = multiprocessing.get_context("spawn")
        for number in range(self.count):
            if self._stopped:
                return
            parent, child = context.Pipe()
            before = os.environ.get("RERUN")
            os.environ["RERUN"] = "off"  # окно Rerun — у главного процесса
            try:
                process = context.Process(target=worker, args=(child, self._changes, self._train, self._map_points, self._load),
                                          daemon=False)
                process.start()
                self._processes.append((process, parent))
            finally:
                if before is None:
                    os.environ.pop("RERUN", None)
                else:
                    os.environ["RERUN"] = before
            child.close()
            try:
                status, note = parent.recv()
            except (EOFError, OSError):
                status, note = "failed", "рабочий процесс закрылся при запуске"
            if status != "ready":
                self.failed = str(note)
                continue
            self._connections[number] = parent
            self._idle.put(number)
            self.ready += 1
        if self._notify is not None and not self._stopped:
            failed = f"; не поднялся: {self.failed}" if self.failed else ""
            self._notify(f"рабочие процессы готовы — {self.ready} из {self.count}, рисунки считаются параллельно{failed}")

    def stop(self) -> None:
        """Закрыть рабочие процессы: соединение рвётся — рабочий выходит; кто ещё загружает цикл — снимается."""
        self._stopped = True
        self.ready = 0
        for process, connection in self._processes:
            try:
                connection.close()
            except OSError:
                pass
        for process, _ in self._processes:
            process.join(timeout=3.0)
            if process.is_alive():
                process.terminate()

    def ask(self, request: tuple) -> "bytes | None":
        """Ответ свободного рабочего процесса; None — готовых процессов нет (считает главный)."""
        if not self.ready:
            return None
        number = self._idle.get()
        connection = self._connections[number]
        try:
            connection.send(request)
            status, payload = connection.recv()
        except (EOFError, OSError):
            self.ready -= 1  # процесс закрылся: в очередь свободных он не возвращается
            return None
        self._idle.put(number)
        if status != "ok":
            raise RuntimeError(str(payload))
        return payload


class DashboardServer:
    """Обученный цикл и сервер страницы на этом компьютере (адрес 127.0.0.1: снаружи недоступен)."""

    def __init__(self, damp: Damp, *, count: int | None = None, map_points: int | None = None, port: int | None = None,
                 load: str | None = None, save: str | None = None, label: str = "", workers: int | None = None,
                 notify: "Callable[[str], None] | None" = None) -> None:
        """load — папка снимка обученного цикла: цикл берётся из неё без обучения (damp — с настройками снимка,
        `Damp.from_snapshot`), а снимки той же папки идут на выбор карты; save — записать снимок после обучения
        (label — его подпись); workers — рабочих процессов, None — DASHBOARD_WORKERS; notify — куда сказать о
        событиях после запуска (рабочие процессы готовы, карта сменилась): строку печатает команда."""
        self._damp = damp
        self._count = count
        self._map_points = map_points
        self._load = load
        self._save = save
        self._label = str(label)
        self._workers_wanted = int(damp.settings["DASHBOARD_WORKERS"] if workers is None else workers)
        self._notify = notify
        self.saved = None  # SnapshotReport записанного снимка (save)
        # Выбор карты: снимки из папки загруженного снимка, без перезапуска. Снимок сверяется при первой загрузке в
        # этом запуске, повторно — нет (итог сверки помнится). Пока карта меняется, пути рисунков ждут (_switch).
        self._root = Path(load).parent if load else None
        self._current = Path(load).name if load else ""
        self._loading = ""
        self._checked: dict[str, SnapshotReport] = {}
        self._switch = threading.Lock()
        # Фон после загрузки карты (_background): первая картинка сверки строит память видеокарты, затем грузятся
        # примеры кнопки «пример», затем идёт остальная сверка снимка — между рисунками, уступая им очередь.
        self._task: threading.Thread | None = None
        self._token: object = None  # знак текущего фона: сменился — прежний фон выходит
        self._progress = {"name": "", "done": 0, "total": 0, "same": 0, "running": False}
        self._wanted = 0  # сколько рисунков ждут своей очереди: фон пропускает их вперёд
        self._wanted_lock = threading.Lock()
        self._drawn = 0.0  # когда был последний рисунок (time.monotonic): сверка ждёт паузы в рисовании
        self._examples_lock = threading.Lock()
        self._host = str(damp.settings["DASHBOARD_HOST"])
        self._port = int(damp.settings["DASHBOARD_PORT"] if port is None else port)
        self._ladder: TrainedLadder | None = None
        self._answers: SightAnswers | None = None  # ответы главного процесса
        self._workers: SightWorkers | None = None  # рабочие процессы: поднимаются в serve
        self._maps: tuple[LevelMap, ...] = ()
        self._lit = int(damp.settings["DASHBOARD_LIT_PER_PIECE"])
        # Настройки примеров читаются здесь, один раз: чтение настройки на запрос шло бы мимо очереди рисунков, а
        # значения настроек в системном слое общие на весь процесс.
        self._example_digit = int(damp.settings["LADDER_FIGURE_DIGIT"])
        self._example_count = int(damp.settings["DASHBOARD_EXAMPLES"])
        self._model: bytes = b""
        self._examples = None  # (картинки, цифры) MNIST t10k для кнопки «пример»
        self._now = damp  # Damp карты, которая сейчас отвечает: после смены карты — с настройками её снимка
        self._settings: bytes = b""  # ответ /api/settings этой карты (собирается по первому запросу)
        # Граф иерархии карты (GET /api/graph): собирается в фоне по первому запросу; знак сборки сменился — прежняя выходит.
        self._graph: bytes = b""
        self._graph_token: object = None
        self._graph_progress: dict = {"running": False, "done": 0, "total": 0, "error": "", "from": ""}

    @property
    def address(self) -> str:
        return f"http://{self._host}:{self._port}/"

    def prepare(self) -> TrainedLadder:
        """Обучить цикл (шаги — из кеша, если такой цикл уже был) либо взять его из снимка (load), при save — записать
        снимок, и собрать карты уровней для страницы."""
        if self._load:
            # Снимок: сразу — только первая картинка сверки (она же строит память видеокарты: первый рисунок её не
            # ждёт, а снимок, который этот код не ведёт, виден сразу); остальная сверка и примеры — в фоне (_background).
            ladder = self._damp.cycle.load(self._load, check=0)
            first = ladder.verify(0, 1)
        else:
            ladder = self._damp.cycle.trained(self._count, map_points=self._map_points)
        if self._save:
            self.saved = ladder.save(self._save, label=self._label)
        self._install(self._damp, ladder)
        if self._load:
            self._start_background(self._current, ladder, check=True, same=first)
        else:
            self._load_examples()
        return ladder

    def _load_examples(self) -> None:
        """Примеры кнопки «пример» — проверочные картинки MNIST t10k (в обучении их нет), все 10 000, как есть (без
        разбора на штрихи: путь рисунка разберёт сам). Читаются один раз: в фоне после загрузки карты либо первым
        нажатием кнопки."""
        with self._examples_lock:
            if self._examples is None:
                self._examples = self._damp.stimuli.pictures("test")

    def _start_background(self, name: str, ladder: TrainedLadder, *, check: bool, same: int = 0) -> None:
        """Запустить фон карты name (прежний фон выходит на ближайшей картинке). Первая картинка сверки уже пройдена
        при загрузке (same — совпала ли она: 1 или 0); check — досверить остальные картинки снимка."""
        token = object()
        self._token = token
        total = ladder.control_pictures if check else 0
        done = min(1, total)
        self._progress = {"name": name if check else "", "done": done, "total": total, "same": int(same) if check else 0,
                          "running": check}
        self._task = threading.Thread(target=self._background, args=(token, name, ladder, total, check, int(same)), daemon=True)
        self._task.start()

    def _background(self, token: object, name: str, ladder: TrainedLadder, total: int, check: bool, same: int) -> None:
        """Фон после загрузки карты: примеры кнопки «пример», затем остальные картинки сверки снимка (check; первая
        пройдена при загрузке), по одной под замком смены карты. Сверка идёт в паузах рисования: пока рисунки идут
        (последний был меньше CHECK_IDLE_SECONDS назад) или ждут очереди, она стоит — кадрам штриха не мешает.
        Итог сверки — тот же, что у сверки всех картинок разом при загрузке."""
        try:
            self._load_examples()
            for index in range(1, total):
                while token is self._token and (self._wanted or time.monotonic() - self._drawn < CHECK_IDLE_SECONDS):
                    time.sleep(0.02)  # рисуют — сверка ждёт паузы
                with self._switch:
                    if token is not self._token:
                        return  # карта сменилась: этот фон больше не нужен
                    same += ladder.verify(index, index + 1)
                self._progress = {"name": name, "done": index + 1, "total": total, "same": same, "running": True}
            if token is not self._token:
                return
            if check:
                self._checked[name] = dataclasses.replace(ladder.snapshot, control=total, same=same)
                self._progress = {"name": name, "done": total, "total": total, "same": same, "running": False}
                if self._notify is not None:
                    warn = "" if same == total else " — ВНИМАНИЕ: другой код или версии библиотек, ответы могут отличаться"
                    self._notify(f"сверка снимка {name} на {total} картинках t10k — совпало {same} из {total}{warn}")
        except Exception as error:  # noqa: BLE001 — фон не должен ронять сервер: причина — в консоль и на страницу
            if token is self._token:
                self._progress = {**self._progress, "running": False, "error": f"{type(error).__name__}: {error}"}
                if self._notify is not None:
                    self._notify(f"фоновая сверка снимка {name} остановилась: {type(error).__name__}: {error}")

    def wait_background(self, timeout: float | None = None) -> bool:
        """Дождаться конца фона (сверка снимка, примеры); вернуть, закончился ли он."""
        task = self._task
        if task is not None:
            task.join(timeout)
        return task is None or not task.is_alive()

    def _install(self, damp: Damp, ladder: TrainedLadder) -> None:
        """Цикл для страницы: карты уровней, ответы на рисунки и модель страницы (настройки страницы — у damp)."""
        maps = ladder.maps()
        model = DashboardData.model(ladder, maps, ladder.sticks(), damp.settings)
        self._model = json.dumps(model, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self._ladder, self._maps, self._answers = ladder, maps, SightAnswers(ladder, maps, self._lit)
        self._now, self._settings = damp, b""
        self._graph, self._graph_token = b"", None  # граф прежней карты не годится: сборка (если шла) выходит
        self._graph_progress = {"running": False, "done": 0, "total": 0, "error": "", "from": ""}

    LOCAL = ("DASHBOARD_", "LOG_", "CACHE_", "RERUN_", "FIGURE_", "README_FIGURES_", "BENCH_")  # настройки машины и страницы

    def settings(self) -> bytes:
        """Настройки карты, которая сейчас отвечает, — байты JSON: по каждому ключу файла настроек значение карты (из
        снимка), значение своего config.toml, раздел, тег и пояснение из комментариев файла; описание снимка."""
        if not self._settings:
            # Чтение настроек — под замком смены карты, в очередь с рисунками и фоновой сверкой: значения настроек в
            # системном слое общие на весь процесс (settings.overridden), и два потока, читающие их разом, сбили бы
            # друг другу и «своё» значение, и счёт рисунка.
            with self._switch:
                damp, own = self._now, Damp(log_file=False)
                rows = []
                for name, note in ConfigNotes.read(own.settings.path).items():
                    try:
                        value, mine = damp.settings[name], own.settings[name]
                    except KeyError:
                        continue
                    rows.append({"name": name, "value": value, "own": mine, "local": name.startswith(self.LOCAL), **note})
            snapshot = None
            if self._root is not None:
                report = next((item for item in damp.cycle.snapshots(str(self._root)) if Path(item.path).name == self._current), None)
                if report is not None:
                    snapshot = {"name": self._current, "label": report.label, "version": report.version, "commit": report.commit,
                                "created": report.created, "pictures": report.train_pictures, "levels": report.levels,
                                "megabytes": report.megabytes, "folder": str(self._root)}
            payload = {"ok": True, "snapshot": snapshot, "config": own.settings.path.name, "version": damp.version, "settings": rows}
            self._settings = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str).encode("utf-8")
        return self._settings

    def graph(self) -> bytes:
        """Граф иерархии карты (`GET /api/graph`) — байты JSON. Готов — сам граф; нет — ход сборки (`ready: false`), а
        первый запрос запускает её в фоне."""
        if self._graph:
            return self._graph
        if self._graph_token is None and not self._graph_progress.get("error") and self._ladder is not None:
            token = object()
            self._graph_token = token
            self._graph_progress = {"running": True, "done": 0, "total": 0, "error": "", "from": ""}
            threading.Thread(target=self._graph_run, args=(token, self._ladder, self._maps, self._current), daemon=True).start()
        return json.dumps({"ok": True, "ready": False, **self._graph_progress}, ensure_ascii=False).encode("utf-8")

    def _graph_run(self, token: object, ladder: TrainedLadder, maps: tuple[LevelMap, ...], name: str) -> None:
        """Фон: граф иерархии карты — из файла рядом со снимком (если он той же карты) либо сборкой: обучающие картинки
        по одной через обученный цикл под замком смены карты, рисунки, ждущие очереди, идут вперёд. Граф снимка
        пишется в файл: следующий запуск его не собирает."""
        try:
            report = ladder.snapshot
            path = self._root / GRAPH_FOLDER / f"{name}.npz" if self._root is not None and name and report is not None else None
            source = "" if report is None else f"{name}|{report.version}|{report.commit}|{report.created}|{report.label}"
            graph = None
            if path is not None and path.is_file():
                try:
                    found, saved = self._damp.cycle.graph(str(path))
                    graph = found if saved == source else None
                except (OSError, ValueError, KeyError):
                    graph = None  # файл не читается — граф собирается заново
                if graph is not None:
                    self._graph_progress = {**self._graph_progress, "from": str(path)}
            if graph is None:
                with self._switch:
                    if token is not self._graph_token:
                        return
                    build = ladder.graph_build()
                total = build.pictures
                self._graph_progress = {**self._graph_progress, "total": total}
                for index in range(total):
                    while token is self._graph_token and self._wanted:
                        time.sleep(0.02)  # рисунок ждёт очереди — он первый
                    with self._switch:
                        if token is not self._graph_token:
                            return
                        build.add(index)
                    self._graph_progress = {**self._graph_progress, "done": index + 1}
                with self._switch:
                    if token is not self._graph_token:
                        return
                    graph = build.finish(None if path is None else str(path), source=source)
            with self._switch:  # первичная карта читает настройки — в очередь с рисунками
                if token is not self._graph_token:
                    return
                primary = ladder.primary_map()
            payload = DashboardData.graph(graph, maps, primary, ladder.sticks())
            body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            if token is self._graph_token:
                self._graph = body
                self._graph_progress = {**self._graph_progress, "running": False}
                if self._notify is not None:
                    links = int(graph.stats.get("links", 0))
                    self._notify(f"граф иерархии готов: ярусов {len(graph.tiers)}, узлов {sum(graph.counts)}, связей {links}"
                                 + (f" (файл {path})" if path is not None else ""))
        except Exception as error:  # noqa: BLE001 — фон не должен ронять сервер: причина — на страницу и в консоль
            if token is self._graph_token:
                self._graph_progress = {**self._graph_progress, "running": False, "error": f"{type(error).__name__}: {error}"}
                if self._notify is not None:
                    self._notify(f"граф иерархии не собран: {type(error).__name__}: {error}")

    @property
    def ladder(self) -> TrainedLadder | None:
        """Обученный цикл, который сейчас отвечает странице."""
        return self._ladder

    @property
    def model(self) -> bytes:
        """Модель страницы (`GET /api/model`) — байты JSON."""
        return self._model

    def snapshots(self) -> dict:
        """Карты на выбор — снимки из папки загруженного снимка: какой загружен, какой грузится, их сверка в этом
        запуске; `enabled` — можно ли менять, `reason` — почему нельзя."""
        reason = ""
        if self._root is None:
            reason = "карта выбирается, когда дашборд запущен из снимка: python client/run.py dashboard --load ПАПКА"
        elif self._workers_wanted > 0:
            reason = "с рабочими процессами карта не меняется: запустите с --workers 0"
        items = []
        for report in self._damp.cycle.snapshots(str(self._root)) if self._root is not None else ():
            name = Path(report.path).name
            checked = self._checked.get(name)
            items.append({
                "name": name, "label": report.label, "pictures": report.train_pictures, "levels": report.levels,
                "version": report.version, "commit": report.commit, "created": report.created, "megabytes": report.megabytes,
                "check": None if checked is None else {"same": checked.same, "control": checked.control},
            })
        return {"enabled": not reason and len(items) > 1, "reason": reason or ("в папке один снимок" if len(items) < 2 else ""),
                "current": self._current, "loading": self._loading, "version": self._damp.version, "items": items,
                # Сверка снимка в фоне: какой снимок, сколько картинок пройдено и совпало, идёт ли ещё.
                "checking": dict(self._progress)}

    def switch(self, name: str) -> dict:
        """Сменить карту: цикл другого снимка из той же папки, без перезапуска. Видеопамять прежнего цикла
        освобождается до загрузки нового; не загрузится новый — отвечает прежний. Снимок сверяется при первой загрузке
        в этом запуске — в фоне, после смены (`snapshots()["checking"]`), повторно — без сверки. Пока карта меняется,
        пути рисунков ждут. Вернуть — `snapshots()` и `fresh`: запущена ли сверка."""
        offered = self.snapshots()
        if not offered["enabled"]:
            raise ValueError(offered["reason"])
        if name not in {item["name"] for item in offered["items"]}:
            raise ValueError(f"в папке {self._root} нет снимка {name!r}")
        fresh = False
        with self._switch:  # рисунок, что уже идёт через прежний цикл, доходит до конца; следующие ждут нового
            if name != self._current:
                self._loading = name
                try:
                    fresh = self._swap(name)
                finally:
                    self._loading = ""
        return {**self.snapshots(), "fresh": fresh}

    def _swap(self, name: str) -> bool:
        folder = str(self._root / name)
        fresh = name not in self._checked
        own = {"CACHE_ENABLED": self._damp.settings["CACHE_ENABLED"]}  # снимку кеш шагов не нужен: как у первого
        old = self._ladder
        if old is not None:
            old.release()
        self._token = None  # фон прежней карты выходит
        try:
            damp = Damp.from_snapshot(folder, changes=own)
            ladder = damp.cycle.load(folder, check=0)
            # Первая картинка сверки — сразу: она строит память видеокарты под новую карту и показывает, ведёт ли этот
            # код снимок вообще (снимок другой версии читается, но картинку не ведёт); остальная сверка — в фоне.
            first = ladder.verify(0, 1)
        except Exception as error:  # noqa: BLE001 — снимок не читается или не ведёт картинку: отвечает прежний цикл
            if old is not None:
                # Прежняя карта: память видеокарты — заново (первая картинка сверки), недосверенная — досверяется.
                self._start_background(self._current, old, check=self._current not in self._checked, same=old.verify(0, 1))
            reason = self._unreadable(name, error)
            if self._notify is not None:
                self._notify(f"карта не сменилась — {reason}; осталась {self._current}")
            raise RuntimeError(reason) from error
        self._install(damp, ladder)
        self._current = name
        del old
        gc.collect()
        if self._notify is not None:
            check = "сверка идёт в фоне" if fresh else "без сверки: снимок сверен в этом запуске раньше"
            self._notify(f"карта сменена — {name}: уровней {ladder.levels}, обучающих картинок {ladder.train_pictures}; {check}")
        # Фон: у нового снимка — остальная сверка.
        self._start_background(name, ladder, check=fresh, same=first)
        return fresh

    def _unreadable(self, name: str, error: Exception) -> str:
        """Почему снимок не загрузился: чаще всего он записан другой версией кода."""
        item = next((item for item in self.snapshots()["items"] if item["name"] == name), {})
        version = str(item.get("version", ""))
        other = (f"записан версией {version}" + (f" (коммит {item.get('commit')})" if item.get("commit") else "") +
                 f", а код — {self._damp.version}; " if version and version != self._damp.version else "")
        return f"снимок {name} {other}прочитать не удалось: {type(error).__name__}: {error}"

    def example(self, digit: int | None = None, mnist: int | None = None) -> dict:
        """Пример MNIST t10k и его номер в MNIST. По умолчанию — случайная пятёрка (цифра рисунков проекта,
        LADDER_FIGURE_DIGIT) из первых DASHBOARD_EXAMPLES картинок, каждый раз другая; digit — другая цифра; mnist —
        картинка с этим номером (любая из набора)."""
        self._load_examples()  # обычно уже загружены фоном
        images, digits = self._examples
        if mnist is not None:
            index = int(mnist)
            if not 0 <= index < int(images.shape[0]):
                raise ValueError(f"в MNIST t10k картинки № 0…{int(images.shape[0]) - 1}, а не {index}")
        else:
            wanted = self._example_digit if digit is None else int(digit)
            pool = np.flatnonzero(np.asarray(digits[: self._example_count]) == wanted)
            if not pool.size:
                raise ValueError(f"среди примеров нет цифры {wanted}")
            index = int(random.choice(pool.tolist()))
        image = np.asarray(images[index], dtype=np.uint8)
        return {"image": packed(image, "u1"), "mnist": index, "digit": int(digits[index]), "pictures": int(images.shape[0])}

    @staticmethod
    def _image(body: dict) -> bytes:
        raw = base64.b64decode(str(body["image"]))
        if len(raw) != SIDE * SIDE:
            raise ValueError(f"рисунок должен быть {SIDE}×{SIDE} байт")
        return raw

    def see(self, body: dict) -> bytes:
        """Путь рисунка из запроса страницы: {"image": base64 784 байт, "final": штрих закончен, "point": выбранная
        точка карты [уровень с нуля, номер] или её нет}. Ответ — байты JSON.

        Рисунок посреди штриха считает свободный рабочий процесс; последний рисунок штриха (final) — главный: его
        итог пишется в журнал. Нет готовых рабочих процессов — всё считает главный.
        """
        raw, final = self._image(body), bool(body.get("final", False))
        point = None if body.get("point") is None else (int(body["point"][0]), int(body["point"][1]))
        if not final and self._workers is not None:
            answer = self._workers.ask(("see", raw, point))
            if answer is not None:
                return answer
        with self._turn():  # карта меняется — рисунок ждёт нового цикла и через прежний уже не пойдёт
            return self._answers.see(raw, final, point)

    def point(self, body: dict) -> bytes:
        """Кусочки рисунка, зажёгшие точку карты: {"image": рисунок, "level": уровень с нуля, "index": номер точки}."""
        raw, level, index = self._image(body), int(body["level"]), int(body["index"])
        if self._workers is not None:
            answer = self._workers.ask(("point", raw, level, index))
            if answer is not None:
                return answer
        with self._turn():
            return self._answers.point(raw, level, index)

    @contextlib.contextmanager
    def _turn(self):  # noqa: ANN202
        """Очередь рисунка к циклу: замок смены карты; пока рисунок ждёт, фоновая сверка пропускает его вперёд."""
        with self._wanted_lock:
            self._wanted += 1
        self._drawn = time.monotonic()
        try:
            self._switch.acquire()
        finally:
            with self._wanted_lock:
                self._wanted -= 1
        try:
            yield
        finally:
            self._drawn = time.monotonic()
            self._switch.release()

    def status(self) -> dict:
        """Сколько рабочих процессов готово, сколько задано и причина, если процесс не поднялся."""
        workers = self._workers
        if workers is None:
            return {"ready": 0, "workers": 0, "failed": ""}
        return {"ready": workers.ready, "workers": workers.count, "failed": workers.failed}

    def serve(self, ready: "Callable[[], None] | None" = None) -> None:
        """Обслуживать страницу, пока процесс не остановят (Ctrl+C). Рабочие процессы поднимаются в фоне.

        ready зовётся, когда порт уже слушается: страницу можно открывать (команда пишет «ГОТОВО» и открывает браузер).
        """
        if self._workers_wanted > 0:
            self._workers = SightWorkers(self._workers_wanted, self._damp.settings.changes, self._count, self._map_points,
                                         self._load, notify=self._notify)
            self._workers.start()
        http = self._http()
        if ready is not None:
            ready()
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            http.server_close()
            if self._workers is not None:
                self._workers.stop()

    def snapshot(self, path: str, *, query: str = "example&pin=2:30", width: int = 1920, height: int = 1080) -> str:
        """Снимок страницы для README: пример-пятёрка (каждый раз другая) и выбранный кусочек уровня 2 со следом.

        Сервер поднимается на время снимка; браузер — Chrome через playwright (без окна; необязательная зависимость).
        """
        import importlib

        sync_playwright = importlib.import_module("playwright.sync_api").sync_playwright
        http = self._http()
        worker = threading.Thread(target=http.serve_forever, daemon=True)
        worker.start()
        try:
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(channel="chrome", headless=True)
                page = browser.new_page(viewport={"width": int(width), "height": int(height)})
                page.goto(f"{self.address}?{query}")
                page.wait_for_function("document.querySelector('#digit').textContent !== '—'", timeout=60000)
                page.wait_for_timeout(1500)  # вспышка новых кластеров гаснет за 0.9 с
                Path(path).parent.mkdir(parents=True, exist_ok=True)
                page.screenshot(path=str(path))
                browser.close()
        finally:
            http.shutdown()
            http.server_close()
        return str(path)

    def _http(self) -> ThreadingHTTPServer:
        """HTTP-сервер страницы на адресе DASHBOARD_HOST:порт."""
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:  # noqa: ANN002
                """Запросов за рисованием десятки в секунду — в консоль они не пишутся; итог штриха пишет журнал системы."""

            def _send(self, status: int, body: bytes, kind: str) -> None:
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def _json(self, payload: dict, status: int = 200) -> None:
                self._send(status, json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
                           "application/json; charset=utf-8")

            def do_GET(self) -> None:  # noqa: N802
                path = urlparse(self.path).path
                if path == "/api/model":
                    self._send(200, server._model, "application/json; charset=utf-8")
                    return
                if path == "/api/status":
                    self._json({"ok": True, **server.status()})
                    return
                if path == "/api/graph":
                    self._send(200, server.graph(), "application/json; charset=utf-8")
                    return
                if path == "/api/snapshots":
                    self._json({"ok": True, **server.snapshots()})
                    return
                if path == "/api/settings":
                    try:
                        self._send(200, server.settings(), "application/json; charset=utf-8")
                    except Exception as error:  # noqa: BLE001
                        self._json({"ok": False, "error": f"{type(error).__name__}: {error}"}, 500)
                    return
                if path == "/api/example":
                    try:
                        query = parse_qs(urlparse(self.path).query)
                        digit, mnist = query.get("digit", [None])[0], query.get("mnist", [None])[0]
                        self._json({"ok": True, **server.example(None if digit is None else int(digit),
                                                                 None if mnist is None else int(mnist))})
                    except ValueError as error:
                        self._json({"ok": False, "error": str(error)}, 400)
                    except Exception as error:  # noqa: BLE001
                        self._json({"ok": False, "error": f"{type(error).__name__}: {error}"}, 500)
                    return
                if path == "/favicon.ico":
                    self._send(204, b"", "image/x-icon")  # значка нет: пустой ответ, без ошибки в консоли браузера
                    return
                name = "index.html" if path == "/" else path[len("/static/"):] if path.startswith("/static/") else ""
                file = STATIC / Path(name).name if name else None
                kind = KINDS.get(file.suffix) if file is not None else None
                if kind is None or Path(name).name != name or not file.is_file():
                    self._send(404, "нет такой страницы".encode("utf-8"), "text/plain; charset=utf-8")
                    return
                self._send(200, file.read_bytes(), kind)

            def do_POST(self) -> None:  # noqa: N802
                path = urlparse(self.path).path
                if path not in ("/api/see", "/api/point", "/api/load"):
                    self._send(404, b"", "text/plain")
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    length = 0
                if length <= 0 or length > BODY_LIMIT:
                    self._json({"ok": False, "error": "пустой или слишком большой запрос"}, 400)
                    return
                try:
                    body = json.loads(self.rfile.read(length).decode("utf-8"))
                    if path == "/api/load":
                        try:
                            self._json({"ok": True, **server.switch(str(body["name"]))})
                        except Exception as error:  # noqa: BLE001 — причина уже человеческая: показать как есть
                            self._json({"ok": False, "error": str(error)}, 400)
                        return
                    self._send(200, server.see(body) if path == "/api/see" else server.point(body), "application/json; charset=utf-8")
                except ValueError as error:  # нельзя менять карту, нет такого снимка, неверный рисунок
                    self._json({"ok": False, "error": str(error)}, 400)
                except Exception as error:  # noqa: BLE001 — странице нужна причина, а не оборванное соединение
                    self._json({"ok": False, "error": f"{type(error).__name__}: {error}"}, 500)

        http = ThreadingHTTPServer((self._host, self._port), Handler)
        http.daemon_threads = True
        return http
