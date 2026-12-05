"""Этап 7 для текста: достраивание — места книги с похожим кодом голосуют за то, что стояло дальше (§2.2.5, §8.2).

§2.2.5 (нечёткий поиск): у кода набранного текста в памяти есть близкие коды. §8.2: стимул каждой точки кодового
пространства известен — у кода позиции известно его место в книге, значит, известно и что шло следом. §7.1.13.3: по
активации и содержимому активных точек видно, знает ли память предъявленное точно или собирает по частям — здесь это
доля голосов: единица — все похожие места книги продолжаются одинаково.

Доработка (в статье способа нет): продолжение строится по одному символу. Все выбранные места голосуют за символ,
стоящий сразу за ними; побеждает символ с наибольшим весом голосов, дальше идут только места, где он и стоял, и так до
дальности достраивания. Сила символа — вес оставшихся мест к весу всех голосовавших: она не растёт с расстоянием, а
продолжение — всегда настоящий кусок книги, а не смесь разных.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Continuation:
    """Одно продолжение: символы подряд от курсора и сила каждого — доля голосов мест книги, где стоит всё продолжение
    до этого символа включительно (от 1 и ниже, с расстоянием не растёт)."""

    symbols: tuple[str, ...]
    strength: tuple[float, ...]

    @property
    def text(self) -> str:
        return "".join(self.symbols)


class ContinuationVotes:
    """Голоса мест книги за продолжение (§2.2.5, §8.2).

    index — номер символа алфавита у каждой позиции книги; alphabet — её алфавит.
    """

    def __init__(self, index: "np.ndarray", alphabet: tuple[str, ...]) -> None:
        self._index = np.asarray(index, dtype=np.int64)
        self._alphabet = tuple(alphabet)

    def branches(self, positions: "np.ndarray", weights: "np.ndarray", *, reach: int, count: int, floor: float) -> list[Continuation]:
        """Продолжения по голосам мест positions с весами weights (вес — сходство кода места с кодом набранного).

        reach — на сколько символов достраивать; count — сколько продолжений (ветвей по первому символу, от сильной к
        слабой); floor — сила, ниже которой продолжение обрывается.
        """
        positions = np.asarray(positions, dtype=np.int64)
        weights = np.asarray(weights, dtype=np.float64)
        total = float(weights.sum())
        if total <= 0.0 or int(reach) < 1 or int(count) < 1:
            return []
        size = int(self._index.shape[0])
        letters = len(self._alphabet)
        inside = positions + 1 < size
        first = np.bincount(self._index[positions[inside] + 1], weights=weights[inside], minlength=letters)
        found: list[Continuation] = []
        # Ветви — по первому символу, от сильной к слабой; при равном весе — символ с меньшим номером (частый).
        for symbol in np.lexsort((np.arange(letters), -first))[: int(count)].tolist():
            strength = float(first[symbol]) / total
            if strength < float(floor) or first[symbol] <= 0.0:
                break
            keep = inside & (self._index[np.minimum(positions + 1, size - 1)] == symbol)
            places, votes = positions[keep], weights[keep]
            symbols, strengths = [self._alphabet[symbol]], [strength]
            for step in range(2, int(reach) + 1):
                ahead = places + step < size
                if not np.any(ahead):
                    break
                tally = np.bincount(self._index[places[ahead] + step], weights=votes[ahead], minlength=letters)
                best = int(np.lexsort((np.arange(letters), -tally))[0])
                strength = float(tally[best]) / total
                if strength < float(floor) or tally[best] <= 0.0:
                    break
                keep = ahead & (self._index[np.minimum(places + step, size - 1)] == best)
                places, votes = places[keep], votes[keep]
                symbols.append(self._alphabet[best])
                strengths.append(strength)
            found.append(Continuation(symbols=tuple(symbols), strength=tuple(strengths)))
        return found
