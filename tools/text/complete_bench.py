"""Замер достраивания текста памятью книги (опыт текстовой модальности, 2026-12-05). К системе — только через damp_api.

    python tools/text/complete_bench.py                    # книга TEXT_BOOK_PATH, 2000 мест, последние 10 % — проверочные
    python tools/text/complete_bench.py --places 500 --held 0.2
    python tools/text/complete_bench.py --blocks 2000      # отложить каждый десятый кусок в 2000 символов, а не конец книги

Два замера:

    «своё»   — память построена по всей книге, набирается её же кусок: знает ли память книгу;
    «чужое»  — память построена по части книги, набирается кусок отложенной части: что память угадывает в тексте,
               которого не видела. Отложен либо конец книги (--held), либо каждый десятый кусок (--blocks): у статьи в
               конце — список литературы, и проверка на нём занижает всех.

Мерка — доля мест, где символ продолжения на расстоянии 1, 2, 4, 8, 16 от курсора совпал с книгой (место без
продолжения — промах), по уровням и по правилу главной строки страницы (самый уверенный уровень). Эталон — частотная
таблица: самый длинный кусок перед курсором (до 16 символов), который встречался в тексте памяти, продолжается тем, что
стояло за ним чаще всего. Время — миллисекунд на отклик памяти.
"""
from __future__ import annotations

import argparse
import random
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "client"))

from damp_api import Damp  # noqa: E402

STEPS = (1, 2, 4, 8, 16)


class SuffixBaseline:
    """Эталон: самый длинный встречавшийся кусок перед курсором (до depth символов) и самое частое его продолжение."""

    def __init__(self, text: str, depth: int = 16) -> None:
        self.depth = depth
        self.next: list[dict[str, Counter]] = [defaultdict(Counter) for _ in range(depth + 1)]
        for place in range(len(text) - 1):
            for size in range(1, depth + 1):
                if place - size + 1 < 0:
                    break
                self.next[size][text[place - size + 1 : place + 1]][text[place + 1]] += 1

    def continuation(self, typed: str, reach: int) -> str:
        found = ""
        for _ in range(reach):
            context = typed + found
            symbol = None
            for size in range(min(self.depth, len(context)), 0, -1):
                votes = self.next[size].get(context[-size:])
                if votes:
                    symbol = votes.most_common(1)[0][0]
                    break
            if symbol is None:
                break
            found += symbol
        return found


def main_line(sight) -> str:
    """Продолжение главной строки страницы (client/dashboard/static/text.js): первое продолжение самого уверенного
    уровня (сила совпадения × доля голосов первого символа; при равенстве — шире), дальше его достраивают более широкие
    уровни, если их первое продолжение начинается так же."""
    tops = [level.continuations[0].text if level.continuations else None for level in sight.levels]
    provider, score = -1, 0.0
    for number in range(len(tops) - 1, -1, -1):
        if tops[number] is None:
            continue
        value = sight.levels[number].continuations[0].strength[0] * sight.levels[number].activation
        if value > score + 1e-9:
            provider, score = number, value
    if provider < 0:
        return ""
    line = tops[provider]
    for number in range(provider + 1, len(tops)):
        if tops[number] is not None and len(tops[number]) > len(line) and tops[number].startswith(line):
            line = tops[number]
    return line


def measure(book, places: list[int], text: str, baseline: SuffixBaseline, context: int) -> tuple[dict, float]:
    """Доля совпавших символов продолжения на расстояниях STEPS: по уровням, по главной строке и у эталона."""
    hits: dict[str, Counter] = defaultdict(Counter)
    seconds = 0.0
    for place in places:
        typed = text[max(0, place - context + 1) : place + 1]
        truth = text[place + 1 : place + 1 + max(STEPS)]
        started = time.perf_counter()
        sight = book.see(typed)
        seconds += time.perf_counter() - started
        answers = {f"окно {level.keyhole}": (level.continuations[0].text if level.continuations else "") for level in sight.levels}
        answers["главная строка"] = main_line(sight)
        answers["эталон: частоты"] = baseline.continuation(typed, max(STEPS))
        for name, answer in answers.items():
            for step in STEPS:
                if len(answer) >= step and len(truth) >= step and answer[step - 1] == truth[step - 1]:
                    hits[name][step] += 1
    return {name: {step: counts[step] / len(places) for step in STEPS} for name, counts in hits.items()}, 1000.0 * seconds / len(places)


def show(title: str, result: dict, ms: float, book) -> None:
    print(f"\n{title} — мест {ARGS.places}, отклик памяти {ms:.1f} мс", flush=True)
    print(f"{'кто достраивает':<18}" + "".join(f"{'+' + str(step):>8}" for step in STEPS))
    for name in [f"окно {width}" for width in book.keyholes] + ["главная строка", "эталон: частоты"]:
        row = result.get(name, {})
        print(f"{name:<18}" + "".join(f"{100 * row.get(step, 0.0):>7.1f}%" for step in STEPS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Замер достраивания текста памятью книги")
    parser.add_argument("--book", type=str, default=None, help="файл книги; по умолчанию TEXT_BOOK_PATH")
    parser.add_argument("--places", type=int, default=2000, help="сколько мест проверять")
    parser.add_argument("--held", type=float, default=0.1, help="доля конца книги, отложенная от памяти")
    parser.add_argument("--context", type=int, default=64, help="сколько символов перед курсором «набрано»")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--blocks", type=int, default=0, help="отложить каждый кусок такой длины с шагом 1 / held (0 — отложить конец книги)")
    parser.add_argument("--band", type=float, default=None, help="TEXT_VOTE_BAND на время замера")
    parser.add_argument("--skip-own", action="store_true", help="без замера «своё»")
    parser.add_argument("--map-points", type=int, default=2000,
                        help="предел точек карт у памяти «чужого»: достраивание читает все позиции книги, карты ему не нужны")
    ARGS = parser.parse_args()

    damp = Damp(log_file=False, changes={} if ARGS.band is None else {"TEXT_VOTE_BAND": ARGS.band})
    whole = damp.cycle.book(ARGS.book)
    text = whole.text(0, whole.symbols)
    rng = random.Random(ARGS.seed)
    if ARGS.blocks:
        size, every = int(ARGS.blocks), max(2, int(round(1.0 / ARGS.held)))
        pieces = [(first, min(len(text), first + size)) for first in range(0, len(text), size)]
        kept = "".join(text[first:last] for number, (first, last) in enumerate(pieces) if number % every != every - 1)
        ranges = [(first, last) for number, (first, last) in enumerate(pieces)
                  if number % every == every - 1 and last - first > ARGS.context + max(STEPS) + 2]
        split = f"отложен каждый {every}-й кусок по {size} символов ({len(ranges)} кусков)"
    else:
        cut = int(len(text) * (1.0 - ARGS.held))
        kept, ranges = text[:cut], [(cut, len(text))]
        split = f"отложены последние {len(text) - cut} символов"
    print(f"книга {whole.book}: символов {whole.symbols}, разных {len(whole.alphabet)}, окна {list(whole.keyholes)}; "
          f"TEXT_VOTE_BAND = {damp.settings['TEXT_VOTE_BAND']}; память «чужого» — {len(kept)} знаков, {split}", flush=True)

    if not ARGS.skip_own:
        own = [rng.randrange(ARGS.context, len(text) - max(STEPS) - 1) for _ in range(ARGS.places)]
        show("СВОЁ: память по всей книге, набирается её кусок", *measure(whole, own, text, SuffixBaseline(text), ARGS.context), whole)

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "kept.txt"
        path.write_text(kept, encoding="utf-8", newline="")
        started = time.perf_counter()
        part = damp.cycle.book(path, map_points=ARGS.map_points)
        print(f"\nпамять по оставленной части построена за {time.perf_counter() - started:.0f} с: точек на картах "
              f"{[level.points for level in part.maps()]}", flush=True)
        held = []
        while len(held) < ARGS.places:
            first, last = ranges[rng.randrange(len(ranges))]
            held.append(rng.randrange(first + ARGS.context, last - max(STEPS) - 1))
        show("ЧУЖОЕ: память по оставленной части, набирается кусок отложенной",
             *measure(part, held, text, SuffixBaseline(kept), ARGS.context), part)
