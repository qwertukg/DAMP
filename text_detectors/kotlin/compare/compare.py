"""Сверка двух отчётов JSON (JavaScript и Kotlin): та же структура и те же значения — числа точно (1 и 1.0 — одно число).

    python compare.py <отчёт-js.json> <отчёт-kotlin.json> [--ignore ключ …]

Код выхода 0 — совпало; иначе — первые расхождения (путь и значения).
"""
from __future__ import annotations

import json
import sys


def differences(a, b, path="", ignore=frozenset(), limit=20):
    """Список расхождений «путь: значение a ≠ значение b» (не больше limit)."""
    out: list[str] = []

    def walk(x, y, p):
        if len(out) >= limit:
            return
        if isinstance(x, bool) or isinstance(y, bool):
            if x is not y:
                out.append(f"{p}: {x!r} ≠ {y!r}")
            return
        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
            if x != y:
                out.append(f"{p}: {x!r} ≠ {y!r}")
            return
        if isinstance(x, dict) and isinstance(y, dict):
            keys = [k for k in x if k not in ignore]
            other = [k for k in y if k not in ignore]
            if set(keys) != set(other):
                out.append(f"{p}: ключи {sorted(set(keys) ^ set(other))} есть только в одном")
                return
            for k in keys:
                walk(x[k], y[k], f"{p}.{k}")
            return
        if isinstance(x, list) and isinstance(y, list):
            if len(x) != len(y):
                out.append(f"{p}: длина {len(x)} ≠ {len(y)}")
                return
            for i, (u, v) in enumerate(zip(x, y)):
                walk(u, v, f"{p}[{i}]")
            return
        if x != y:
            out.append(f"{p}: {x!r} ≠ {y!r}")

    walk(a, b, path)
    return out


def main() -> int:
    args = sys.argv[1:]
    ignore = set()
    if "--ignore" in args:
        i = args.index("--ignore")
        ignore = set(args[i + 1:])
        args = args[:i]
    with open(args[0], encoding="utf-8") as f:
        a = json.load(f)
    with open(args[1], encoding="utf-8") as f:
        b = json.load(f)
    found = differences(a, b, ignore=frozenset(ignore))
    if found:
        print("РАЗНИЦА:\n" + "\n".join(found))
        return 1
    print("совпало")
    return 0


if __name__ == "__main__":
    sys.exit(main())
