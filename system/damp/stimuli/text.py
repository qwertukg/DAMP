"""Этап 1: текст как стимул — одна строка символов (вне статьи; метод автора проекта, 2026-12-05).

Автор: «Текст представляют как одну строку символов… Затем её проходят слева направо и строят отдельный битовый код
для каждой позиции»; «все символы учитываем, переносы текста например тоже символ». Здесь — только подготовка строки:
чтение книги (текст UTF-8 либо PDF с текстовым слоем) и разбор на символы. Код позиции строит damp.encoding.text_code.

В статье текст кодируется иначе (§2.3.5 — символ × место в слове, §7.1.4 — разбиения слов на фрагменты); способ автора
в неё не входит, поэтому события журнала идут с пометкой «вне статьи».
"""
from __future__ import annotations

import os
import shutil
import subprocess
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from damp import settings
from damp.article_refs import OUTSIDE_ARTICLE
from damp.logging import LOGGER


class TextSymbols:
    """Разбор текста на символы.

    Символ — один знак Юникода после нормализации NFC; знаки, которые ставятся над предыдущим (чёрточка, тильда), идут
    вместе с ним одним символом — как графема в демонстрации автора.
    """

    @classmethod
    def clean(cls, text: str, *, lowercase: bool | None = None) -> str:
        """Строка символов как есть: каждый знак текста — символ, в том числе пробелы, переводы строк и разрывы страниц
        (автор 2026-12-05: «все символы учитываем, переносы текста например тоже символ»). Меняется только запись одного и
        того же знака: нормализация NFC, перевод строки любого вида (CR LF, CR) — один символ перевода строки.

        lowercase — привести буквы к строчным (None — TEXT_LOWERCASE; автор 2026-12-05: «приводить к одному»).
        """
        lower = bool(settings.TEXT_LOWERCASE) if lowercase is None else bool(lowercase)
        text = unicodedata.normalize("NFC", str(text)).replace("\r\n", "\n").replace("\r", "\n")
        return text.lower() if lower else text

    @staticmethod
    def split(text: str) -> list[str]:
        """Символы строки по порядку; надстрочный знак присоединяется к символу перед ним."""
        symbols: list[str] = []
        for char in text:
            if symbols and unicodedata.combining(char):
                symbols[-1] += char
            else:
                symbols.append(char)
        return symbols


@dataclass(frozen=True)
class TextLine:
    """Текст одной строкой символов (перевод строки — тоже символ): алфавит и номер символа алфавита у каждой позиции.

    Алфавит — все разные символы строки, от частых к редким (при равной частоте — по порядку знаков Юникода).
    """

    alphabet: tuple[str, ...]
    index: "np.ndarray"  # (N,) номер символа алфавита у каждой позиции
    name: str = ""

    @property
    def count(self) -> int:
        return int(self.index.shape[0])

    def symbols(self, first: int = 0, last: int | None = None) -> list[str]:
        """Символы позиций first…last−1."""
        return [self.alphabet[number] for number in self.index[first:last].tolist()]

    def text(self, first: int = 0, last: int | None = None) -> str:
        """Текст позиций first…last−1."""
        return "".join(self.symbols(first, last))

    @classmethod
    def of(cls, symbols: Sequence[str], name: str = "") -> "TextLine":
        """Строка из готовых символов (TextSymbols.split после TextSymbols.clean)."""
        known, counts = np.unique(np.asarray(list(symbols), dtype=object), return_counts=True) if len(symbols) else ([], [])
        ranked = sorted(zip(known, counts), key=lambda item: (-int(item[1]), item[0]))
        alphabet = tuple(str(symbol) for symbol, _ in ranked)
        number = {symbol: place for place, symbol in enumerate(alphabet)}
        index = np.fromiter((number[symbol] for symbol in symbols), dtype=np.int32, count=len(symbols))
        return cls(alphabet=alphabet, index=index, name=str(name))


class BookReader:
    """Книга с диска одной строкой символов: текстовый файл UTF-8 либо PDF с текстовым слоем.

    PDF читает внешняя программа pdftotext (Poppler; на Windows она идёт с Git for Windows): отдельного пакета Python
    под PDF в окружении проекта нет. Знаки вне основной плоскости Юникода (буквы формул) pdftotext на Windows пишет
    парами суррогатов — при чтении пары собираются обратно в знак.
    """

    TOOL = "pdftotext"

    @classmethod
    def tool(cls) -> str:
        """Путь к pdftotext: из PATH либо из папки Git for Windows."""
        found = shutil.which(cls.TOOL)
        if found:
            return found
        roots = [os.environ.get(name) for name in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA")]
        for root in filter(None, roots):
            for folder in ("Git", os.path.join("Programs", "Git")):
                candidate = Path(root) / folder / "mingw64" / "bin" / f"{cls.TOOL}.exe"
                if candidate.exists():
                    return str(candidate)
        raise FileNotFoundError(
            "не найдена программа pdftotext (Poppler; есть в Git for Windows): положите её в PATH либо дайте книгу "
            "текстовым файлом UTF-8"
        )

    @staticmethod
    def decode(raw: bytes) -> str:
        """Текст из байт UTF-8; пары суррогатов (так pdftotext на Windows пишет буквы формул) собираются в знаки."""
        text = raw.decode("utf-8", "surrogatepass")
        return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")

    @classmethod
    def raw(cls, path: str | Path) -> str:
        """Текст файла как есть: .pdf — через pdftotext, остальное — как текст UTF-8."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"нет файла книги: {path}")
        if path.suffix.lower() != ".pdf":
            return cls.decode(path.read_bytes())
        done = subprocess.run([cls.tool(), "-enc", "UTF-8", str(path), "-"], capture_output=True, check=False)
        if done.returncode != 0:
            raise RuntimeError(f"pdftotext не прочитал {path}: {done.stderr.decode('utf-8', 'replace').strip()[:300]}")
        return cls.decode(done.stdout)

    @classmethod
    def load(cls, path: str | Path | None = None) -> TextLine:
        """Книга одной строкой символов. path — файл книги; None — TEXT_BOOK_PATH."""
        path = Path(settings.TEXT_BOOK_PATH if path is None else path)
        raw = cls.raw(path)
        line = TextLine.of(TextSymbols.split(TextSymbols.clean(raw)), name=path.name)
        counts = np.bincount(line.index, minlength=len(line.alphabet))
        LOGGER.event(
            "stimuli.text",
            section=OUTSIDE_ARTICLE,
            data={
                "book": path.name,
                "raw_characters": len(raw),
                "symbols": line.count,
                "alphabet": len(line.alphabet),
                "lowercase": bool(settings.TEXT_LOWERCASE),
                "frequent": "".join(line.alphabet[:40]),
                "rare_symbols": int(np.count_nonzero(counts < 5)),
                "note": "книга одной строкой символов (метод автора проекта): каждый знак — символ, в том числе пробел, "
                "перевод строки и разрыв страницы; NFC; алфавит — от частых символов к редким",
            },
        )
        return line
