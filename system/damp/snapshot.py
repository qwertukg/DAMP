"""Снимок графа объектов системного слоя на диске — без pickle (вне статьи: техника хранения).

Граф (например, обученный цикл) пишется так: структура — JSON (`graph.json`), массивы — сжатые части npz без pickle
(`arrays-000.npz`, `arrays-001.npz`, …; формат 1 — один несжатый `arrays.npz`, он читается по-прежнему).
Восстанавливаются только классы пакета `damp` (по имени модуля и класса), контейнеры Python, массивы numpy и тензоры
torch, генераторы случайных чисел; любой другой объект — ошибка с путём к нему в графе. Общие ссылки и циклы
сохраняются: объект, на который ссылаются дважды, после загрузки тоже один.

Размер (формат 2, 2026-12-08: снимок кладётся в git, а хостинг не принимает файлы больше 100 МБ): каждая часть не
больше PART_BYTES несжатых байт — после сжатия она заведомо меньше 50 МБ; массив крупнее режется на куски по первой
оси. Двумерный массив, строки которого — те же, что у уже записанного, только в другом порядке (коды точек карты:
у раскладки они сгруппированы по цвету, у памяти уровня идут в порядке словаря), пишется не целиком, а ссылкой на тот
массив и порядком строк. При чтении каждый получает свой массив с теми же байтами, что были.

Объект восстанавливается без своего __init__: `cls.__new__(cls)` и его атрибуты. Поэтому снимок годится только для
того же кода, что его записал (версию и коммит сверяет тот, кто пишет снимок, — например TrainedLadder.save).
Атрибуты-кеши, которые объект строит сам по запросу (память видеокарты), пишутся пустыми — `transient`.
"""

from __future__ import annotations

import base64
import enum
import hashlib
import importlib
import json
import random
import sys
import types
import zipfile
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np

GRAPH_FILE = "graph.json"
ARRAYS_FILE = "arrays.npz"  # формат 1: один несжатый файл (читается; пишутся части)
ARRAYS_PART = "arrays-{:03d}.npz"
FORMAT = 2
READABLE = (1, 2)  # форматы графа, которые читает этот код: узлы формата 1 — подмножество формата 2


class SnapshotError(ValueError):
    """Граф нельзя записать или прочитать: в нём чужой объект, другой формат или нет файла."""


class GraphSnapshot:
    """Запись и чтение графа объектов: структура — JSON, массивы — npz (allow_pickle=False при чтении).

    transient — имена атрибутов по имени класса, которые пишутся как None (кеши, которые объект строит сам);
    rebuild — по имени класса: что вызвать над объектом после чтения, чтобы заново построить пропущенное (то, что
    строит его __init__ из уже записанного, — копии тех же данных в другом виде).
    Числовые списки и множества не короче INLINE и байты длиннее BYTES_INLINE уходят в npz, чтобы JSON не разрастался.
    """

    INLINE = 64
    BYTES_INLINE = 4096
    SAME_BYTES = 1 << 20  # массивы от 1 МБ с одинаковым содержимым пишутся один раз (копии кодов карты)
    # Несжатых байт массивов в одной части: сжатая часть не больше (deflate данные не раздувает), то есть меньше 50 МБ —
    # порога, с которого git-хостинг предупреждает о размере файла (100 МБ он не принимает вовсе).
    PART_BYTES = 46 * 2**20
    COMPRESSION = 6  # уровень deflate: коды карт сжимаются до ~60 % размера
    THREADS = 8  # части пишутся и читаются параллельно: сжатие и распаковка отпускают GIL
    PACKAGE = "damp"
    MODULES = frozenset({"torch", "numpy"})  # модули, ссылку на которые объект может держать атрибутом

    def __init__(self, transient: Mapping[str, frozenset[str] | set[str]] | None = None,
                 rebuild: Mapping[str, Callable[[object], None]] | None = None) -> None:
        self.transient = {name: frozenset(attributes) for name, attributes in (transient or {}).items()}
        self.rebuild = dict(rebuild or {})

    # ------------------------------------------------------------------ запись
    def save(self, root: object, folder: str | Path) -> dict[str, int]:
        """Записать граф с корнем root в папку folder; вернуть счёт: объектов, массивов, байт массивов."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self._ids: dict[int, int] = {}
        self._alive: list[object] = []  # всё, что запомнено по id, живо до конца записи: иначе id освободится и повторится
        self._arrays: dict[str, np.ndarray] = {}
        self._digests: dict[tuple, str] = {}
        self._row_sets: dict[tuple, tuple[str, np.ndarray]] = {}  # подпись набора строк → (ключ массива, порядок его строк)
        self._objects = 0
        limit = sys.getrecursionlimit()
        sys.setrecursionlimit(max(limit, 20000))
        try:
            graph = {"format": FORMAT, "root": self._encode(root, "root")}
        finally:
            sys.setrecursionlimit(limit)
        with open(folder / GRAPH_FILE, "w", encoding="utf-8") as stream:
            json.dump(graph, stream, ensure_ascii=False, separators=(",", ":"))
        parts = self._write_arrays(folder)
        counts = {
            "objects": self._objects,
            "arrays": len(self._arrays),
            "array_bytes": int(sum(int(array.nbytes) for array in self._arrays.values())),
            "array_parts": parts,
        }
        del self._ids, self._alive, self._arrays, self._digests, self._row_sets
        return counts

    def _write_arrays(self, folder: Path) -> int:
        """Массивы — сжатыми частями npz, в каждой не больше PART_BYTES несжатых байт; массив крупнее — кусками по
        первой оси (ключ «имя#номер»). Прежние файлы массивов в папке удаляются. Вернуть число частей."""
        for stale in list(folder.glob("arrays-*.npz")) + [folder / ARRAYS_FILE]:
            if stale.exists():
                stale.unlink()
        plan: list[list[tuple[str, np.ndarray]]] = [[]]
        room = self.PART_BYTES
        for key, array in self._arrays.items():
            pieces = [(key, array)]
            if array.nbytes > self.PART_BYTES and array.ndim >= 1 and array.shape[0] > 1:
                rows = max(1, int(self.PART_BYTES // max(1, array.nbytes // array.shape[0])))
                pieces = [(f"{key}#{number}", array[start : start + rows]) for number, start in enumerate(range(0, array.shape[0], rows))]
            for name, piece in pieces:
                if plan[-1] and piece.nbytes > room:
                    plan.append([])
                    room = self.PART_BYTES
                plan[-1].append((name, piece))
                room -= int(piece.nbytes)

        def write(number: int) -> None:
            with zipfile.ZipFile(folder / ARRAYS_PART.format(number), "w", zipfile.ZIP_DEFLATED, compresslevel=self.COMPRESSION) as part:
                for name, piece in plan[number]:
                    with part.open(name + ".npy", "w", force_zip64=True) as stream:
                        np.lib.format.write_array(stream, np.ascontiguousarray(piece), allow_pickle=False)

        with ThreadPoolExecutor(max_workers=min(self.THREADS, len(plan))) as pool:
            list(pool.map(write, range(len(plan))))
        return len(plan)

    def _array_node(self, array: np.ndarray) -> dict:
        """Узел массива numpy: {"$nd": ключ} либо, если его строки — строки уже записанного массива в другом порядке,
        {"$rows": ключ того массива, "order": ключ порядка строк}: этот массив = тот[порядок]. Так коды точек карты,
        которые держат и раскладка, и память уровня (каждая в своём порядке), лежат в снимке один раз."""
        array = np.ascontiguousarray(array)
        if array.ndim != 2 or array.nbytes < self.SAME_BYTES or array.shape[0] < 2 or array.shape[1] < 1 or array.dtype.hasobject:
            return {"$nd": self._array(array)}
        known = len(self._arrays)
        key = self._array(array)
        if key != f"a{known}":
            return {"$nd": key}  # тот же массив байт в байт уже записан: общий ключ
        rows = array.view(np.dtype((np.void, array.dtype.itemsize * array.shape[1]))).reshape(-1)
        order = np.argsort(rows, kind="stable")
        signature = (array.dtype.str, array.shape, hashlib.blake2b(memoryview(array[order]).cast("B"), digest_size=32).hexdigest())
        base = self._row_sets.get(signature)
        if base is None:
            self._row_sets[signature] = (key, order)
            return {"$nd": key}
        base_key, base_order = base
        # Отсортированные строки совпали: array[order[i]] = base[base_order[i]], то есть array = base[take].
        take = np.empty(array.shape[0], dtype=np.int64)
        take[order] = base_order
        if not np.array_equal(self._arrays[base_key][take], array):
            return {"$nd": key}  # подписи совпали, а строки нет — пишется как есть
        del self._arrays[key]  # последний добавленный: ключи остальных не сдвигаются
        self._digests = {digest: name for digest, name in self._digests.items() if name != key}
        return {"$rows": base_key, "order": self._array(take.astype(np.int32 if array.shape[0] < 2**31 else np.int64))}

    def _array(self, array: np.ndarray) -> str:
        """Ключ массива в npz. Большие одинаковые массивы (разные объекты с одним содержимым) — один ключ: при чтении
        каждый получает свою копию, как и было."""
        array = np.ascontiguousarray(array)
        digest = None
        if array.nbytes >= self.SAME_BYTES:
            import hashlib

            digest = (array.dtype.str, array.shape, hashlib.blake2b(memoryview(array).cast("B"), digest_size=32).hexdigest())
            if digest in self._digests:
                return self._digests[digest]
        key = f"a{len(self._arrays)}"
        self._arrays[key] = array
        if digest is not None:
            self._digests[digest] = key
        return key

    def _seen(self, value: object) -> "dict | None":
        number = self._ids.get(id(value))
        return None if number is None else {"$ref": number}

    def _remember(self, value: object) -> int:
        number = len(self._ids)
        self._ids[id(value)] = number
        self._alive.append(value)
        return number

    @staticmethod
    def _numbers(values: "list | tuple | set | frozenset") -> "tuple[np.ndarray, str] | None":
        """Список чисел одного типа как массив: целые в int64 либо float; иначе None (идёт в JSON)."""
        items = list(values)
        if all(type(item) is int for item in items):
            if -(2**63) <= min(items) and max(items) < 2**63:
                return np.asarray(items, dtype=np.int64), "int"
            return None
        if all(type(item) is float for item in items):
            return np.asarray(items, dtype=np.float64), "float"
        return None

    def _encode(self, value: object, path: str) -> object:  # noqa: C901, PLR0911, PLR0912 — разбор по типам
        if value is None or isinstance(value, (bool, str)):
            return value
        if isinstance(value, np.generic):
            if value.dtype == object:
                raise SnapshotError(f"{path}: скаляр numpy с типом object")
            return {"$np": value.dtype.str, "v": value.item()}
        if isinstance(value, enum.Enum):
            return {"$enum": self._class_name(type(value), path), "name": value.name}
        if type(value) is int or type(value) is float:
            return value
        seen = self._seen(value)
        if seen is not None:
            return seen
        if isinstance(value, np.ndarray):
            if value.dtype == object:
                raise SnapshotError(f"{path}: массив numpy с типом object")
            return {**self._array_node(value), "$id": self._remember(value)}
        if isinstance(value, (bytes, bytearray)):
            kind = "bytearray" if isinstance(value, bytearray) else "bytes"
            node: dict = {"$bytes": kind}
            if isinstance(value, bytearray):
                node["$id"] = self._remember(value)
            if len(value) > self.BYTES_INLINE:
                node["key"] = self._array(np.frombuffer(bytes(value), dtype=np.uint8))
            else:
                node["b64"] = base64.b64encode(bytes(value)).decode("ascii")
            return node
        if isinstance(value, (list, tuple, set, frozenset)):
            kind = {list: "list", tuple: "tuple", set: "set", frozenset: "fset"}.get(type(value))
            if kind is None:
                raise SnapshotError(f"{path}: контейнер {type(value).__module__}.{type(value).__qualname__}")
            node = {}
            if kind in ("list", "set"):
                node["$id"] = self._remember(value)
            if len(value) >= self.INLINE:
                numbers = self._numbers(value)
                if numbers is not None:
                    node.update({"$nums": self._array(numbers[0]), "kind": kind, "type": numbers[1]})
                    return node
            items = list(value)
            if kind in ("set", "fset"):
                items = sorted(items, key=repr)  # порядок в файле не важен; repr — чтобы запись была повторяемой
            node["$" + kind] = [self._encode(item, f"{path}[{index}]") for index, item in enumerate(items)]
            return node
        if isinstance(value, dict):
            if type(value) is not dict:
                raise SnapshotError(f"{path}: словарь {type(value).__module__}.{type(value).__qualname__}")
            number = self._remember(value)
            return {
                "$dict": [[self._encode(key, f"{path}<key>"), self._encode(item, f"{path}[{key!r}]")] for key, item in value.items()],
                "$id": number,
            }
        if isinstance(value, types.ModuleType):
            if value.__name__ not in self.MODULES:
                raise SnapshotError(f"{path}: ссылка на модуль {value.__name__}")
            return {"$module": value.__name__}
        if isinstance(value, random.Random):
            number = self._remember(value)
            version, internal, gauss = value.getstate()
            return {"$random": [version, list(internal), gauss], "$id": number}
        if isinstance(value, np.random.Generator):
            number = self._remember(value)
            return {"$npgen": self._encode(value.bit_generator.state, f"{path}.state"), "$id": number}
        if isinstance(value, np.random.RandomState):
            number = self._remember(value)
            return {"$rstate": self._encode(value.get_state(legacy=False), f"{path}.state"), "$id": number}
        torch = sys.modules.get("torch")
        if torch is not None:
            if isinstance(value, torch.Tensor):
                number = self._remember(value)
                data = value.detach().cpu()
                if data.dtype == torch.bfloat16:
                    raise SnapshotError(f"{path}: тензор bfloat16")
                return {"$tensor": self._array(data.numpy()), "device": str(value.device), "$id": number}
            if isinstance(value, torch.device):
                return {"$device": str(value)}
        if isinstance(value, (type, types.FunctionType, types.MethodType, types.BuiltinFunctionType)):
            raise SnapshotError(f"{path}: ссылка на код ({value!r}) — такой объект не пишется")
        return self._object(value, path)

    def _class_name(self, cls: type, path: str) -> str:
        module = cls.__module__
        if module != self.PACKAGE and not module.startswith(self.PACKAGE + "."):
            raise SnapshotError(f"{path}: объект {module}.{cls.__qualname__} — не из пакета {self.PACKAGE}")
        if "<locals>" in cls.__qualname__:
            raise SnapshotError(f"{path}: класс {cls.__qualname__} объявлен внутри функции")
        return f"{module}:{cls.__qualname__}"

    def _object(self, value: object, path: str) -> dict:
        cls = type(value)
        name = self._class_name(cls, path)
        number = self._remember(value)
        self._objects += 1
        skip = frozenset().union(*(self.transient.get(klass.__name__, frozenset()) for klass in cls.__mro__))
        node: dict = {"$obj": name, "$id": number}
        state = getattr(value, "__dict__", None)
        if state is not None:
            if not isinstance(state, dict):
                raise SnapshotError(f"{path}: у {name} __dict__ не словарь")
            node["dict"] = {key: (None if key in skip else self._encode(item, f"{path}.{key}")) for key, item in state.items()}
        slots = [slot for klass in cls.__mro__ for slot in getattr(klass, "__slots__", ()) if slot not in ("__dict__", "__weakref__")]
        if slots:
            node["slots"] = {
                slot: (None if slot in skip else self._encode(getattr(value, slot), f"{path}.{slot}"))
                for slot in slots if hasattr(value, slot)
            }
        if state is None and not slots:
            raise SnapshotError(f"{path}: у {name} нет состояния для записи")
        return node

    # ------------------------------------------------------------------ чтение
    def load(self, folder: str | Path, *, device: str | None = None) -> object:
        """Прочитать граф из папки folder. device — куда класть тензоры: None — туда, где они были (без видеокарты — на
        процессор)."""
        folder = Path(folder)
        graph_path = folder / GRAPH_FILE
        parts = sorted(folder.glob("arrays-*.npz")) or ([folder / ARRAYS_FILE] if (folder / ARRAYS_FILE).exists() else [])
        if not graph_path.exists() or not parts:
            raise SnapshotError(f"{folder}: нет {GRAPH_FILE} или файлов массивов ({ARRAYS_PART.format(0)}…, {ARRAYS_FILE})")
        with open(graph_path, encoding="utf-8") as stream:
            graph = json.load(stream)
        if graph.get("format") not in READABLE:
            raise SnapshotError(f"{folder}: формат снимка {graph.get('format')}, этот код читает {', '.join(map(str, READABLE))}")
        self._device = device
        self._made: dict[int, object] = {}
        limit = sys.getrecursionlimit()
        sys.setrecursionlimit(max(limit, 20000))
        try:
            self._npz = self._read_arrays(parts)
            self._given: set[str] = set()
            root = self._decode(graph["root"])
        finally:
            sys.setrecursionlimit(limit)
            self._npz = None
        del self._made, self._given
        return root

    def _read_arrays(self, parts: "list[Path]") -> "dict[str, np.ndarray]":
        """Все массивы снимка: части читаются параллельно; куски «имя#номер» склеиваются обратно в массив."""
        def read(path: Path) -> "dict[str, np.ndarray]":
            with np.load(path, allow_pickle=False) as arrays:
                return {name: arrays[name] for name in arrays.files}

        with ThreadPoolExecutor(max_workers=min(self.THREADS, len(parts))) as pool:
            loaded = list(pool.map(read, parts))
        found: dict[str, np.ndarray] = {}
        pieces: dict[str, dict[int, np.ndarray]] = {}
        for part in loaded:
            for name, array in part.items():
                key, mark, number = name.partition("#")
                if mark:
                    pieces.setdefault(key, {})[int(number)] = array
                else:
                    found[name] = array
        for key, numbered in pieces.items():
            found[key] = np.concatenate([numbered[number] for number in sorted(numbered)])
        return found

    def _taken(self, key: str) -> np.ndarray:
        """Массив снимка по ключу — свой у каждого, кто его берёт: первому — сам прочитанный, следующим — копии."""
        array = self._npz[key]
        if key in self._given:
            return np.array(array)
        self._given.add(key)
        return array

    def _keep(self, node: dict, value: object) -> object:
        if "$id" in node:
            self._made[int(node["$id"])] = value
        return value

    def _tensor_device(self, saved: str) -> str:
        import torch

        wanted = self._device or saved
        if wanted.startswith("cuda") and not torch.cuda.is_available():
            return "cpu"
        return wanted

    def _decode(self, node: object) -> object:  # noqa: C901, PLR0911, PLR0912 — разбор по видам узлов
        # Простые значения (числа, строки, None) в списках, кортежах и словарях — большинство узлов графа: они берутся
        # как есть, без вызова разбора на каждое (чтение снимка в 35 тыс. объектов: 4 с → 2.4 с, замер 2026-12-08).
        if not isinstance(node, dict):
            return node
        decode = self._decode
        if "$ref" in node:
            return self._made[int(node["$ref"])]
        if "$np" in node:
            return np.dtype(node["$np"]).type(node["v"])
        if "$nd" in node:
            return self._keep(node, self._taken(node["$nd"]))
        if "$rows" in node:
            # Те же строки, что у другого массива снимка, в своём порядке: новый массив, тот не тратится.
            return self._keep(node, np.ascontiguousarray(self._npz[node["$rows"]][self._npz[node["order"]]]))
        if "$nums" in node:
            values = self._npz[node["$nums"]].tolist()
            built = {"list": list, "tuple": tuple, "set": set, "fset": frozenset}[node["kind"]](values)
            return self._keep(node, built)
        if "$bytes" in node:
            raw = bytes(np.asarray(self._npz[node["key"]], dtype=np.uint8)) if "key" in node else base64.b64decode(node["b64"])
            return self._keep(node, bytearray(raw) if node["$bytes"] == "bytearray" else raw)
        if "$list" in node:
            built: list = []
            self._keep(node, built)
            built.extend([item if item.__class__ is not dict else decode(item) for item in node["$list"]])
            return built
        if "$tuple" in node:
            return tuple([item if item.__class__ is not dict else decode(item) for item in node["$tuple"]])
        if "$set" in node:
            return self._keep(node, {item if item.__class__ is not dict else decode(item) for item in node["$set"]})
        if "$fset" in node:
            return frozenset([item if item.__class__ is not dict else decode(item) for item in node["$fset"]])
        if "$dict" in node:
            built_dict: dict = {}
            self._keep(node, built_dict)
            for key, item in node["$dict"]:
                built_dict[key if key.__class__ is not dict else decode(key)] = item if item.__class__ is not dict else decode(item)
            return built_dict
        if "$module" in node:
            if node["$module"] not in self.MODULES:
                raise SnapshotError(f"модуль {node['$module']} не из разрешённых")
            return importlib.import_module(node["$module"])
        if "$random" in node:
            version, internal, gauss = node["$random"]
            generator = random.Random()
            generator.setstate((version, tuple(internal), gauss))
            return self._keep(node, generator)
        if "$npgen" in node:
            state = self._decode(node["$npgen"])
            bit = getattr(np.random, str(state["bit_generator"]))()
            bit.state = state
            return self._keep(node, np.random.Generator(bit))
        if "$rstate" in node:
            legacy = np.random.RandomState()
            legacy.set_state(self._decode(node["$rstate"]))
            return self._keep(node, legacy)
        if "$tensor" in node:
            import torch

            tensor = torch.from_numpy(np.array(self._npz[node["$tensor"]])).to(self._tensor_device(node["device"]))
            return self._keep(node, tensor)
        if "$device" in node:
            import torch

            return torch.device(self._tensor_device(node["$device"]))
        if "$enum" in node:
            return self._class(node["$enum"])[node["name"]]
        if "$obj" in node:
            cls = self._class(node["$obj"])
            value = cls.__new__(cls)
            self._keep(node, value)
            if "dict" in node:
                value.__dict__.update({key: item if item.__class__ is not dict else decode(item)
                                       for key, item in node["dict"].items()})
            for slot, item in node.get("slots", {}).items():
                object.__setattr__(value, slot, item if item.__class__ is not dict else decode(item))
            for klass in cls.__mro__:
                if klass.__name__ in self.rebuild:
                    self.rebuild[klass.__name__](value)
                    break
            return value
        raise SnapshotError(f"неизвестный узел снимка: {sorted(node)[:4]}")

    def _class(self, name: str) -> type:
        module, _, qualname = name.partition(":")
        if module != self.PACKAGE and not module.startswith(self.PACKAGE + "."):
            raise SnapshotError(f"класс {name} не из пакета {self.PACKAGE}")
        found: object = importlib.import_module(module)
        for part in qualname.split("."):
            found = getattr(found, part)
        if not isinstance(found, type):
            raise SnapshotError(f"{name} — не класс")
        return found
