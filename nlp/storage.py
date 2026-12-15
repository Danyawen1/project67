"""Раздельное хранение открытого корпуса, синтетики, отказов и расчётов.

Открытые тексты читаются из неизменяемого seed. Новые записи и синтетика
лежат в каталоге данных приложения и не смешиваются.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from nlp.textutil import fingerprint

SEED_DIR = Path(__file__).resolve().parent.parent / "data" / "seed"

_CACHE: dict[str, "Store"] = {}


def _read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


class Store:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.open_extra_path = root / "open_extra.json"
        self.synthetic_path = root / "synthetic.json"
        self.rejections_path = root / "rejections.json"
        self.results_path = root / "results.json"
        self.audit_path = root / "audit.json"
        self._open_seed = _load_seed("open_train.json") + _load_seed("open_control.json")
        self.open_extra: list[dict[str, Any]] = list(_read_json(self.open_extra_path, []))
        self.synthetic: list[dict[str, Any]] = list(_read_json(self.synthetic_path, []))
        self.rejections: list[dict[str, Any]] = list(_read_json(self.rejections_path, []))
        self.results: list[dict[str, Any]] = list(_read_json(self.results_path, []))
        self.audit: list[dict[str, Any]] = list(_read_json(self.audit_path, []))
        self.revision = 0
        self.data_revision = 0

    def open_rows(self) -> list[dict[str, Any]]:
        return [*self._open_seed, *self.open_extra]

    def train_rows(self) -> list[dict[str, Any]]:
        return [row for row in self.open_rows() if row.get("split") == "train"]

    def control_rows(self) -> list[dict[str, Any]]:
        return [row for row in self.open_rows() if row.get("split") == "control"]

    def known_fingerprints(self) -> dict[str, str]:
        found: dict[str, str] = {}
        for row in self.open_rows():
            found[fingerprint(row["text"])] = "open"
        for row in self.synthetic:
            found[fingerprint(row["text"])] = "synthetic"
        return found

    def _save(self, path: Path, rows: list[dict[str, Any]]) -> None:
        self.revision += 1
        _write_json(path, rows)

    def add_open(self, row: dict[str, Any]) -> None:
        self.open_extra.append(row)
        self.data_revision += 1
        self._save(self.open_extra_path, self.open_extra)

    def add_synthetic(self, row: dict[str, Any]) -> None:
        self.extend_synthetic([row])

    def extend_synthetic(self, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        self.synthetic.extend(rows)
        self.data_revision += 1
        self._save(self.synthetic_path, self.synthetic)

    def add_rejection(self, row: dict[str, Any]) -> None:
        self.rejections.append(row)
        self._save(self.rejections_path, self.rejections)

    def add_result(self, row: dict[str, Any]) -> None:
        self.results.append(row)
        self._save(self.results_path, self.results)

    def add_audit(self, row: dict[str, Any]) -> None:
        # Журнал не читается как ответ клиенту: это проверочный след, не кэш расчёта.
        self.audit.append(row)
        self._save(self.audit_path, self.audit)

    def replace_synthetic(self, rows: list[dict[str, Any]]) -> None:
        self.synthetic = list(rows)
        self.data_revision += 1
        self._save(self.synthetic_path, self.synthetic)


def _load_seed(name: str) -> list[dict[str, Any]]:
    payload = _read_json(SEED_DIR / name, [])
    if not isinstance(payload, list):
        raise RuntimeError(f"seed {name} должен быть списком")
    return payload


def get_store(data_dir: str) -> Store:
    path = str(Path(data_dir).resolve())
    store = _CACHE.get(path)
    if store is None:
        store = Store(Path(path))
        _CACHE[path] = store
    return store


def clear_store_cache() -> None:
    _CACHE.clear()
