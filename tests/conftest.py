"""Изоляция тестов: без ключа, без записи в data/runtime репозитория."""

from __future__ import annotations

import pytest

_ENV_KEYS = (
    "GIGACHAT_API_KEY",
    "GIGACHAT_DEFAULT_MODEL",
    "GIGACHAT_CA_BUNDLE",
    "GIGACHAT_TLS_INSECURE",
    "GIGACHAT_MAX_CONCURRENCY",
    "GIGACHAT_MIN_INTERVAL_SECONDS",
    "APP_DATA_DIR",
)


@pytest.fixture(autouse=True)
def isolated_runtime(monkeypatch: pytest.MonkeyPatch, tmp_path):
    for name in _ENV_KEYS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("APP_DATA_DIR", str(tmp_path / "runtime"))
    from nlp import service
    from nlp.storage import clear_store_cache

    clear_store_cache()
    service._MODEL_CACHE.clear()
    service._METRICS_CACHE.clear()
    yield
    clear_store_cache()
    service._MODEL_CACHE.clear()
    service._METRICS_CACHE.clear()
