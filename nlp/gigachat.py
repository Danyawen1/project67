"""Исходящий вызов GigaChat. Ключ только из окружения, в журнал не пишется."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx
from fastapi import HTTPException

from config import GIGACHAT_CHAT_COMPLETIONS_URL, REQUEST_TIMEOUT_SECONDS, get_settings

_SEMAPHORE: asyncio.Semaphore | None = None
_SEMAPHORE_SIZE = 0
_SEMAPHORE_LOOP: int | None = None
_LAST_CALL = 0.0
_INTERVAL_LOCK: asyncio.Lock | None = None
_INTERVAL_LOOP: int | None = None


def _semaphore() -> asyncio.Semaphore:
    global _SEMAPHORE, _SEMAPHORE_SIZE, _SEMAPHORE_LOOP
    loop_id = id(asyncio.get_running_loop())
    size = max(1, int(get_settings().gigachat_max_concurrency))
    if _SEMAPHORE is None or _SEMAPHORE_LOOP != loop_id or _SEMAPHORE_SIZE != size:
        _SEMAPHORE = asyncio.Semaphore(size)
        _SEMAPHORE_SIZE = size
        _SEMAPHORE_LOOP = loop_id
    return _SEMAPHORE


def _interval_lock() -> asyncio.Lock:
    global _INTERVAL_LOCK, _INTERVAL_LOOP
    loop_id = id(asyncio.get_running_loop())
    if _INTERVAL_LOCK is None or _INTERVAL_LOOP != loop_id:
        _INTERVAL_LOCK = asyncio.Lock()
        _INTERVAL_LOOP = loop_id
    return _INTERVAL_LOCK


async def _pace() -> None:
    global _LAST_CALL
    interval = float(get_settings().gigachat_min_interval_seconds)
    if interval <= 0:
        return
    async with _interval_lock():
        wait = interval - (time.monotonic() - _LAST_CALL)
        if wait > 0:
            await asyncio.sleep(wait)
        _LAST_CALL = time.monotonic()


async def post_chat(payload: dict[str, Any]) -> httpx.Response:
    settings = get_settings()
    api_key = settings.api_key()
    if not api_key:
        raise HTTPException(status_code=500, detail="GIGACHAT_API_KEY не задан")
    await _pace()
    async with _semaphore():
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(REQUEST_TIMEOUT_SECONDS),
                verify=settings.tls_verify(),
                follow_redirects=False,
            ) as client:
                return await client.post(
                    GIGACHAT_CHAT_COMPLETIONS_URL,
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                )
        except httpx.TimeoutException as exc:
            raise HTTPException(
                status_code=500,
                detail="Превышено время ожидания ответа GigaChat",
            ) from exc
        except httpx.RequestError as exc:
            raise HTTPException(
                status_code=500,
                detail="Не удалось выполнить запрос к GigaChat",
            ) from exc


def extract_reply(payload: object) -> str:
    if not isinstance(payload, dict):
        raise HTTPException(status_code=500, detail="В ответе GigaChat нет текста ответа")
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise HTTPException(status_code=500, detail="В ответе GigaChat нет текста ответа")
    message = choices[0].get("message")
    if not isinstance(message, dict) or "content" not in message:
        raise HTTPException(status_code=500, detail="В ответе GigaChat нет текста ответа")
    content = message.get("content")
    if not isinstance(content, str):
        raise HTTPException(status_code=500, detail="В ответе GigaChat нет текста ответа")
    return content


def audit_view(payload: dict[str, Any], status_code: int, body: str, *, ok: bool) -> dict[str, Any]:
    """Проверочный вход и результат без секретов. Это журнал, не кэш ответа."""
    return {
        "ok": ok,
        "status_code": status_code,
        "model": payload.get("model"),
        "messages": payload.get("messages"),
        "body_excerpt": body[:2000],
    }
