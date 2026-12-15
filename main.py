"""HTTP API: один запрос пользователя → один вызов GigaChat chat completions."""

from collections.abc import Mapping

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, model_validator

from config import GIGACHAT_CHAT_COMPLETIONS_URL, REQUEST_TIMEOUT_SECONDS, get_settings

app = FastAPI(
    title="GigaChat AI Studio",
    description="Принимает текстовый запрос и возвращает ответ модели GigaChat.",
)


class AskRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "prompt": "Назови столицу Франции одним словом.",
                    "model": "GigaChat",
                }
            ]
        },
    )

    prompt: str
    model: str | None = None

    @model_validator(mode="before")
    @classmethod
    def reject_null_model(cls, data: object) -> object:
        if isinstance(data, dict) and "model" in data and data["model"] is None:
            raise ValueError("model must be a string")
        return data


class AskResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={"examples": [{"reply": "Париж"}]},
    )

    reply: str


def _extract_reply(payload: object) -> str:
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


def _upstream_media_type(headers: Mapping[str, str]) -> str:
    content_type = headers.get("content-type", "").strip()
    return content_type or "text/plain"


@app.post("/ask", response_model=AskResponse)
async def ask(body: AskRequest) -> AskResponse | Response:
    settings = get_settings()
    api_key = settings.api_key()
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="GIGACHAT_API_KEY не задан",
        )

    model = settings.gigachat_default_model if body.model is None else body.model
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(REQUEST_TIMEOUT_SECONDS),
            verify=settings.tls_verify(),
            follow_redirects=False,
        ) as client:
            upstream = await client.post(
                GIGACHAT_CHAT_COMPLETIONS_URL,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "messages": [
                        {
                            "role": "user",
                            "content": body.prompt,
                        }
                    ],
                },
            )
    except httpx.TimeoutException:
        raise HTTPException(status_code=500, detail="Превышено время ожидания ответа GigaChat")
    except httpx.RequestError:
        raise HTTPException(status_code=500, detail="Не удалось выполнить запрос к GigaChat")

    if 400 <= upstream.status_code <= 599:
        return Response(
            content=upstream.content,
            status_code=upstream.status_code,
            media_type=_upstream_media_type(upstream.headers),
        )

    if not 200 <= upstream.status_code <= 299:
        raise HTTPException(status_code=500, detail="Неожиданный ответ GigaChat")

    try:
        payload = upstream.json()
    except ValueError:
        raise HTTPException(status_code=500, detail="В ответе GigaChat нет текста ответа")

    return AskResponse(reply=_extract_reply(payload))
