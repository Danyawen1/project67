"""HTTP API: анализ обращений и прокси POST /ask к GigaChat."""

from collections.abc import Mapping
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, model_validator

from api import router
from config import get_settings
from nlp.gigachat import extract_reply, post_chat

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="67 TEAM — анализ обращений",
    description=(
        "Семантический анализ небанковских текстов: тема, тональность, "
        "интенсивность и критичность. POST /ask по-прежнему отправляет один "
        "промпт в GigaChat."
    ),
)
app.include_router(router)


class AskRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "prompt": "Назови столицу Франции одним словом.",
                    "model": "GigaChat-4-37B-A4B",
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


def _upstream_media_type(headers: Mapping[str, str]) -> str:
    content_type = headers.get("content-type", "").strip()
    return content_type or "text/plain"


@app.post("/ask", response_model=AskResponse)
async def ask(body: AskRequest) -> AskResponse | Response:
    settings = get_settings()
    model = settings.gigachat_default_model if body.model is None else body.model
    upstream = await post_chat(
        {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": body.prompt,
                }
            ],
        }
    )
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
    except ValueError as exc:
        raise HTTPException(status_code=500, detail="В ответе GigaChat нет текста ответа") from exc
    return AskResponse(reply=extract_reply(payload))


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
