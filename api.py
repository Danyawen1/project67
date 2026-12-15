"""HTTP-слой НЛП-анализа. Ключ GigaChat наружу не отдаётся."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field

from config import get_settings
from nlp.examples import EXAMPLES
from nlp.service import (
    analyze_gigachat,
    analyze_local,
    analyze_many,
    build_report,
    compute_metrics,
    current_store,
    export_table,
    generate_gigachat,
    generate_template,
    import_items,
    passport,
    sample_rows,
)
from nlp.taxonomy import CRITICALITIES, SENTIMENTS, TARGETS, TOPICS

router = APIRouter()

MethodName = Literal["rules", "baseline", "gigachat"]


class AnalyzeIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1)
    method: MethodName = "rules"


class BatchIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    texts: list[str] | None = None
    split: Literal["train", "control"] | None = None
    limit: int = Field(default=20, ge=1, le=100)
    method: MethodName = "rules"


class ImportItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str
    source: Literal["open", "synthetic"]
    license: str
    origin: str
    obtained_at: str
    source_name: str | None = None
    topic: str | None = None
    sentiment: str | None = None
    criticality: str | None = None
    intensity: float | None = None
    template_id: str | None = None
    split: Literal["train", "control"] | None = None
    prompt: str | None = None
    model: str | None = None
    parameters: dict[str, Any] | None = None


class ImportIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    items: list[ImportItem] = Field(min_length=1, max_length=200)


class GenerateIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    topic: str
    sentiment: str
    criticality: str
    count: int = Field(default=3, ge=1, le=10)
    method: Literal["template", "gigachat"] = "template"


def _check_labels(topic: str, sentiment: str, criticality: str) -> None:
    if topic not in TOPICS or sentiment not in SENTIMENTS or criticality not in CRITICALITIES:
        raise HTTPException(status_code=422, detail="Метки вне рубрики")


@router.get("/api/taxonomy")
def get_taxonomy() -> dict[str, Any]:
    return {
        "topics": [{"id": key, "label": value} for key, value in TOPICS.items()],
        "sentiments": [{"id": key, "label": value} for key, value in SENTIMENTS.items()],
        "criticalities": [{"id": key, "label": value} for key, value in CRITICALITIES.items()],
        "targets": TARGETS,
        "default_model": get_settings().gigachat_default_model,
    }


@router.get("/api/examples")
def get_examples() -> dict[str, Any]:
    return {"items": EXAMPLES}


@router.get("/api/corpus/passport")
def get_passport() -> dict[str, Any]:
    return passport(current_store())


@router.get("/api/corpus/sample")
def get_sample(split: Literal["train", "control"] = "control", limit: int = 20) -> dict[str, Any]:
    if not 1 <= limit <= 100:
        raise HTTPException(status_code=422, detail="limit от 1 до 100")
    return sample_rows(current_store(), split, limit)


@router.post("/api/corpus/import")
def post_import(body: ImportIn) -> dict[str, Any]:
    return import_items(current_store(), [item.model_dump() for item in body.items])


@router.post("/api/analyze")
async def post_analyze(body: AnalyzeIn) -> dict[str, Any]:
    store = current_store()
    if body.method == "gigachat":
        return await analyze_gigachat(store, body.text)
    return analyze_local(store, body.text, body.method)


@router.post("/api/analyze/batch")
async def post_batch(body: BatchIn) -> dict[str, Any]:
    if body.texts is not None and len(body.texts) == 0:
        raise HTTPException(status_code=422, detail="Пустой пакет")
    if body.texts is None and body.split is None:
        raise HTTPException(status_code=422, detail="Нужны texts или split")
    if body.texts is not None and len(body.texts) > 100:
        raise HTTPException(status_code=422, detail="В пакете не больше 100 текстов")
    return await analyze_many(
        current_store(),
        texts=body.texts,
        split=body.split,
        limit=body.limit,
        method=body.method,
    )


@router.post("/api/generate")
async def post_generate(body: GenerateIn) -> dict[str, Any]:
    _check_labels(body.topic, body.sentiment, body.criticality)
    store = current_store()
    if body.method == "template":
        return generate_template(store, body.topic, body.sentiment, body.criticality, body.count)
    return await generate_gigachat(store, body.topic, body.sentiment, body.criticality, body.count)


@router.post("/api/generate/grid")
def post_grid() -> dict[str, Any]:
    card = passport(current_store())
    return {"synthetic": card["synthetic"], "overlap_open_synthetic": card["overlap_open_synthetic"]}


@router.get("/api/metrics")
def get_metrics() -> dict[str, Any]:
    return compute_metrics(current_store())


@router.get("/api/report")
def get_report() -> dict[str, Any]:
    return build_report(current_store())


@router.get("/api/export")
def get_export(
    kind: Literal["open", "synthetic", "results", "rejections"],
    export_format: Literal["csv", "json"] = Query(alias="format"),
) -> Response:
    body, media, filename = export_table(current_store(), kind, export_format)
    return Response(
        content=body,
        media_type=media,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
