"""Сценарии приложения: проверка, анализ, пакет, генерация, паспорт, метрики, экспорт."""

from __future__ import annotations

import csv
import io
import json
import re
import uuid
from collections import Counter
from datetime import datetime, timezone
from typing import Any

from fastapi import HTTPException

from config import get_settings
from nlp.analyze import analyze_rules
from nlp.baseline import BaselineModel, train_baseline
from nlp.examples import EXAMPLES
from nlp.generate import ensure_synthetic_grid, gigachat_prompt
from nlp.gigachat import audit_view, extract_reply, post_chat
from nlp.methodology import METHODOLOGY
from nlp.metrics import score_predictions, target_view
from nlp.preprocess import redact, rejection_record, screen_text, validate_labels
from nlp.storage import Store, get_store
from nlp.taxonomy import (
    CRITICALITIES,
    OPEN_LICENSE,
    OPEN_OBTAINED_AT,
    OPEN_ORIGIN,
    OPEN_SOURCE_NAME,
    RULES_MODEL,
    SENTIMENTS,
    TARGETS,
    TEMPLATE_MODEL,
    TOPICS,
)
from nlp.textutil import fingerprint

_MODEL_CACHE: dict[tuple[str, str, int], BaselineModel] = {}
_METRICS_CACHE: dict[tuple[str, int], dict[str, Any]] = {}

_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_JSON_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

ANALYSIS_SYSTEM = (
    "Ты аналитик качества небанковских текстовых обращений. "
    "Верни только JSON без пояснений вокруг: "
    '{"topic":"delivery|quality|refund|support|payment|account|staff|availability",'
    '"sentiment":"negative|neutral|positive","intensity":0.0,'
    '"criticality":"low|medium|high|escalation","marker":"краткий маркер факта"}. '
    "Тема, тональность и критичность независимы. "
    "Критичность определяй фактами, ущербом и сроками, а не силой эмоций. "
    "Интенсивность — сила эмоции от 0 до 1. "
    "Не повторяй персональные данные. Не выдумывай банковские счета."
)


def current_store() -> Store:
    return get_store(get_settings().app_data_dir)


def _stamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _public_prediction(text: str, method: str, predicted: dict[str, Any], *, model: str) -> dict[str, Any]:
    fact = analyze_rules(text)
    criticality = predicted["criticality"]
    topic = predicted["topic"]
    sentiment = predicted["sentiment"]
    return {
        "status": "ok",
        "reasons": [],
        "cached": False,
        "method": method,
        "model": model,
        "text": text,
        "topic": topic,
        "topic_label": TOPICS[topic],
        "sentiment": sentiment,
        "sentiment_label": SENTIMENTS[sentiment],
        "intensity": float(predicted["intensity"]),
        "criticality": criticality,
        "criticality_label": CRITICALITIES[criticality],
        "marker": predicted["marker"],
        "fact_criticality": fact["criticality"],
        "fact_criticality_label": CRITICALITIES[fact["criticality"]],
        "fact_marker": fact["marker"],
    }


def _rejected(text: str, reasons: list[str], method: str) -> dict[str, Any]:
    return {
        "status": "rejected",
        "reasons": reasons,
        "cached": False,
        "method": method,
        "model": None,
        "text": redact(text),
        "topic": None,
        "topic_label": None,
        "sentiment": None,
        "sentiment_label": None,
        "intensity": None,
        "criticality": None,
        "criticality_label": None,
        "marker": None,
        "fact_criticality": None,
        "fact_criticality_label": None,
        "fact_marker": None,
    }


def _open_baseline(store: Store) -> BaselineModel:
    key = (str(store.root), "open", store.data_revision)
    model = _MODEL_CACHE.get(key)
    if model is None:
        model = train_baseline(store.train_rows())
        _MODEL_CACHE[key] = model
    return model


def _predict_local(store: Store, text: str, method: str) -> dict[str, Any]:
    if method == "rules":
        predicted = analyze_rules(text)
        return _public_prediction(text, method, predicted, model=RULES_MODEL)
    if method == "baseline":
        model = _open_baseline(store)
        if not model.ready:
            raise HTTPException(status_code=500, detail="Недостаточно обучающих текстов для базовой линии")
        predicted = model.predict(text)
        return _public_prediction(text, method, predicted, model=predicted["model"])
    raise HTTPException(status_code=422, detail="Неизвестный метод анализа")


def analyze_local(store: Store, text: str, method: str) -> dict[str, Any]:
    reasons = screen_text(text)
    if reasons:
        store.add_rejection(rejection_record(text, reasons))
        return _rejected(text, reasons, method)
    result = _predict_local(store, text, method)
    result["created_at"] = _stamp()
    store.add_result(result)
    return result


def parse_model_analysis(content: str) -> dict[str, Any]:
    raw = _JSON_FENCE.sub("", content.strip())
    start = raw.find("{")
    end = raw.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no json")
    data = json.loads(raw[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("not an object")
    topic = data.get("topic")
    sentiment = data.get("sentiment")
    criticality = data.get("criticality")
    marker = data.get("marker")
    if topic not in TOPICS or sentiment not in SENTIMENTS or criticality not in CRITICALITIES:
        raise ValueError("label outside rubric")
    if not isinstance(marker, str) or not marker.strip():
        raise ValueError("empty marker")
    try:
        intensity = float(data.get("intensity"))
    except (TypeError, ValueError) as exc:
        raise ValueError("bad intensity") from exc
    if not 0.0 <= intensity <= 1.0:
        raise ValueError("intensity out of range")
    return {
        "topic": topic,
        "sentiment": sentiment,
        "criticality": criticality,
        "intensity": round(intensity, 2),
        "marker": marker.strip(),
    }


async def analyze_gigachat(store: Store, text: str) -> dict[str, Any]:
    reasons = screen_text(text)
    if reasons:
        store.add_rejection(rejection_record(text, reasons))
        return _rejected(text, reasons, "gigachat")
    settings = get_settings()
    payload = {
        "model": settings.gigachat_default_model,
        "messages": [
            {"role": "system", "content": ANALYSIS_SYSTEM},
            {"role": "user", "content": text},
        ],
    }
    try:
        upstream = await post_chat(payload)
    except HTTPException as exc:
        store.add_audit(
            {
                "kind": "analyze",
                "created_at": _stamp(),
                "ok": False,
                "detail": str(exc.detail),
                "model": payload["model"],
                "messages": payload["messages"],
            }
        )
        raise
    body = upstream.content.decode("utf-8", errors="replace")
    if not 200 <= upstream.status_code <= 299:
        store.add_audit(
            {
                "kind": "analyze",
                "created_at": _stamp(),
                **audit_view(payload, upstream.status_code, body, ok=False),
            }
        )
        raise HTTPException(status_code=upstream.status_code, detail="GigaChat не выполнил анализ")
    try:
        content = extract_reply(upstream.json())
        parsed = parse_model_analysis(content)
    except (HTTPException, ValueError, json.JSONDecodeError) as exc:
        store.add_audit(
            {
                "kind": "analyze",
                "created_at": _stamp(),
                **audit_view(payload, upstream.status_code, body, ok=False),
            }
        )
        if isinstance(exc, HTTPException):
            raise
        raise HTTPException(status_code=500, detail="В ответе GigaChat нет разбора по рубрике") from exc
    store.add_audit(
        {
            "kind": "analyze",
            "created_at": _stamp(),
            **audit_view(payload, upstream.status_code, body, ok=True),
        }
    )
    result = _public_prediction(text, "gigachat", parsed, model=settings.gigachat_default_model)
    result["created_at"] = _stamp()
    store.add_result(result)
    return result


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    accepted = [item for item in results if item.get("status") == "ok"]
    distribution: Counter[str] = Counter(item["topic"] for item in accepted)
    critical: Counter[str] = Counter(
        item["topic"] for item in accepted if item.get("criticality") in {"high", "escalation"}
    )
    mean = 0.0
    if accepted:
        mean = round(sum(float(item["intensity"]) for item in accepted) / len(accepted), 4)
    return {
        "count": len(results),
        "accepted": len(accepted),
        "rejected": sum(1 for item in results if item.get("status") == "rejected"),
        "errors": sum(1 for item in results if item.get("status") == "error"),
        "results": results,
        "topic_distribution": [
            {"topic": topic, "label": TOPICS[topic], "count": count}
            for topic, count in distribution.most_common()
        ],
        "mean_intensity": mean,
        "top_critical_topics": [
            {"topic": topic, "label": TOPICS[topic], "count": count} for topic, count in critical.most_common(3)
        ],
    }


async def analyze_many(
    store: Store,
    *,
    texts: list[str] | None,
    split: str | None,
    limit: int,
    method: str,
) -> dict[str, Any]:
    if texts is None:
        source_rows = store.control_rows() if split == "control" else store.train_rows()
        chosen = source_rows[:limit]
        texts = [row["text"] for row in chosen]
    if len(texts) > 100:
        raise HTTPException(status_code=422, detail="В пакете не больше 100 текстов")
    results: list[dict[str, Any]] = []
    for text in texts:
        if method == "gigachat":
            try:
                results.append(await analyze_gigachat(store, text))
            except HTTPException as exc:
                results.append(
                    {
                        "status": "error",
                        "reasons": [str(exc.detail)],
                        "cached": False,
                        "method": "gigachat",
                        "model": None,
                        "text": redact(text),
                        "topic": None,
                        "topic_label": None,
                        "sentiment": None,
                        "sentiment_label": None,
                        "intensity": None,
                        "criticality": None,
                        "criticality_label": None,
                        "marker": None,
                    }
                )
        else:
            results.append(analyze_local(store, text, method))
    return summarize(results)


def _known(store: Store) -> dict[str, str]:
    return store.known_fingerprints()


def import_items(store: Store, items: list[dict[str, Any]]) -> dict[str, Any]:
    known = _known(store)
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for item in items:
        reasons = screen_text(item["text"])
        reasons.extend(validate_labels(item))
        if not str(item.get("license") or "").strip():
            reasons.append("нужна лицензия")
        if not str(item.get("origin") or "").strip():
            reasons.append("нужно происхождение")
        if not _DATE.match(str(item.get("obtained_at") or "")):
            reasons.append("дата получения в формате ГГГГ-ММ-ДД")
        if item.get("source") == "open" and item.get("split") not in {"train", "control"}:
            reasons.append("для открытого текста нужен split train или control")
        digest = fingerprint(item["text"]) if isinstance(item.get("text"), str) else ""
        owner = known.get(digest)
        if owner == item.get("source"):
            reasons.append("дубликат")
        elif owner and owner != item.get("source"):
            reasons.append("пересечение открытого и синтетического корпуса")
        if reasons:
            record = rejection_record(item.get("text") or "", reasons, source=item.get("source"))
            store.add_rejection(record)
            rejected.append(record)
            continue
        row = {
            "id": f"import-{uuid.uuid4().hex[:12]}",
            "text": item["text"],
            "source": item["source"],
            "split": item.get("split"),
            "license": item["license"],
            "origin": item["origin"],
            "source_name": item.get("source_name") or item["origin"],
            "obtained_at": item["obtained_at"],
            "topic": item.get("topic"),
            "sentiment": item.get("sentiment"),
            "criticality": item.get("criticality"),
            "intensity": item.get("intensity"),
            "template_id": item.get("template_id"),
            "prompt": item.get("prompt"),
            "model": item.get("model"),
            "parameters": item.get("parameters"),
        }
        if item["source"] == "open":
            store.add_open(row)
        else:
            store.add_synthetic(row)
        known[digest] = item["source"]
        accepted.append({key: row[key] for key in ("id", "source", "split", "topic", "template_id")})
    return {"accepted": accepted, "rejected": rejected}


def passport(store: Store) -> dict[str, Any]:
    ensure_synthetic_grid(store)
    open_rows = store.open_rows()
    synthetic = store.synthetic
    train_fp = {fingerprint(row["text"]) for row in store.train_rows()}
    control_fp = {fingerprint(row["text"]) for row in store.control_rows()}
    open_fp = {fingerprint(row["text"]) for row in open_rows}
    synthetic_fp = {fingerprint(row["text"]) for row in synthetic}
    reason_counts: Counter[str] = Counter()
    for row in store.rejections:
        for reason in row.get("reasons") or []:
            reason_counts[reason] += 1
    combos = {(row.get("topic"), row.get("sentiment"), row.get("criticality")) for row in synthetic}
    return {
        "open": {
            "count": len(open_rows),
            "train": len(store.train_rows()),
            "control": len(store.control_rows()),
            "licenses": sorted({row.get("license") for row in open_rows if row.get("license")}),
            "obtained_at": sorted({row.get("obtained_at") for row in open_rows if row.get("obtained_at")}),
            "origins": sorted({row.get("origin") for row in open_rows if row.get("origin")}),
            "source_name": OPEN_SOURCE_NAME,
            "license": OPEN_LICENSE,
            "corpus_date": OPEN_OBTAINED_AT,
        },
        "synthetic": {
            "count": len(synthetic),
            "combinations": len(combos),
            "min_per_combination": _min_per_combo(synthetic),
            "models": sorted({str(row.get("model")) for row in synthetic if row.get("model")}),
        },
        "rejections": {"count": len(store.rejections), "reasons": dict(reason_counts)},
        "overlap_train_control": len(train_fp & control_fp),
        "overlap_open_synthetic": len(open_fp & synthetic_fp),
        "kept_separate": True,
    }


def _min_per_combo(rows: list[dict[str, Any]]) -> int:
    counts: Counter[tuple[Any, Any, Any]] = Counter(
        (row.get("topic"), row.get("sentiment"), row.get("criticality")) for row in rows
    )
    if not counts:
        return 0
    return min(counts.values())


def _rounded(scores: dict[str, float], name: str) -> dict[str, Any]:
    packed = {
        "name": name,
        "n": int(scores["n"]),
        "topic_macro_f1": round(scores["topic_macro_f1"], 4),
        "sentiment_macro_f1": round(scores["sentiment_macro_f1"], 4),
        "criticality_macro_f1": round(scores["criticality_macro_f1"], 4),
        "abs_correlation": round(scores["abs_correlation"], 4),
    }
    packed.update(target_view(scores))
    return packed


def _labeled(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        row
        for row in rows
        if row.get("topic") in TOPICS
        and row.get("sentiment") in SENTIMENTS
        and row.get("criticality") in CRITICALITIES
        and isinstance(row.get("text"), str)
    ]


def compute_metrics(store: Store) -> dict[str, Any]:
    ensure_synthetic_grid(store)
    cache_key = (str(store.root), store.data_revision)
    cached = _METRICS_CACHE.get(cache_key)
    if cached is not None:
        return cached
    control = _labeled(store.control_rows())
    train = _labeled(store.train_rows())
    synthetic = _labeled(list(store.synthetic))
    rules_scores = score_predictions(control, analyze_rules)
    baseline = _open_baseline(store)

    def predict_baseline(text: str) -> dict[str, Any]:
        return baseline.predict(text)

    baseline_scores = score_predictions(control, predict_baseline)
    hold = [row for index, row in enumerate(synthetic) if index % 3 == 2]
    fit_rows = [row for index, row in enumerate(synthetic) if index % 3 != 2]
    synthetic_model = train_baseline(fit_rows)
    holdout_scores = score_predictions(hold, synthetic_model.predict)
    transfer_scores = score_predictions(control, synthetic_model.predict)
    rules_view = _rounded(rules_scores, "Правила рубрики")
    baseline_view = _rounded(baseline_scores, "TF-IDF + SVM на открытом обучении")
    holdout_view = _rounded(holdout_scores, "SVM только на синтетике, удержание синтетики")
    transfer_view = _rounded(transfer_scores, "SVM только на синтетике, открытый контроль")
    notes = [
        (
            f"Контроль: {len(control)} открытых текстов, обучение: {len(train)}, "
            f"синтетика: {len(synthetic)}."
        ),
        (
            "Тексты авторские и небанковские. F1 правил показывает согласованность с рубрикой, "
            "по которой размечен этот корпус, и не является оценкой на произвольных отзывах из интернета."
        ),
        "Метрики посчитаны локально. Ответ GigaChat сюда не подставляется из журнала.",
        METHODOLOGY.split("\n\n")[0],
    ]
    missed = [
        name
        for name, view in (("правила", rules_view), ("базовая линия", baseline_view))
        if not (view["topic_met"] and view["criticality_met"] and view["correlation_met"])
    ]
    if missed:
        notes.append(
            "Ориентир не достигнут у: "
            + ", ".join(missed)
            + ". Смотрите флаги topic_met, criticality_met и correlation_met."
        )
    else:
        notes.append(
            "На этом контроле правила и базовая линия достигают ориентиров "
            "F1 темы ≥ 0,72, F1 критичности ≥ 0,65 и |корреляция| < 0,5."
        )
    payload = {
        "train_size": len(train),
        "control_size": len(control),
        "synthetic_size": len(synthetic),
        "targets": TARGETS,
        "rules": rules_view,
        "baseline": baseline_view,
        "synthetic_holdout": holdout_view,
        "synthetic_to_open": transfer_view,
        "notes": notes,
        "parameters": {
            "rules_model": RULES_MODEL,
            "baseline_model": "tfidf-pegasos-svm-v1",
            "baseline_lambda": 0.02,
            "baseline_epochs": 18,
            "intensity_formula": "min(1, 0.08*восклицания + 0.22*сильный негатив + 0.18*сильный позитив + 0.06*мягкий негатив + 0.05*мягкий позитив)",
            "gigachat_model": get_settings().gigachat_default_model,
            "timeout_seconds": 60,
        },
    }
    _METRICS_CACHE[cache_key] = payload
    return payload


def build_report(store: Store) -> dict[str, Any]:
    return {
        "methodology": METHODOLOGY,
        "passport": passport(store),
        "metrics": compute_metrics(store),
        "limitations": [
            "Нет интеграции с CRM, телефонией и банковскими системами.",
            "Реальные банковские и клиентские выгрузки использовать нельзя.",
            "Персональные данные отбраковываются и в корпус не попадают.",
            "При недоступности GigaChat возвращается ошибка, а не прошлый расчёт.",
            "Ориентиры F1 относятся к этой рубрикованной выборке.",
        ],
        "examples": EXAMPLES,
    }


def sample_rows(store: Store, split: str, limit: int) -> dict[str, Any]:
    rows = store.control_rows() if split == "control" else store.train_rows()
    items = []
    for row in rows[:limit]:
        items.append(
            {
                "id": row["id"],
                "text": row["text"],
                "topic": row["topic"],
                "topic_label": TOPICS[row["topic"]],
                "sentiment": row["sentiment"],
                "sentiment_label": SENTIMENTS[row["sentiment"]],
                "criticality": row["criticality"],
                "criticality_label": CRITICALITIES[row["criticality"]],
                "intensity": row["intensity"],
            }
        )
    return {"split": split, "count": len(items), "items": items}


def generate_template(store: Store, topic: str, sentiment: str, criticality: str, count: int) -> dict[str, Any]:
    ensure_synthetic_grid(store)
    matches = [
        row
        for row in store.synthetic
        if row.get("topic") == topic
        and row.get("sentiment") == sentiment
        and row.get("criticality") == criticality
        and row.get("model") == TEMPLATE_MODEL
    ]
    return {
        "method": "template",
        "model": TEMPLATE_MODEL,
        "requested": {"topic": topic, "sentiment": sentiment, "criticality": criticality, "count": count},
        "items": matches[:count],
        "available": len(matches),
    }


async def generate_gigachat(
    store: Store,
    topic: str,
    sentiment: str,
    criticality: str,
    count: int,
) -> dict[str, Any]:
    settings = get_settings()
    known = _known(store)
    items: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for _ in range(count):
        prompt = gigachat_prompt(topic, sentiment, criticality)
        payload = {
            "model": settings.gigachat_default_model,
            "messages": [{"role": "user", "content": prompt}],
        }
        try:
            upstream = await post_chat(payload)
        except HTTPException as exc:
            store.add_audit(
                {
                    "kind": "generate",
                    "created_at": _stamp(),
                    "ok": False,
                    "detail": str(exc.detail),
                    "model": payload["model"],
                    "messages": payload["messages"],
                }
            )
            raise
        body = upstream.content.decode("utf-8", errors="replace")
        if not 200 <= upstream.status_code <= 299:
            store.add_audit(
                {
                    "kind": "generate",
                    "created_at": _stamp(),
                    **audit_view(payload, upstream.status_code, body, ok=False),
                }
            )
            raise HTTPException(status_code=upstream.status_code, detail="GigaChat не сгенерировал текст")
        try:
            text = extract_reply(upstream.json())
        except HTTPException:
            store.add_audit(
                {
                    "kind": "generate",
                    "created_at": _stamp(),
                    **audit_view(payload, upstream.status_code, body, ok=False),
                }
            )
            raise
        store.add_audit(
            {
                "kind": "generate",
                "created_at": _stamp(),
                **audit_view(payload, upstream.status_code, body, ok=True),
            }
        )
        reasons = screen_text(text)
        digest = fingerprint(text)
        if digest in known:
            reasons.append("дубликат")
        if reasons:
            record = rejection_record(text, reasons, source="synthetic")
            store.add_rejection(record)
            skipped.append(record)
            continue
        rules = analyze_rules(text)
        row = {
            "id": f"syn-gigachat-{uuid.uuid4().hex[:12]}",
            "text": text,
            "source": "synthetic",
            "license": "CC0-1.0",
            "origin": "gigachat",
            "source_name": "gigachat-synthetic",
            "obtained_at": datetime.now(timezone.utc).date().isoformat(),
            "topic": topic,
            "sentiment": sentiment,
            "criticality": criticality,
            "template_id": f"gigachat-{topic}-{sentiment}-{criticality}",
            "prompt": prompt,
            "model": settings.gigachat_default_model,
            "parameters": {
                "topic": topic,
                "sentiment": sentiment,
                "criticality": criticality,
                "temperature": None,
                "timeout_seconds": 60,
            },
            "rules_check": {
                "topic": rules["topic"],
                "sentiment": rules["sentiment"],
                "criticality": rules["criticality"],
            },
        }
        store.add_synthetic(row)
        known[digest] = "synthetic"
        items.append(row)
    return {
        "method": "gigachat",
        "model": settings.gigachat_default_model,
        "requested": {"topic": topic, "sentiment": sentiment, "criticality": criticality, "count": count},
        "items": items,
        "skipped": skipped,
    }


def _csv_cell(value: Any) -> str:
    if value is None:
        return ""
    text = str(value)
    if text[:1] in {"=", "+", "-", "@"}:
        return "'" + text
    return text


def export_table(store: Store, kind: str, fmt: str) -> tuple[str, str, str]:
    ensure_synthetic_grid(store)
    if kind == "open":
        rows = store.open_rows()
    elif kind == "synthetic":
        rows = store.synthetic
    elif kind == "results":
        rows = store.results
    elif kind == "rejections":
        rows = store.rejections
    else:
        raise HTTPException(status_code=422, detail="Неизвестный набор для экспорта")
    if fmt == "json":
        body = json.dumps(rows, ensure_ascii=False, indent=2)
        return body, "application/json; charset=utf-8", f"{kind}.json"
    if fmt != "csv":
        raise HTTPException(status_code=422, detail="Формат экспорта: csv или json")
    fieldnames = [
        "id",
        "source",
        "split",
        "topic",
        "sentiment",
        "intensity",
        "criticality",
        "marker",
        "template_id",
        "model",
        "license",
        "obtained_at",
        "reasons",
        "text",
    ]
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: _csv_cell(row.get(key)) for key in fieldnames})
    return "\ufeff" + buffer.getvalue(), "text/csv; charset=utf-8", f"{kind}.csv"
