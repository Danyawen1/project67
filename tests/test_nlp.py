"""Контракт анализа обращений без ключа и без сети."""

from __future__ import annotations

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from nlp.analyze import analyze_rules
from nlp.examples import CALM_DAMAGE, EMOTION_NO_FACTS
from nlp.preprocess import screen_text
from nlp.storage import _load_seed
from nlp.taxonomy import CRITICALITIES, SENTIMENTS, TOPICS
from nlp.textutil import fingerprint

from main import app

client = TestClient(app)

IMPORT_TEXT = (
    "Курьер привёз отдельную учебную посылку в пункт выдачи, трек-номер зафиксирован. "
    "Сообщаю сведения для проверки статуса без оценки."
)


class FakeResponse:
    def __init__(self, status_code: int, payload: object) -> None:
        self.status_code = status_code
        self.content = json.dumps(payload).encode()
        self.headers = {"content-type": "application/json"}
        self._payload = payload

    def json(self) -> object:
        return self._payload


class FakeAsyncClient:
    instances: list["FakeAsyncClient"] = []
    scripted: FakeResponse | None = None
    error: Exception | None = None

    def __init__(self, *args: object, **kwargs: object) -> None:
        self.kwargs = kwargs
        self.posts: list[tuple[str, dict[str, object]]] = []
        FakeAsyncClient.instances.append(self)

    async def __aenter__(self) -> "FakeAsyncClient":
        return self

    async def __aexit__(self, *args: object) -> bool:
        return False

    async def post(self, url: str, **kwargs: object) -> FakeResponse:
        self.posts.append((url, kwargs))
        if FakeAsyncClient.error is not None:
            raise FakeAsyncClient.error
        if FakeAsyncClient.scripted is None:
            raise AssertionError("upstream response was not scripted")
        return FakeAsyncClient.scripted


@pytest.fixture
def fake_client(monkeypatch: pytest.MonkeyPatch) -> type[FakeAsyncClient]:
    FakeAsyncClient.instances = []
    FakeAsyncClient.scripted = None
    FakeAsyncClient.error = None
    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)
    return FakeAsyncClient


def _gigachat_payload(content: dict[str, object]) -> FakeResponse:
    return FakeResponse(
        200,
        {"choices": [{"message": {"role": "assistant", "content": json.dumps(content, ensure_ascii=False)}}]},
    )


def test_ui_and_logo_are_local() -> None:
    page = client.get("/")
    assert page.status_code == 200
    html = page.text
    assert "67 TEAM" in html
    assert "/static/logo.png" in html
    assert "cursor/stores" not in html
    logo = client.get("/static/logo.png")
    assert logo.status_code == 200
    assert logo.headers["content-type"].startswith("image/")
    assert logo.content[:8] == b"\x89PNG\r\n\x1a\n"


def test_taxonomy_and_docs() -> None:
    schema = client.get("/openapi.json").json()
    assert "/ask" in schema["paths"]
    assert "/api/analyze" in schema["paths"]
    body = client.get("/api/taxonomy").json()
    assert len(body["topics"]) == 8
    assert len(body["sentiments"]) == 3
    assert len(body["criticalities"]) == 4
    assert body["default_model"] == "GigaChat-4-37B-A4B"
    assert body["targets"]["topic_macro_f1"] == 0.72


def test_open_seed_is_screened_unique_and_matches_rubric() -> None:
    train = _load_seed("open_train.json")
    control = _load_seed("open_control.json")
    assert len(control) >= 100
    assert len(train) >= 80
    seen: set[str] = set()
    for row in train + control:
        assert row["source"] == "open"
        assert screen_text(row["text"]) == []
        digest = fingerprint(row["text"])
        assert digest not in seen
        seen.add(digest)
        predicted = analyze_rules(row["text"])
        assert predicted["topic"] == row["topic"]
        assert predicted["sentiment"] == row["sentiment"]
        assert predicted["criticality"] == row["criticality"]
        assert predicted["intensity"] == row["intensity"]
    train_fp = {fingerprint(row["text"]) for row in train}
    control_fp = {fingerprint(row["text"]) for row in control}
    assert train_fp.isdisjoint(control_fp)


def test_calm_damage_is_high_criticality_with_marker() -> None:
    response = client.post("/api/analyze", json={"text": CALM_DAMAGE, "method": "rules"})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["cached"] is False
    assert body["criticality"] in {"high", "escalation"}
    assert body["intensity"] <= 0.45
    assert "срок" in body["marker"].lower()
    assert "ущерб" in body["marker"].lower() or "сумм" in body["marker"].lower()


def test_emotion_without_facts_is_intense_but_not_critical() -> None:
    response = client.post("/api/analyze", json={"text": EMOTION_NO_FACTS, "method": "rules"})
    body = response.json()
    assert body["status"] == "ok"
    assert body["sentiment"] == "negative"
    assert body["intensity"] >= 0.7
    assert body["criticality"] == "low"
    assert "эмоц" in body["marker"].lower()


def test_emotion_does_not_change_factual_criticality() -> None:
    calm = client.post("/api/analyze", json={"text": CALM_DAMAGE, "method": "rules"}).json()
    mixed = CALM_DAMAGE + " Кошмар!!! Ненавижу, бесит, отвратительно!!!"
    heated = client.post("/api/analyze", json={"text": mixed, "method": "rules"}).json()
    assert calm["criticality"] == heated["criticality"] == "high"
    assert heated["intensity"] > calm["intensity"]
    assert heated["intensity"] >= 0.7


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("Курьер потерял посылку, мой телефон +7 999 123-45-67, трек-номер пуст.", "телефон"),
        ("Напишите на user@example.com про доставку посылки курьером.", "электронная почта"),
        ("Оплата заказа, промокод и чек об оплате, карта 4276 1234 5678 9012.", "номер карты"),
        ("Продавец попросил паспорт 4510 123456 у кассы, кассир ждал.", "паспорт"),
        ("Кассир записал СНИЛС 123-456-789 01, продавец молчал.", "снилс"),
        ("This is a completely english complaint about a courier delivery delay.", "русск"),
        ("ок", "коротк"),
    ],
)
def test_rejects_pii_and_non_russian(text: str, reason: str, fake_client: type[FakeAsyncClient]) -> None:
    response = client.post("/api/analyze", json={"text": text, "method": "gigachat"})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "rejected"
    assert body["topic"] is None
    assert any(reason in item.lower() for item in body["reasons"])
    assert "4276" not in body["text"]
    assert "+7" not in body["text"]
    assert fake_client.instances == []


def test_import_dedup_and_source_split() -> None:
    item = {
        "text": IMPORT_TEXT,
        "source": "open",
        "split": "train",
        "license": "CC0-1.0",
        "origin": "учебный импорт",
        "obtained_at": "2026-12-15",
    }
    first = client.post("/api/corpus/import", json={"items": [item]})
    assert first.status_code == 200
    assert len(first.json()["accepted"]) == 1
    second = client.post("/api/corpus/import", json={"items": [item]})
    assert second.json()["accepted"] == []
    assert any("дубликат" in reason for reason in second.json()["rejected"][0]["reasons"])
    crossed = dict(item, source="synthetic", template_id="tpl-cross", split=None)
    cross = client.post("/api/corpus/import", json={"items": [crossed]})
    reasons = " ".join(cross.json()["rejected"][0]["reasons"])
    assert "пересечение" in reasons
    invalid = dict(item, text=IMPORT_TEXT + " Дополнительная фраза про курьера и посылку.", topic="bank")
    bad = client.post("/api/corpus/import", json={"items": [invalid]})
    assert any("тема" in reason for reason in bad.json()["rejected"][0]["reasons"])


def test_passport_separates_open_and_synthetic() -> None:
    body = client.get("/api/corpus/passport").json()
    assert body["open"]["control"] >= 100
    assert body["open"]["train"] >= 80
    assert "CC0-1.0" in body["open"]["licenses"]
    assert "2026-12-15" in body["open"]["obtained_at"]
    assert body["synthetic"]["count"] >= 72
    assert body["synthetic"]["combinations"] == 24
    assert body["synthetic"]["min_per_combination"] >= 3
    assert body["overlap_train_control"] == 0
    assert body["overlap_open_synthetic"] == 0


def test_batch_of_twenty_has_summary() -> None:
    response = client.post(
        "/api/analyze/batch",
        json={"split": "control", "limit": 20, "method": "rules"},
    )
    body = response.json()
    assert body["count"] == 20
    assert body["accepted"] == 20
    assert body["topic_distribution"]
    assert "mean_intensity" in body
    assert len(body["top_critical_topics"]) <= 3
    labels = {item["criticality"] for item in body["results"]}
    assert labels <= set(CRITICALITIES)
    assert {item["sentiment"] for item in body["results"]} <= set(SENTIMENTS)
    assert {item["topic"] for item in body["results"]} <= set(TOPICS)


def test_metrics_without_network(fake_client: type[FakeAsyncClient]) -> None:
    body = client.get("/api/metrics").json()
    assert fake_client.instances == []
    assert body["control_size"] >= 100
    assert body["synthetic_size"] >= 72
    for key in ("rules", "baseline", "synthetic_holdout", "synthetic_to_open"):
        view = body[key]
        assert "sentiment_macro_f1" in view
        assert "topic_macro_f1" in view
        assert "criticality_macro_f1" in view
        assert "abs_correlation" in view
    assert body["rules"]["topic_macro_f1"] >= 0.72
    assert body["rules"]["criticality_macro_f1"] >= 0.65
    assert body["rules"]["abs_correlation"] < 0.5
    assert body["baseline"]["topic_macro_f1"] >= 0.72
    assert body["baseline"]["criticality_macro_f1"] >= 0.65
    assert body["baseline"]["abs_correlation"] < 0.5
    assert body["notes"]


def test_baseline_runs_without_key() -> None:
    sample = client.get("/api/corpus/sample", params={"split": "control", "limit": 1}).json()
    response = client.post(
        "/api/analyze",
        json={"text": sample["items"][0]["text"], "method": "baseline"},
    )
    body = response.json()
    assert response.status_code == 200
    assert body["status"] == "ok"
    assert body["model"] == "tfidf-pegasos-svm-v1"
    assert body["cached"] is False
    assert body["topic"] in TOPICS


def test_template_generator_keeps_labels() -> None:
    response = client.post(
        "/api/generate",
        json={
            "topic": "refund",
            "sentiment": "neutral",
            "criticality": "escalation",
            "count": 3,
            "method": "template",
        },
    )
    body = response.json()
    assert len(body["items"]) == 3
    for item in body["items"]:
        assert item["source"] == "synthetic"
        assert item["topic"] == "refund"
        assert item["sentiment"] == "neutral"
        assert item["criticality"] == "escalation"
        assert item["template_id"]
        assert item["prompt"]
        assert item["model"] == "template-generator-v1"
        assert item["parameters"]["temperature"] is None
        assert "GIGACHAT_API_KEY" not in json.dumps(item)
    open_export = client.get("/api/export", params={"kind": "open", "format": "json"}).json()
    open_ids = {row["id"] for row in open_export}
    assert all(item["id"] not in open_ids for item in body["items"])


def test_export_csv_and_json() -> None:
    client.post("/api/analyze", json={"text": CALM_DAMAGE, "method": "rules"})
    synthetic = client.get("/api/export", params={"kind": "synthetic", "format": "json"})
    assert synthetic.status_code == 200
    rows = synthetic.json()
    assert len(rows) >= 72
    assert {row["source"] for row in rows} == {"synthetic"}
    table = client.get("/api/export", params={"kind": "results", "format": "csv"})
    assert table.status_code == 200
    assert "text/csv" in table.headers["content-type"]
    assert "criticality" in table.text
    assert CALM_DAMAGE.split()[0] in table.text


def test_gigachat_analyze_uses_default_model_and_audit_has_no_key(
    monkeypatch: pytest.MonkeyPatch,
    fake_client: type[FakeAsyncClient],
    tmp_path,
) -> None:
    monkeypatch.setenv("GIGACHAT_API_KEY", "test-key")
    fake_client.scripted = _gigachat_payload(
        {
            "topic": "delivery",
            "sentiment": "neutral",
            "intensity": 0.2,
            "criticality": "high",
            "marker": "семь недель и сумма ущерба",
        }
    )
    response = client.post("/api/analyze", json={"text": CALM_DAMAGE, "method": "gigachat"})
    body = response.json()
    assert response.status_code == 200
    assert body["status"] == "ok"
    assert body["model"] == "GigaChat-4-37B-A4B"
    assert body["criticality"] == "high"
    assert body["cached"] is False
    sent = fake_client.instances[0].posts[0][1]["json"]
    assert sent["model"] == "GigaChat-4-37B-A4B"
    assert sent["messages"][1] == {"role": "user", "content": CALM_DAMAGE}
    assert sent["messages"][1]["content"] == CALM_DAMAGE
    audit = json.loads((tmp_path / "runtime" / "audit.json").read_text(encoding="utf-8"))
    dumped = json.dumps(audit, ensure_ascii=False)
    assert "test-key" not in dumped
    assert "Bearer" not in dumped
    assert audit[0]["ok"] is True


def test_gigachat_failure_is_not_a_cached_result(
    monkeypatch: pytest.MonkeyPatch,
    fake_client: type[FakeAsyncClient],
    tmp_path,
) -> None:
    monkeypatch.setenv("GIGACHAT_API_KEY", "test-key")
    fake_client.scripted = _gigachat_payload(
        {
            "topic": "support",
            "sentiment": "negative",
            "intensity": 0.9,
            "criticality": "low",
            "marker": "эмоции без фактов",
        }
    )
    first = client.post("/api/analyze", json={"text": EMOTION_NO_FACTS, "method": "gigachat"})
    assert first.status_code == 200
    assert first.json()["marker"] == "эмоции без фактов"
    fake_client.error = httpx.TimeoutException("timed out")
    second = client.post("/api/analyze", json={"text": EMOTION_NO_FACTS, "method": "gigachat"})
    assert second.status_code == 500
    assert "эмоции без фактов" not in second.text
    results = json.loads((tmp_path / "runtime" / "results.json").read_text(encoding="utf-8"))
    assert len(results) == 1


def test_gigachat_without_key_does_not_call_upstream(fake_client: type[FakeAsyncClient]) -> None:
    response = client.post("/api/analyze", json={"text": CALM_DAMAGE, "method": "gigachat"})
    assert response.status_code == 500
    assert fake_client.instances == []


def test_report_lists_limitations() -> None:
    body = client.get("/api/report").json()
    assert "macro-F1" in body["methodology"] or "F1" in body["methodology"]
    assert body["limitations"]
    assert body["passport"]["overlap_open_synthetic"] == 0
