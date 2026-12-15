"""Контракт POST /ask без ключа и без сети."""

import httpx
import pytest
from fastapi.testclient import TestClient

from config import GIGACHAT_CHAT_COMPLETIONS_URL, get_settings
from main import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GIGACHAT_API_KEY", raising=False)
    monkeypatch.delenv("GIGACHAT_DEFAULT_MODEL", raising=False)
    monkeypatch.delenv("GIGACHAT_CA_BUNDLE", raising=False)
    monkeypatch.delenv("GIGACHAT_TLS_INSECURE", raising=False)


class FakeResponse:
    def __init__(
        self,
        status_code: int,
        body: bytes,
        *,
        headers: dict[str, str] | None = None,
        payload: object | None = None,
        broken_json: bool = False,
    ) -> None:
        self.status_code = status_code
        self.content = body
        self.headers = headers or {}
        self._payload = payload
        self._broken_json = broken_json

    def json(self) -> object:
        if self._broken_json:
            raise ValueError("not json")
        return self._payload


class FakeAsyncClient:
    instances: list["FakeAsyncClient"] = []
    scripted: FakeResponse | None = None
    error: Exception | None = None

    def __init__(self, *args: object, **kwargs: object) -> None:
        self.args = args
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


def _ok(text: str) -> FakeResponse:
    return FakeResponse(
        200,
        b"{}",
        payload={"choices": [{"message": {"content": text}}]},
    )


def test_docs_available() -> None:
    response = client.get("/docs")
    assert response.status_code == 200
    schema = client.get("/openapi.json").json()
    assert "/ask" in schema["paths"]
    assert "post" in schema["paths"]["/ask"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"json": {}},
        {"json": {"model": "GigaChat"}},
        {"json": {"prompt": 15}},
        {"json": {"prompt": None}},
        {"json": {"prompt": "текст", "model": None}},
        {"json": {"prompt": "текст", "extra": 1}},
        {
            "content": b"not-json",
            "headers": {"Content-Type": "application/json"},
        },
        {"content": b"", "headers": {"Content-Type": "application/json"}},
    ],
)
def test_invalid_body_is_422(kwargs: dict[str, object], fake_client: type[FakeAsyncClient]) -> None:
    response = client.post("/ask", **kwargs)
    assert response.status_code == 422
    assert fake_client.instances == []


@pytest.mark.parametrize("raw_key", [None, "", "   "])
def test_missing_key_is_500_without_upstream(
    monkeypatch: pytest.MonkeyPatch,
    fake_client: type[FakeAsyncClient],
    raw_key: str | None,
) -> None:
    if raw_key is not None:
        monkeypatch.setenv("GIGACHAT_API_KEY", raw_key)

    response = client.post("/ask", json={"prompt": "Привет"})

    assert response.status_code == 500
    assert fake_client.instances == []


def test_success_maps_reply_and_sends_prompt_unchanged(
    monkeypatch: pytest.MonkeyPatch,
    fake_client: type[FakeAsyncClient],
) -> None:
    monkeypatch.setenv("GIGACHAT_API_KEY", "test-key")
    prompt = "  Назови столицу Франции одним словом.\n "
    fake_client.scripted = FakeResponse(
        200,
        '{"choices":[{"message":{"content":"Париж"}}]}'.encode(),
        headers={"content-type": "application/json"},
        payload={"choices": [{"message": {"role": "assistant", "content": "Париж"}}]},
    )

    response = client.post("/ask", json={"prompt": prompt, "model": "GigaChat"})

    assert response.status_code == 200
    assert response.json() == {"reply": "Париж"}
    assert len(fake_client.instances) == 1
    sent = fake_client.instances[0]
    assert sent.kwargs["verify"] is True
    timeout = sent.kwargs["timeout"]
    assert isinstance(timeout, httpx.Timeout)
    assert timeout.connect == 60.0
    assert timeout.read == 60.0
    assert timeout.write == 60.0
    assert timeout.pool == 60.0
    assert sent.posts[0][0] == GIGACHAT_CHAT_COMPLETIONS_URL
    payload = sent.posts[0][1]["json"]
    assert isinstance(payload, dict)
    assert set(payload) == {"model", "messages"}
    assert payload["model"] == "GigaChat"
    assert payload["messages"] == [{"role": "user", "content": prompt}]
    headers = sent.posts[0][1]["headers"]
    assert headers == {
        "Authorization": "Bearer test-key",
        "Content-Type": "application/json",
    }


def test_omitted_model_uses_builtin_default(
    monkeypatch: pytest.MonkeyPatch,
    fake_client: type[FakeAsyncClient],
) -> None:
    monkeypatch.setenv("GIGACHAT_API_KEY", "test-key")
    fake_client.scripted = _ok("Париж")

    response = client.post("/ask", json={"prompt": "вопрос"})

    assert response.status_code == 200
    payload = fake_client.instances[0].posts[0][1]["json"]
    assert isinstance(payload, dict)
    assert payload["model"] == "GigaChat-4-37B-A4B"


def test_omitted_model_uses_config_default(
    monkeypatch: pytest.MonkeyPatch,
    fake_client: type[FakeAsyncClient],
) -> None:
    monkeypatch.setenv("GIGACHAT_API_KEY", "test-key")
    monkeypatch.setenv("GIGACHAT_DEFAULT_MODEL", "GigaChat-Max")
    fake_client.scripted = _ok("ответ")

    response = client.post("/ask", json={"prompt": "вопрос"})

    assert response.status_code == 200
    assert response.json() == {"reply": "ответ"}
    payload = fake_client.instances[0].posts[0][1]["json"]
    assert isinstance(payload, dict)
    assert payload["model"] == "GigaChat-Max"


@pytest.mark.parametrize(
    ("status_code", "body", "content_type"),
    [
        (401, b'{"error":"unauthorized"}', "application/json"),
        (429, b"too many requests", "text/plain; charset=utf-8"),
        (500, b'{"message":"upstream failed"}', "application/json"),
        (503, b"unavailable", "text/plain"),
    ],
)
def test_upstream_errors_are_forwarded(
    monkeypatch: pytest.MonkeyPatch,
    fake_client: type[FakeAsyncClient],
    status_code: int,
    body: bytes,
    content_type: str,
) -> None:
    monkeypatch.setenv("GIGACHAT_API_KEY", "test-key")
    fake_client.scripted = FakeResponse(
        status_code,
        body,
        headers={"content-type": content_type},
    )

    response = client.post("/ask", json={"prompt": "вопрос"})

    assert response.status_code == status_code
    assert response.content == body
    assert content_type in response.headers["content-type"]


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"choices": []},
        {"choices": [{"message": {}}]},
        {"choices": [{"message": {"content": None}}]},
        {"choices": [{"message": {"content": 1}}]},
        {"choices": [None]},
    ],
)
def test_success_without_reply_string_is_500(
    monkeypatch: pytest.MonkeyPatch,
    fake_client: type[FakeAsyncClient],
    payload: object,
) -> None:
    monkeypatch.setenv("GIGACHAT_API_KEY", "test-key")
    fake_client.scripted = FakeResponse(200, b"{}", payload=payload)

    response = client.post("/ask", json={"prompt": "вопрос"})

    assert response.status_code == 500


def test_success_with_broken_json_is_500(
    monkeypatch: pytest.MonkeyPatch,
    fake_client: type[FakeAsyncClient],
) -> None:
    monkeypatch.setenv("GIGACHAT_API_KEY", "test-key")
    fake_client.scripted = FakeResponse(200, b"not-json", broken_json=True)

    response = client.post("/ask", json={"prompt": "вопрос"})

    assert response.status_code == 500


def test_empty_reply_string_is_success(
    monkeypatch: pytest.MonkeyPatch,
    fake_client: type[FakeAsyncClient],
) -> None:
    monkeypatch.setenv("GIGACHAT_API_KEY", "test-key")
    fake_client.scripted = _ok("")

    response = client.post("/ask", json={"prompt": "вопрос"})

    assert response.status_code == 200
    assert response.json() == {"reply": ""}


@pytest.mark.parametrize(
    "exc",
    [
        httpx.TimeoutException("timed out"),
        httpx.ConnectError("network down"),
        httpx.ReadTimeout("read timed out"),
    ],
)
def test_timeout_and_network_are_500(
    monkeypatch: pytest.MonkeyPatch,
    fake_client: type[FakeAsyncClient],
    exc: Exception,
) -> None:
    monkeypatch.setenv("GIGACHAT_API_KEY", "test-key")
    fake_client.error = exc

    response = client.post("/ask", json={"prompt": "вопрос"})

    assert response.status_code == 500
    assert len(fake_client.instances) == 1
    assert len(fake_client.instances[0].posts) == 1


def test_tls_defaults_to_verification() -> None:
    assert get_settings().tls_verify() is True


def test_tls_false_flag_keeps_verification(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIGACHAT_TLS_INSECURE", "false")
    assert get_settings().tls_verify() is True


def test_tls_ca_bundle_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIGACHAT_CA_BUNDLE", "/certs/russian_trusted_root_ca.crt")
    assert get_settings().tls_verify() == "/certs/russian_trusted_root_ca.crt"


def test_tls_insecure_only_with_explicit_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIGACHAT_TLS_INSECURE", "true")
    monkeypatch.setenv("GIGACHAT_CA_BUNDLE", "/certs/russian_trusted_root_ca.crt")
    assert get_settings().tls_verify() is False


def test_tls_settings_reach_client(
    monkeypatch: pytest.MonkeyPatch,
    fake_client: type[FakeAsyncClient],
) -> None:
    monkeypatch.setenv("GIGACHAT_API_KEY", "test-key")
    monkeypatch.setenv("GIGACHAT_CA_BUNDLE", "/certs/russian_trusted_root_ca.crt")
    fake_client.scripted = _ok("ок")

    response = client.post("/ask", json={"prompt": "вопрос"})

    assert response.status_code == 200
    assert fake_client.instances[0].kwargs["verify"] == "/certs/russian_trusted_root_ca.crt"
