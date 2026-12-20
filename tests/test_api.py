import json

import pytest
from fastapi.testclient import TestClient

from app.contract import Decision
from app.main import create_app
from app.model import ModelFailure


class Stub:
    def __init__(self, error=None, rule_id="2"):
        self.calls = 0
        self.error = error
        self.rule_id = rule_id

    async def ready(self, manifest):
        return True

    async def infer(self, request, manifest):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return Decision(status="answered", rule_ids=[self.rule_id], reason="12 meets the threshold", answer="Open", clarification=None, interpretations=[])


MANIFEST = {"release_version": "test", "model_id": "test-model", "prompt_version": "p1"}
PAYLOAD = {"question": "Does 12 open the seal?", "rules": [{"id": "2", "text": "12 opens the seal."}]}


def test_service():
    stub = Stub()
    with TestClient(create_app(MANIFEST, stub)) as client:
        assert client.get("/health").json() == {"status": "ready"}
        assert client.get("/version").json() == MANIFEST
        response = client.post("/ask", json=PAYLOAD)
    assert response.status_code == 200
    result = response.json()
    assert result["answer"] == "Open"
    assert result["request_id"] == response.headers["x-request-id"]
    assert result["release_version"] == "test"
    assert len(result["rules_digest"]) == 64
    assert stub.calls == 1


@pytest.mark.parametrize("kwargs", [
    {"json": {**PAYLOAD, "question": " "}},
    {"json": {**PAYLOAD, "rules": PAYLOAD["rules"] * 2}},
    {"json": {**PAYLOAD, "rules": [{"id": "1", "text": "x" * 2251}, {"id": "2", "text": "x" * 2250}]}},
    {"json": {**PAYLOAD, "secret-field-value": "hidden"}},
    {"content": b"{broken", "headers": {"content-type": "application/json"}},
])
def test_invalid_input_does_not_reach_model(kwargs):
    stub = Stub()
    with TestClient(create_app(MANIFEST, stub)) as client:
        response = client.post("/ask", **kwargs)
    assert response.status_code == 422
    assert response.json()["error"] == "invalid_input"
    assert not any(secret in response.text for secret in ("secret-field-value", "hidden", "broken"))
    assert stub.calls == 0


def test_streaming_body_limit(monkeypatch):
    monkeypatch.setenv("MAX_REQUEST_BYTES", "50")
    stub = Stub()
    with TestClient(create_app(MANIFEST, stub)) as client:
        response = client.post("/ask", content=iter([b"x" * 30, b"y" * 30]))
    assert response.status_code == 413
    assert stub.calls == 0


@pytest.mark.parametrize(("stub", "status", "code"), [
    (Stub(error=TimeoutError()), 504, "model_timeout"),
    (Stub(error=ModelFailure(502, "invalid_model_output")), 502, "invalid_model_output"),
    (Stub(error=ModelFailure(503, "model_unavailable")), 503, "model_unavailable"),
    (Stub(rule_id="99"), 502, "invalid_rule_reference"),
])
def test_model_errors(stub, status, code):
    with TestClient(create_app(MANIFEST, stub)) as client:
        result = client.post("/ask", json=PAYLOAD)
    assert result.status_code == status
    assert result.json() == {"error": code, "request_id": result.headers["x-request-id"]}


def test_telemetry_omits_user_text(caplog):
    caplog.set_level("INFO", logger="uvicorn.error")
    with TestClient(create_app(MANIFEST, Stub())) as client:
        response = client.post("/ask", json=PAYLOAD)
    message = next(record.message for record in caplog.records if record.name == "uvicorn.error")
    logged = json.loads(message)
    assert logged["request_id"] == response.json()["request_id"]
    assert logged["inference_ms"] >= 0
    assert PAYLOAD["question"] not in message
    assert PAYLOAD["rules"][0]["text"] not in message
