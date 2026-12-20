import asyncio
import json
from functools import partial
from uuid import UUID

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.model import ModelFailure


MANIFEST = {"release_version": "trace-test", "model_id": "fixture", "prompt": "private_system_prompt",
            "temperature": 0, "seed": 42, "max_tokens": 100}
PAYLOAD = {"question": "private_question", "rules": [{"id": "private_id", "text": "private_rule_text"}]}
DECISION = {"status": "answered", "rule_ids": ["private_id"], "reason": "private_reason",
            "answer": "private_answer", "clarification": None, "interpretations": []}


class Backend:
    async def ready(self, manifest):
        return False

    async def infer(self, request, manifest):
        return DECISION


@pytest.fixture
def traces(caplog):
    caplog.set_level("INFO", logger="uvicorn.error")

    def read():
        records = [record for record in caplog.records if record.name == "uvicorn.error"]
        for record in records:
            assert "private_" not in record.getMessage()
            assert record.exc_info is None
        return [json.loads(record.getMessage()) for record in records]

    return read


def assert_spans(trace, expected):
    spans = trace["backend_spans"]
    assert [(span["name"], span["result"]) for span in spans] == expected
    for span in spans:
        assert set(span) == {"name", "result", "duration_ms"}
        assert 0 <= span["duration_ms"] <= trace["latency_ms"]


def test_real_adapter_trace_omits_backend_content(monkeypatch, traces):
    calls = []

    def respond(request):
        calls.append(request.url.path)
        replies = {
            "/apply-template": {"prompt": "private_generated_prompt"},
            "/tokenize": {"tokens": [1, 2]},
            "/v1/chat/completions": {
                "model": MANIFEST["model_id"],
                "choices": [{"finish_reason": "stop", "message": {
                    "content": json.dumps(DECISION), "reasoning_content": "private_hidden_reasoning",
                }}],
            },
        }
        return httpx.Response(200, json=replies[request.url.path])

    monkeypatch.setattr(httpx, "AsyncClient", partial(httpx.AsyncClient, transport=httpx.MockTransport(respond)))
    with TestClient(create_app(MANIFEST)) as client:
        response = client.post("/ask", json=PAYLOAD, headers={"X-Request-ID": "private_inbound_id"})
    assert response.status_code == 200
    assert calls == ["/apply-template", "/tokenize", "/v1/chat/completions"]
    trace, = traces()
    assert trace["request_id"] == response.headers["x-request-id"] == response.json()["request_id"]
    assert UUID(hex=trace["request_id"]).version == 4
    assert trace["decision"] == "answered"
    assert trace["http_status"] == 200
    assert trace["error"] is None
    assert trace["release_version"] == MANIFEST["release_version"]
    assert trace["output_bytes"] == len(response.content)
    assert trace["input_bytes"] == len(response.request.content)
    assert_spans(trace, [("queue", "ok"), ("inference", "ok"), ("validation", "ok")])


@pytest.mark.parametrize(("result", "status", "code", "spans"), [
    (TimeoutError("private_timeout"), 504, "model_timeout", [("inference", "model_timeout")]),
    (ModelFailure(422, "context_limit"), 422, "context_limit", [("inference", "context_limit")]),
    (ModelFailure(502, "private_backend_code"), 502, "model_backend_error", [("inference", "model_backend_error")]),
    (RuntimeError("private_exception"), 502, "model_backend_error", [("inference", "model_backend_error")]),
    ({"status": "private_invalid_status"}, 502, "invalid_model_output", [("inference", "ok"), ("validation", "invalid_model_output")]),
    ({**DECISION, "rule_ids": ["private_unknown_rule"]}, 502, "invalid_rule_reference", [("inference", "ok"), ("validation", "invalid_rule_reference")]),
])
def test_failed_backend_spans_are_sanitized(traces, result, status, code, spans):
    class FailingBackend(Backend):
        async def infer(self, request, manifest):
            if isinstance(result, Exception):
                raise result
            return result

    with TestClient(create_app(MANIFEST, FailingBackend())) as client:
        response = client.post("/ask", json=PAYLOAD)
    trace, = traces()
    assert response.status_code == trace["http_status"] == status
    assert response.json() == {"request_id": trace["request_id"], "error": trace["error"]}
    assert trace["error"] == code
    assert trace["decision"] is None
    assert_spans(trace, [("queue", "ok"), *spans])


def test_preflight_rejections_and_readiness_have_separate_traces(monkeypatch, traces):
    monkeypatch.setenv("MAX_REQUEST_BYTES", "512")
    with TestClient(create_app(MANIFEST, Backend())) as client:
        responses = [client.post("/ask", json={"private_unknown_field": True}),
                     client.post("/ask", content=b"x" * 513), client.get("/health")]
    logs = traces()
    assert len(logs) == len({log["request_id"] for log in logs}) == 3
    for response, trace, status, spans in zip(responses, logs, (422, 413, 503),
                                              ([], [], [("readiness", "model_not_ready")])):
        assert trace["request_id"] == response.headers["x-request-id"] == response.json()["request_id"]
        assert response.status_code == trace["http_status"] == status
        assert trace["inference_ms"] is None
        assert_spans(trace, spans)


def test_queue_timeout_and_cancelled_inference_do_not_leak_between_requests(monkeypatch, traces):
    monkeypatch.setenv("MODEL_TIMEOUT_S", "20")

    async def exercise():
        entered = asyncio.Event()

        class WaitingBackend(Backend):
            async def infer(self, request, manifest):
                if not entered.is_set():
                    entered.set()
                    await asyncio.Future()
                return DECISION

        transport = httpx.ASGITransport(app=create_app(MANIFEST, WaitingBackend()))
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            first = asyncio.create_task(client.post("/ask", json=PAYLOAD))
            try:
                await asyncio.wait_for(entered.wait(), timeout=5)
                busy = await client.post("/ask", json=PAYLOAD)
            finally:
                first.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await first
            return busy, await client.post("/ask", json=PAYLOAD)

    busy, recovered = asyncio.run(exercise())
    rejected, cancelled, completed = traces()
    assert len({log["request_id"] for log in (rejected, cancelled, completed)}) == 3
    assert busy.status_code == rejected["http_status"] == 503
    assert rejected["request_id"] == busy.headers["x-request-id"]
    assert_spans(rejected, [("queue", "model_busy")])
    assert cancelled["http_status"] == 499
    assert cancelled["error"] == "cancelled"
    assert_spans(cancelled, [("queue", "ok"), ("inference", "cancelled")])
    assert recovered.status_code == completed["http_status"] == 200
    assert completed["request_id"] == recovered.headers["x-request-id"]
    assert_spans(completed, [("queue", "ok"), ("inference", "ok"), ("validation", "ok")])
