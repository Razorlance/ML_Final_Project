import asyncio
import io
import json
import logging

import httpx

from app.main import create_app


async def smoke():
    records = io.StringIO()
    logger = logging.getLogger("uvicorn.error")
    logger.setLevel(logging.INFO)
    logger.addHandler(logging.StreamHandler(records))
    app = create_app(manifest={"release_version": "unconfigured"})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://smoke") as client:
        version = await client.get("/version")
        health = await client.get("/health")
        ask = await client.post("/ask", json={"question": "smoke_private_question",
                                             "rules": [{"id": "1", "text": "smoke_private_rule"}]})
    assert version.status_code == 200 and version.json() == {"release_version": "unconfigured"}
    assert health.status_code == 503 and health.json()["error"] == "model_not_ready"
    assert ask.status_code == 503 and ask.json()["error"] == "release_not_configured"
    log_text = records.getvalue()
    assert "smoke_private_" not in log_text
    traces = [json.loads(line) for line in log_text.splitlines()]
    assert len(traces) == len({trace["request_id"] for trace in traces}) == 3
    for endpoint, response, trace in zip(("/version", "/health", "/ask"), (version, health, ask), traces):
        assert response.headers["x-request-id"] == trace["request_id"]
        assert response.status_code == trace["http_status"]
        assert trace["backend_spans"] == []
        print(json.dumps({"endpoint": endpoint, **trace}))


asyncio.run(smoke())
