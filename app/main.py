import asyncio
import hashlib
import json
import logging
import os
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError
from starlette.responses import JSONResponse

from app.contract import Answer, Ask, Decision
from app.model import LocalModel, ModelFailure


MODEL_ERRORS = {
    "context_limit": 422,
    "incomplete_model_output": 502,
    "invalid_model_output": 502,
    "invalid_rule_reference": 502,
    "model_mismatch": 503,
    "model_protocol_error": 502,
    "model_timeout": 504,
    "model_unavailable": 503,
}


def model_error(error: ModelFailure) -> str:
    if type(error.code) is str and error.code in MODEL_ERRORS:
        return error.code
    return "model_backend_error"


@contextmanager
def backend_span(request: Request, name: str, timeout_result: str = "model_timeout"):
    started = time.perf_counter()
    span = {"name": name, "result": "ok"}
    request.state.backend_spans.append(span)
    try:
        yield span
    except asyncio.CancelledError:
        span["result"] = "cancelled"
        raise
    except TimeoutError:
        span["result"] = timeout_result
        raise
    except ModelFailure as error:
        span["result"] = model_error(error)
        raise
    except ValidationError:
        span["result"] = "invalid_model_output"
        raise
    except Exception:
        span["result"] = "model_backend_error"
        raise
    finally:
        span["duration_ms"] = round((time.perf_counter() - started) * 1000, 2)


class RequestTelemetry:
    def __init__(self, app, version: str, limit: int):
        self.app = app
        self.version = version
        self.limit = limit

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = time.perf_counter()
        state = scope.setdefault("state", {})
        state["request_id"] = uuid.uuid4().hex
        state["backend_spans"] = []
        input_bytes = output_bytes = 0
        status = 500
        response_started = False

        async def capture(message):
            nonlocal status, output_bytes, response_started
            if message["type"] == "http.response.start":
                response_started = True
                status = message["status"]
                message.setdefault("headers", []).append((b"x-request-id", state["request_id"].encode()))
            if message["type"] == "http.response.body":
                output_bytes += len(message.get("body", b""))
            await send(message)

        try:
            if scope["method"] == "POST" and scope["path"] == "/ask":
                body = bytearray()
                while True:
                    message = await receive()
                    if message["type"] == "http.disconnect":
                        status = 499
                        state["error"] = "client_disconnected"
                        return
                    chunk = message.get("body", b"")
                    input_bytes += len(chunk)
                    if input_bytes > self.limit:
                        state["error"] = "body_limit"
                        response = JSONResponse({"error": "body_limit", "request_id": state["request_id"]}, 413)
                        await response(scope, receive, capture)
                        return
                    body.extend(chunk)
                    if not message.get("more_body"):
                        break

                async def replay():
                    if not state.get("body_consumed"):
                        state["body_consumed"] = True
                        return {"type": "http.request", "body": bytes(body), "more_body": False}
                    return await receive()

                await self.app(scope, replay, capture)
            else:
                await self.app(scope, receive, capture)
        except asyncio.CancelledError:
            if not response_started:
                status = 499
            state["error"] = "cancelled"
            raise
        finally:
            logging.getLogger("uvicorn.error").info(json.dumps({
                "request_id": state["request_id"],
                "release_version": self.version,
                "http_status": status,
                "decision": state.get("decision"),
                "error": state.get("error"),
                "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                "inference_ms": state.get("inference_ms"),
                "backend_spans": state["backend_spans"],
                "input_bytes": input_bytes,
                "output_bytes": output_bytes,
            }))


def create_app(manifest: dict | None = None, model=None) -> FastAPI:
    if manifest is None and (path := os.getenv("RELEASE_MANIFEST")):
        manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    if manifest is None:
        manifest = {"release_version": "unconfigured"}
    version = manifest["release_version"]
    timeout = float(os.getenv("MODEL_TIMEOUT_S", "90"))
    if model is None:
        model = LocalModel(os.getenv("MODEL_BASE_URL", "http://127.0.0.1:8080"), timeout)
    semaphore = asyncio.Semaphore(1)
    service = FastAPI(title="Lunar Bell Rules", version=version)
    service.add_middleware(RequestTelemetry, version=version, limit=int(os.getenv("MAX_REQUEST_BYTES", "32768")))

    def failure(request: Request, status: int, code: str, **details):
        request.state.error = code
        return JSONResponse({"error": code, "request_id": request.state.request_id, **details}, status)

    @service.exception_handler(RequestValidationError)
    async def invalid(request: Request, exception: RequestValidationError):
        fields = [{"type": item["type"], "field": ".".join(str(part) for part in item["loc"] if isinstance(part, int) or part in {"body", "question", "rules", "id", "text"})} for item in exception.errors()]
        return failure(request, 422, "invalid_input", fields=fields)

    @service.get("/health")
    async def health(request: Request):
        if version == "unconfigured":
            return failure(request, 503, "model_not_ready")
        try:
            with backend_span(request, "readiness") as span:
                if not await model.ready(manifest):
                    span["result"] = "model_not_ready"
                    return failure(request, 503, "model_not_ready")
        except Exception:
            return failure(request, 503, "model_not_ready")
        return {"status": "ready"}

    @service.get("/version")
    async def active_version():
        return {key: manifest[key] for key in ("release_version", "model_id", "prompt_version", "run_id", "registry_version") if key in manifest}

    @service.post("/ask", response_model=Answer)
    async def ask(payload: Ask, request: Request):
        if version == "unconfigured":
            return failure(request, 503, "release_not_configured")
        try:
            with backend_span(request, "queue", timeout_result="model_busy"):
                await asyncio.wait_for(semaphore.acquire(), min(2, timeout))
        except TimeoutError:
            return failure(request, 503, "model_busy")
        started = time.perf_counter()
        try:
            with backend_span(request, "inference"):
                decision = await asyncio.wait_for(model.infer(payload, manifest), timeout)
            with backend_span(request, "validation"):
                decision = Decision.model_validate(dict(decision) if isinstance(decision, Decision) else decision)
                if set(decision.rule_ids) - {rule.id for rule in payload.rules}:
                    raise ModelFailure(502, "invalid_rule_reference")
        except TimeoutError:
            return failure(request, 504, "model_timeout")
        except ValidationError:
            return failure(request, 502, "invalid_model_output")
        except ModelFailure as error:
            code = model_error(error)
            return failure(request, MODEL_ERRORS.get(code, 502), code)
        except Exception:
            return failure(request, 502, "model_backend_error")
        finally:
            request.state.inference_ms = round((time.perf_counter() - started) * 1000, 2)
            semaphore.release()
        request.state.decision = decision.status
        canonical_rules = json.dumps([rule.model_dump() for rule in payload.rules], sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return Answer(**decision.model_dump(), request_id=request.state.request_id, release_version=version, rules_digest=hashlib.sha256(canonical_rules.encode()).hexdigest())

    return service
