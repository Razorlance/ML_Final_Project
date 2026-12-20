import httpx
from pydantic import ValidationError

from app.contract import Ask, Decision


class ModelFailure(Exception):
    def __init__(self, status_code: int, code: str):
        super().__init__(code)
        self.status_code = status_code
        self.code = code


class LocalModel:
    def __init__(self, base_url: str, timeout: float):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    async def ready(self, manifest: dict) -> bool:
        try:
            async with httpx.AsyncClient(base_url=self.base_url, timeout=min(5, self.timeout), trust_env=False) as client:
                health = await client.get("/health")
                if health.status_code != 200:
                    return False
                models = (await client.get("/v1/models")).raise_for_status().json()["data"]
                return any(model["id"] == manifest["model_id"] for model in models)
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            return False

    async def infer(self, request: Ask, manifest: dict) -> Decision:
        messages = [
            {"role": "system", "content": manifest["prompt"]},
            {"role": "user", "content": request.model_dump_json()},
        ]
        schema = Decision.model_json_schema()
        properties = schema["properties"]
        schema["properties"] = {field: properties[field] for field in ("reason", "rule_ids", "status", "answer", "clarification", "interpretations")}
        schema["properties"]["rule_ids"]["items"]["enum"] = [rule.id for rule in request.rules]
        try:
            async with httpx.AsyncClient(base_url=self.base_url, timeout=self.timeout, trust_env=False) as client:
                template = (await client.post("/apply-template", json={"messages": messages})).raise_for_status().json()
                tokens = (await client.post("/tokenize", json={"content": template["prompt"], "add_special": True, "parse_special": True})).raise_for_status().json()["tokens"]
                if len(tokens) + manifest["max_tokens"] + 32 > manifest.get("context_size", 4096):
                    raise ModelFailure(422, "context_limit")
                response = await client.post("/v1/chat/completions", json={
                    "model": manifest["model_id"],
                    "messages": messages,
                    "temperature": manifest["temperature"],
                    "seed": manifest["seed"],
                    "max_tokens": manifest["max_tokens"],
                    "response_format": {"type": "json_schema", "json_schema": {"name": "decision", "schema": schema}},
                })
                data = response.raise_for_status().json()
                if data.get("model") != manifest["model_id"]:
                    raise ModelFailure(503, "model_mismatch")
                choice = data["choices"][0]
                if choice["finish_reason"] != "stop":
                    raise ModelFailure(502, "incomplete_model_output")
                return Decision.model_validate_json(choice["message"]["content"])
        except httpx.TimeoutException as error:
            raise ModelFailure(504, "model_timeout") from error
        except httpx.HTTPStatusError as error:
            if error.response.status_code >= 500:
                raise ModelFailure(503, "model_unavailable") from error
            raise ModelFailure(502, "model_protocol_error") from error
        except httpx.RequestError as error:
            raise ModelFailure(503, "model_unavailable") from error
        except (ValidationError, ValueError, KeyError, IndexError, TypeError, AttributeError) as error:
            raise ModelFailure(502, "invalid_model_output") from error
