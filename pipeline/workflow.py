import asyncio
from importlib.metadata import version
import math
import os
from pathlib import Path
import platform
import re
import sys
import time
from urllib.parse import urlsplit

from .gate import check_cases, manual_score, prediction_digest, read_cases, score
from .io import ROOT, PipelineError, digest, file_digest, git_state, read_json, write_json


def load_snapshot(work):
    snapshot = read_json(work / "snapshot.json")
    if snapshot["fingerprint"] != digest(snapshot["identity"]):
        raise PipelineError("Snapshot fingerprint mismatch")
    return snapshot


def prepare(args):
    from app.contract import Ask, Decision
    from pydantic import ValidationError

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", args.release_version):
        raise PipelineError("Invalid release version")
    if not args.model_id.strip() or not args.runtime.strip():
        raise PipelineError("Model alias and runtime version must not be blank")
    if not 0 <= args.temperature <= 2 or not 0 <= args.seed <= 4294967295 or args.max_tokens <= 0 or args.context_size <= args.max_tokens + 32 or args.threads <= 0:
        raise PipelineError("Invalid inference parameters")
    weights = args.weights.resolve(strict=True)
    if not weights.is_file() or not weights.stat().st_size:
        raise PipelineError("Weights must be a nonempty regular file")
    base_url = os.getenv("MODEL_BASE_URL", "http://127.0.0.1:8080").rstrip("/")
    parsed = urlsplit(base_url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise PipelineError("MODEL_BASE_URL must be an HTTP(S) URL without credentials, query or fragment")
    timeout = float(os.getenv("MODEL_TIMEOUT_S", "90"))
    max_request_bytes = int(os.getenv("MAX_REQUEST_BYTES", "32768"))
    if not math.isfinite(timeout) or timeout <= 0 or max_request_bytes <= 0:
        raise PipelineError("Invalid model timeout or request size limit")
    eval_path = ROOT / "eval/final-v1.jsonl"
    cases = read_cases(eval_path)
    for case in cases:
        try:
            Ask.model_validate(case["input"])
        except ValidationError:
            if case["http_status"] == 200:
                raise PipelineError(f"Invalid Ask for {case['id']}") from None
        else:
            if case["http_status"] == 422:
                raise PipelineError(f"Expected invalid Ask for {case['id']}")
    rules = {}
    for name in ("v1.json", "v2.json"):
        path = ROOT / "rules" / name
        items = read_json(path)
        Ask.model_validate({"question": "Snapshot validation", "rules": items})
        rules[name] = {"sha256": file_digest(path), "rules": items}
    prompt_path = ROOT / "prompts" / f"{args.prompt}.txt"
    prompt = prompt_path.read_text(encoding="utf-8")
    if not prompt.strip():
        raise PipelineError("Prompt is blank")
    model_metadata = read_json(args.model_metadata) if args.model_metadata else {}
    if not isinstance(model_metadata, dict):
        raise PipelineError("Model metadata must be a JSON object")
    weights_sha256 = file_digest(weights)
    if model_metadata.get("sha256", weights_sha256) != weights_sha256:
        raise PipelineError("Weights do not match model metadata")
    runtime = {"llama_server": args.runtime, "threads": args.threads, "timeout_s": timeout,
               "max_request_bytes": max_request_bytes, "python": platform.python_version(),
               "packages": {name: version(name) for name in ("fastapi", "pydantic", "httpx", "mlflow")}}
    manifest = {"release_version": args.release_version, "prompt_version": args.prompt, "prompt": prompt,
                "model_id": args.model_id, "seed": args.seed, "max_tokens": args.max_tokens,
                "temperature": args.temperature, "context_size": args.context_size}
    schema = Decision.model_json_schema()
    identity = {"git": git_state(), "manifest": manifest, "runtime": runtime, "model_metadata": model_metadata,
                "eval_sha256": file_digest(eval_path), "cases_sha256": digest(cases),
                "rules_sha256": {name: data["sha256"] for name, data in rules.items()},
                "rule_content_sha256": digest(rules), "prompt_sha256": file_digest(prompt_path),
                "weights_sha256": weights_sha256, "decision_schema_sha256": digest(schema)}
    snapshot = {"identity": identity, "fingerprint": digest(identity), "cases": cases, "rules": rules, "schema": schema,
                "command": ["python", "-m", "pipeline", *sys.argv[1:]],
                "local": {"weights": str(weights), "base_url": base_url}}
    path = args.work_dir / "snapshot.json"
    if path.exists():
        previous = load_snapshot(args.work_dir)
        if previous["fingerprint"] != snapshot["fingerprint"] or previous["local"] != snapshot["local"]:
            raise PipelineError("Work directory already contains a different snapshot")
        verify_snapshot(previous)
    else:
        write_json(path, snapshot)
    return path


def verify_snapshot(snapshot):
    identity = snapshot["identity"]
    for key, value in (("cases_sha256", snapshot["cases"]), ("rule_content_sha256", snapshot["rules"]),
                       ("decision_schema_sha256", snapshot["schema"])):
        if identity[key] != digest(value):
            raise PipelineError(f"Snapshot mismatch: {key}")
    return check_cases(snapshot["cases"])


class ObservedModel:
    def __init__(self, model):
        self.model = model
        self.calls = 0
        self.inference_ms = None

    async def ready(self, manifest):
        return await self.model.ready(manifest)

    async def infer(self, request, manifest):
        self.calls += 1
        started = time.perf_counter()
        try:
            return await self.model.infer(request, manifest)
        finally:
            self.inference_ms = round((time.perf_counter() - started) * 1000, 3)


async def infer(snapshot, cases):
    import httpx
    from app.main import create_app
    from app.model import LocalModel

    manifest = snapshot["identity"]["manifest"]
    runtime = snapshot["identity"]["runtime"]
    model = ObservedModel(LocalModel(snapshot["local"]["base_url"], timeout=runtime["timeout_s"]))
    os.environ["MODEL_TIMEOUT_S"] = str(runtime["timeout_s"])
    os.environ["MAX_REQUEST_BYTES"] = str(runtime["max_request_bytes"])
    app = create_app(manifest=manifest, model=model)
    rows = []
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app, raise_app_exceptions=False), base_url="http://evaluation.local") as client:
        if (await client.get("/health")).status_code != 200:
            raise PipelineError("Model backend is not ready with the prepared alias")
        for case in cases:
            model.calls = 0
            model.inference_ms = None
            started = time.perf_counter()
            response = await client.post("/ask", json=case["input"])
            elapsed = round((time.perf_counter() - started) * 1000, 3)
            try:
                payload = response.json()
            except ValueError:
                payload = {}
            decision = None
            if response.status_code == 200:
                decision = {key: value for key, value in payload.items() if key not in ("release_version", "request_id", "rules_digest")}
            rows.append({"id": case["id"], "http_status": response.status_code, "decision": decision,
                         "model_calls": model.calls, "error": payload.get("error"), "latency_ms": elapsed,
                         "inference_ms": model.inference_ms})
    return rows


def summarize(cases, rows):
    report = score(cases, rows)
    latencies = sorted(row["latency_ms"] for row in rows)
    report["metrics"].update({"latency_ms_p50": latencies[math.ceil(len(latencies) * 0.50) - 1],
                              "latency_ms_p95": latencies[math.ceil(len(latencies) * 0.95) - 1],
                              "http_5xx": sum(row["http_status"] >= 500 for row in rows)})
    return report


def evaluate(work, preview=False):
    from .tracking import track_evaluation

    snapshot = load_snapshot(work)
    cases = verify_snapshot(snapshot)
    path = work / ("preview.json" if preview else "evaluation.json")
    mode = "preview" if preview else "real"
    if path.exists():
        report = verify_evaluation(path, snapshot, cases, mode)
    else:
        identity = snapshot["identity"]
        if git_state() != identity["git"]:
            raise PipelineError("Git state changed since prepare; use a new work directory")
        if file_digest(Path(snapshot["local"]["weights"])) != identity["weights_sha256"]:
            raise PipelineError("Weights changed since prepare")
        rows = asyncio.run(infer(snapshot, cases))
        report = {"mode": mode, "fingerprint": snapshot["fingerprint"], "eval_sha256": identity["eval_sha256"],
                  "predictions_sha256": prediction_digest(rows), "predictions": rows, **summarize(cases, rows)}
        write_json(path, report)
    if preview:
        template = work / "rubric-template.json"
        if not template.exists():
            write_json(template, {"predictions_sha256": report["predictions_sha256"],
                                  "ratings": {case["id"]: None for case in cases if case["http_status"] == 200}})
    else:
        track_evaluation(work, snapshot, report)
    return path


def verify_evaluation(path, snapshot, cases, mode="real"):
    report = read_json(path)
    rows = report["predictions"]
    expected = {"mode": mode, "fingerprint": snapshot["fingerprint"], "eval_sha256": snapshot["identity"]["eval_sha256"],
                "predictions_sha256": prediction_digest(rows), "predictions": rows, **summarize(cases, rows)}
    if report != expected:
        raise PipelineError("Evaluation does not match its snapshot or scores")
    return report


def gate_report(work, rubric_path):
    snapshot = load_snapshot(work)
    cases = verify_snapshot(snapshot)
    evaluation = verify_evaluation(work / "evaluation.json", snapshot, cases)
    from .tracking import tracked_run

    run_id = tracked_run(work, evaluation)
    rubric_hash = None
    rubric = None
    manual = None
    errors = []
    if not evaluation["passed"]:
        errors.append("Automatic gate failed")
    elif rubric_path is None:
        errors.append("A bound manual rubric is required")
    else:
        try:
            rubric = read_json(rubric_path)
            rubric_hash = digest(rubric)
            manual = manual_score(cases, rubric, evaluation["predictions_sha256"])
            if not manual["passed"]:
                errors.append("Manual gate failed")
        except (ValueError, OSError) as error:
            errors.append(str(error))
    report = {"mode": "real", "passed": not errors, "errors": errors,
              "snapshot_sha256": digest(snapshot), "evaluation_sha256": digest(evaluation),
              "predictions_sha256": evaluation["predictions_sha256"], "fingerprint": snapshot["fingerprint"],
              "rubric_sha256": rubric_hash, "run_id": run_id,
              "automatic": {key: evaluation[key] for key in ("passed", "metrics", "cases")}, "manual": manual}
    return snapshot, report, rubric


def validate(work, rubric_path):
    from .tracking import log_gate

    _, report, rubric = gate_report(work, rubric_path)
    write_json(work / "gate.json", report)
    log_gate(work, report, rubric)
    return report


def replay(eval_path, predictions):
    cases = read_cases(eval_path)
    data = read_json(predictions)
    if isinstance(data, dict) and data.get("eval_sha256") != file_digest(eval_path):
        raise PipelineError("Predictions refer to a different eval dataset")
    rows = data["predictions"] if isinstance(data, dict) else data
    predictions_sha256 = prediction_digest(rows)
    if isinstance(data, dict) and data.get("predictions_sha256") != predictions_sha256:
        raise PipelineError("Predictions hash mismatch")
    return {"mode": "replay", "predictions_sha256": predictions_sha256, **score(cases, rows)}
