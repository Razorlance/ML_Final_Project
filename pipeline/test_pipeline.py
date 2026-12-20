from pathlib import Path

import pytest

from app.contract import Decision
from pipeline import tracking
from pipeline.gate import manual_score, prediction_digest, read_cases, score
from pipeline.io import PipelineError, digest, file_digest, read_json, write_json
from pipeline.publish import publish, register
from pipeline.workflow import replay, summarize


@pytest.fixture
def scored_run():
    cases = read_cases(Path("eval/final-v1.jsonl"))
    rows = []
    for case in cases:
        case["facts"] = ["synthetic"] if case["facts"] else []
        status = case.get("expected_status")
        rows.append({"id": case["id"], "http_status": case["http_status"], "latency_ms": 0,
                     "model_calls": int(status is not None), "decision": {
                         "status": status, "reason": "synthetic", "rule_ids": case["required_ids"],
                         "answer": "answer" if status == "answered" else None,
                         "clarification": "clarification" if status != "answered" else None,
                         "interpretations": ["one", "two"] if status == "ambiguous" else [],
                     } if status is not None else None})
    return cases, rows


def test_automatic_threshold_and_critical_cases(scored_run):
    cases, rows = scored_run
    assert score(cases, rows)["metrics"]["valid_passed"] == 14
    misses = [row for case, row in zip(cases, rows) if case["http_status"] == 200 and not case["critical"]]
    for row in misses[:2]:
        row["http_status"] = 502
    assert score(cases, rows)["passed"]
    misses[2]["http_status"] = 502
    assert not score(cases, rows)["passed"]
    for row in misses[:3]:
        row["http_status"] = 200
    next(row for case, row in zip(cases, rows) if case["critical"])["http_status"] = 502
    assert not score(cases, rows)["passed"]


def test_invalid_inputs_must_not_call_model(scored_run):
    cases, rows = scored_run
    next(row for row in rows if row["http_status"] == 422)["model_calls"] = 1
    assert not score(cases, rows)["passed"]


def test_rubric_binds_semantics_not_measurement(scored_run):
    cases, rows = scored_run
    fingerprint = prediction_digest(rows)
    rows[0]["latency_ms"] = 100
    rows[0]["request_id"] = "new"
    assert prediction_digest(list(reversed(rows))) == fingerprint
    ratings = {case["id"]: "correct" for case in cases if case["http_status"] == 200}
    rubric = {"predictions_sha256": fingerprint, "ratings": ratings}
    assert manual_score(cases, rubric, fingerprint)["passed"]
    ratings[next(case["id"] for case in cases if case["critical"])] = "partial"
    assert not manual_score(cases, rubric, fingerprint)["passed"]
    rows[0]["decision"]["reason"] = "changed"
    with pytest.raises(PipelineError, match="does not match"):
        manual_score(cases, rubric, prediction_digest(rows))


def test_replay_cannot_publish(tmp_path, scored_run):
    from pipeline.io import canonical

    cases, rows = scored_run
    eval_path = tmp_path / "eval.jsonl"
    eval_path.write_bytes(b"\n".join(map(canonical, cases)))
    schema = Decision.model_json_schema()
    identity = {"cases_sha256": digest(cases), "rule_content_sha256": digest({}),
                "decision_schema_sha256": digest(schema), "eval_sha256": file_digest(eval_path)}
    snapshot = {"identity": identity, "fingerprint": digest(identity), "schema": schema, "cases": cases, "rules": {}}
    report = {"mode": "replay", "fingerprint": snapshot["fingerprint"], "eval_sha256": identity["eval_sha256"],
              "predictions_sha256": prediction_digest(rows), "predictions": rows, **summarize(cases, rows)}
    write_json(tmp_path / "snapshot.json", snapshot)
    write_json(tmp_path / "evaluation.json", report)
    assert replay(eval_path, tmp_path / "evaluation.json")["passed"]
    with pytest.raises(PipelineError, match="does not match"):
        publish(tmp_path, tmp_path / "releases", None)
    assert not (tmp_path / "releases").exists()


def test_registry_deduplicates_fingerprint(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    tracker = tracking.client()
    experiment = tracking.experiment(tracker)
    run = tracker.create_run(experiment)
    snapshot = {"fingerprint": "test-only", "schema": Decision.model_json_schema(), "identity": {"runtime": {"packages": {}}}}
    manifest = {"run_id": run.info.run_id, "release_version": "test-only"}
    first = register(tracker, manifest, snapshot, run.info.artifact_uri)
    second_run = tracker.create_run(experiment)
    second = register(tracker, {**manifest, "run_id": second_run.info.run_id}, snapshot, second_run.info.artifact_uri)
    assert second.version == first.version
    assert second.run_id == first.run_id
    path = Path(tracker.download_artifacts(first.run_id, "model/artifacts/manifest.json"))
    assert read_json(path) == manifest
    loaded = mlflow.pyfunc.load_model(first.source, suppress_warnings=True)
    assert loaded.unwrap_python_model().manifest == manifest
