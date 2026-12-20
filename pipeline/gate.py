import json
import re
from collections import Counter

from .io import PipelineError, digest


STATUSES = {"answered": 6, "gap": 4, "ambiguous": 4}
RATINGS = {"correct", "partial", "incorrect"}


def strings(value):
    return isinstance(value, list) and all(isinstance(item, str) and item.strip() for item in value)


def read_cases(path):
    return check_cases([json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()])


def check_cases(cases):
    counts = Counter()
    ids = set()
    for row in cases:
        if not isinstance(row, dict):
            raise PipelineError("Each eval row must be a JSON object")
        case_id = row.get("id")
        if not isinstance(case_id, str) or not case_id.strip() or case_id in ids:
            raise PipelineError("Eval IDs must be nonempty and unique")
        ids.add(case_id)
        if not isinstance(row.get("category"), str) or not row["category"].strip() or "input" not in row:
            raise PipelineError(f"Missing category or input: {case_id}")
        status = row.get("expected_status")
        code = row.get("http_status")
        if type(code) is not int or (code == 200 and status not in STATUSES) or (code != 200 and (code not in (413, 422) or status is not None)):
            raise PipelineError(f"Invalid expected status: {case_id}")
        if type(row.get("critical")) is not bool or not all(strings(row.get(key)) for key in ("required_ids", "allowed_ids", "facts")):
            raise PipelineError(f"Invalid scoring criteria: {case_id}")
        for pattern in row["facts"]:
            re.compile(pattern)
        allowed = set(row["allowed_ids"])
        if not set(row["required_ids"]) <= allowed:
            raise PipelineError(f"Required IDs must be allowed: {case_id}")
        if code == 200:
            request_ids = {rule["id"] for rule in row["input"]["rules"]}
            if not allowed <= request_ids:
                raise PipelineError(f"Allowed IDs must exist in the input: {case_id}")
        counts[status] += 1
    if counts != {**STATUSES, None: 2} or sum(row["critical"] and row["http_status"] == 200 for row in cases) != 5:
        raise PipelineError("Expected 6 answered, 4 gap, 4 ambiguous, 2 invalid and 5 critical valid cases")
    return cases


def prediction_digest(rows):
    return digest([{key: row[key] for key in ("id", "http_status", "decision", "model_calls")} for row in sorted(rows, key=lambda row: row["id"])])


def score_case(case, row):
    if row["http_status"] != case["http_status"]:
        return ["http_status"]
    if case["http_status"] != 200:
        return [] if row["model_calls"] == 0 and row["decision"] is None else ["invalid_input_called_model_or_returned_decision"]
    from app.contract import Decision
    from pydantic import ValidationError

    try:
        decision = Decision.model_validate(row["decision"])
    except ValidationError:
        return ["decision_schema"]
    errors = []
    if decision.status != case["expected_status"]:
        errors.append("status")
    rule_ids = set(decision.rule_ids)
    if not set(case["required_ids"]) <= rule_ids <= set(case["allowed_ids"]):
        errors.append("rule_ids")
    text = "\n".join(value for value in (decision.reason, decision.answer, decision.clarification) if value)
    if not all(re.search(pattern, text) for pattern in case["facts"]):
        errors.append("facts")
    if row["model_calls"] != 1:
        errors.append("model_calls")
    return errors


def score(cases, rows):
    by_id = {row["id"]: row for row in rows}
    if set(by_id) != {case["id"] for case in cases} or len(by_id) != len(rows):
        raise PipelineError("Predictions must contain one row per eval ID")
    results = []
    for case in cases:
        row = by_id[case["id"]]
        errors = score_case(case, row)
        results.append({"id": case["id"], "category": case["category"], "valid": case["http_status"] == 200,
                        "critical": case["critical"], "passed": not errors, "errors": errors,
                        "expected_status": case.get("expected_status"), "expected_http": case["http_status"],
                        "actual_http": row["http_status"]})
    valid = [item for item in results if item["valid"]]
    invalid = [item for item in results if not item["valid"]]
    critical = [item for item in results if item["critical"]]
    metrics = {"valid_passed": sum(item["passed"] for item in valid), "valid_total": len(valid),
               "invalid_passed": sum(item["passed"] for item in invalid), "invalid_total": len(invalid),
               "critical_passed": sum(item["passed"] for item in critical), "critical_total": len(critical)}
    metrics["strict_pass_rate"] = metrics["valid_passed"] / len(valid)
    passed = metrics["valid_passed"] >= 12 and all(item["passed"] for item in invalid + critical)
    return {"passed": passed, "metrics": metrics, "cases": results}


def manual_score(cases, rubric, predictions_sha256):
    if not isinstance(rubric, dict) or rubric.get("predictions_sha256") != predictions_sha256:
        raise PipelineError("Rubric predictions_sha256 does not match this run")
    valid = [case for case in cases if case["http_status"] == 200]
    ratings = rubric.get("ratings")
    if not isinstance(ratings, dict) or set(ratings) != {case["id"] for case in valid}:
        raise PipelineError("Rubric must rate all and only valid cases")
    if any(not isinstance(value, str) or value not in RATINGS for value in ratings.values()):
        raise PipelineError("Rubric ratings must be correct, partial, or incorrect")
    correct = sum(value == "correct" for value in ratings.values())
    critical_failed = [case["id"] for case in valid if case["critical"] and ratings[case["id"]] != "correct"]
    return {"passed": correct >= 12 and not critical_failed, "correct": correct, "total": len(valid),
            "critical_failed": critical_failed}
