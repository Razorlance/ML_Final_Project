import os

from .io import PipelineError, digest, read_json, write_json


EXPERIMENT = "lunar-bell"
REGISTRY_MODEL = "lunar-bell"


def client():
    from mlflow import MlflowClient, set_tracking_uri

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5050")
    set_tracking_uri(tracking_uri)
    return MlflowClient(tracking_uri=tracking_uri)


def experiment(tracker):
    from mlflow.exceptions import MlflowException

    found = tracker.get_experiment_by_name(EXPERIMENT)
    if found is None:
        try:
            return tracker.create_experiment(EXPERIMENT)
        except MlflowException as error:
            if error.error_code != "RESOURCE_ALREADY_EXISTS":
                raise
            found = tracker.get_experiment_by_name(EXPERIMENT)
    return found.experiment_id


def run_tags(snapshot, report):
    identity = snapshot["identity"]
    return {"lunar_bell.fingerprint": snapshot["fingerprint"], "lunar_bell.eval_sha256": identity["eval_sha256"],
            "lunar_bell.predictions_sha256": report["predictions_sha256"], "lunar_bell.mode": report["mode"]}


def verify_run(run, snapshot, report):
    if any(run.data.tags.get(key) != value for key, value in run_tags(snapshot, report).items()):
        raise PipelineError("MLflow run tags do not match the evaluation")


def track_evaluation(work, snapshot, report):
    ref = work / "tracking.json"
    if ref.exists():
        tracked_run(work, report)
        return
    identity = snapshot["identity"]
    tracker = client()
    pending = work / "run.json"
    if pending.exists():
        run_id = read_json(pending)["run_id"]
        verify_run(tracker.get_run(run_id), snapshot, report)
    else:
        name = f"{identity['manifest']['prompt_version']}-{identity['manifest']['release_version']}"
        run_id = tracker.create_run(experiment(tracker), tags=run_tags(snapshot, report), run_name=name).info.run_id
        write_json(pending, {"run_id": run_id})
    manifest = identity["manifest"]
    params = {key: value for key, value in manifest.items() if key != "prompt"}
    params.update({key: value for key, value in identity["runtime"].items() if key != "packages"})
    params.update({f"version_{key}": value for key, value in identity["runtime"]["packages"].items()})
    params.update({key: identity[key] for key in ("eval_sha256", "prompt_sha256", "weights_sha256")})
    params.update({"git_sha": identity["git"]["sha"], "git_dirty": identity["git"]["dirty"]})
    for key, value in params.items():
        tracker.log_param(run_id, key, value)
    for key, value in report["metrics"].items():
        tracker.log_metric(run_id, key, value)
    tracker.log_metric(run_id, "automatic_gate_passed", int(report["passed"]))
    tracker.log_dict(run_id, {key: value for key, value in snapshot.items() if key != "local"}, "snapshot.json")
    tracker.log_artifact(run_id, str(work / "evaluation.json"))
    tracker.set_terminated(run_id)
    write_json(ref, {"run_id": run_id, "evaluation_sha256": digest(report)})


def tracked_run(work, report):
    ref = read_json(work / "tracking.json")
    if ref["evaluation_sha256"] != digest(report):
        raise PipelineError("Tracked evaluation hash mismatch")
    return ref["run_id"]


def log_gate(work, report, rubric):
    tracker = client()
    run_id = report["run_id"]
    path = f"gates/{digest(report)}"
    tracker.log_artifact(run_id, str(work / "gate.json"), path)
    if rubric is not None:
        tracker.log_dict(run_id, rubric, f"{path}/rubric.json")
    tracker.set_tag(run_id, "lunar_bell.release_gate", "pass" if report["passed"] else "fail")
    if report["manual"] is not None:
        tracker.log_metric(run_id, "manual_correct", report["manual"]["correct"])


def compare(baseline, candidate):
    tracker = client()
    runs = [tracker.get_run(run_id) for run_id in (baseline, candidate)]
    if any(run.data.tags.get("lunar_bell.mode") != "real" or run.info.status != "FINISHED" for run in runs):
        raise PipelineError("Comparison requires two completed live evaluation runs")
    dataset = runs[0].data.tags["lunar_bell.eval_sha256"]
    if baseline == candidate or dataset != runs[1].data.tags["lunar_bell.eval_sha256"]:
        raise PipelineError("Comparison requires distinct runs on the same eval snapshot")
    settings = ("weights_sha256", "model_id", "seed", "temperature", "max_tokens", "context_size", "llama_server",
                "threads", "timeout_s", "max_request_bytes")
    if any(runs[0].data.params[key] != runs[1].data.params[key] for key in settings):
        raise PipelineError("Comparison requires matching model and inference settings")
    run_data = []
    for run in runs:
        run_data.append({"run_id": run.info.run_id, "experiment_id": run.info.experiment_id,
                         "prompt_version": run.data.params["prompt_version"],
                         "metrics": run.data.metrics})
    comparison = {"eval_sha256": dataset, "baseline": run_data[0], "candidate": run_data[1],
                  "strict_pass_rate_delta": run_data[1]["metrics"]["strict_pass_rate"] - run_data[0]["metrics"]["strict_pass_rate"]}
    tracker.log_dict(candidate, comparison, f"comparisons/{baseline}.json")
    tracker.log_dict(baseline, comparison, f"comparisons/{candidate}.json")
    return comparison
