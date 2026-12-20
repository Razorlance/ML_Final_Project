import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .io import ROOT, PipelineError, digest, exclusive, file_digest, git_state, read_json, write_json
from .tracking import REGISTRY_MODEL, client, verify_run
from .workflow import gate_report


def runtime_manifest(snapshot, gate):
    identity = snapshot["identity"]
    return {**identity["manifest"], "run_id": gate["run_id"], "release_fingerprint": snapshot["fingerprint"],
            "metadata": {"git": identity["git"], "runtime": identity["runtime"], "model": identity["model_metadata"],
                         **{key: identity[key] for key in ("eval_sha256", "rules_sha256", "prompt_sha256", "weights_sha256", "decision_schema_sha256")},
                         "predictions_sha256": gate["predictions_sha256"], "rubric_sha256": gate["rubric_sha256"],
                         "gate_sha256": digest(gate)}}


def register(tracker, manifest, snapshot, artifact_uri):
    import mlflow
    from mlflow.exceptions import MlflowException
    from .pyfunc import LunarBellModel

    run_id = manifest["run_id"]
    fingerprint = snapshot["fingerprint"]
    try:
        tracker.get_registered_model(REGISTRY_MODEL)
    except MlflowException as error:
        if error.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        try:
            tracker.create_registered_model(REGISTRY_MODEL)
        except MlflowException as conflict:
            if conflict.error_code != "RESOURCE_ALREADY_EXISTS":
                raise
    existing = []
    token = None
    while True:
        versions = tracker.search_model_versions(f"name = '{REGISTRY_MODEL}'", page_token=token)
        existing.extend(item for item in versions if item.tags.get("release_fingerprint") == fingerprint)
        token = versions.token
        if not token:
            break
    if len(existing) > 1:
        raise PipelineError("Multiple Registry versions found for the release fingerprint")
    if existing:
        return existing[0]

    with TemporaryDirectory() as folder:
        temp = Path(folder)
        model_dir = temp / "model"
        write_json(temp / "manifest.json", manifest)
        write_json(temp / "schema.json", snapshot["schema"])
        packages = snapshot["identity"]["runtime"]["packages"]
        mlflow.pyfunc.save_model(path=str(model_dir), python_model=LunarBellModel(),
                                 artifacts={"manifest": str(temp / "manifest.json"), "schema": str(temp / "schema.json")},
                                 code_paths=[str(ROOT / "pipeline"), str(ROOT / "app")],
                                 pip_requirements=[f"{name}=={version}" for name, version in packages.items()])
        tracker.log_artifacts(run_id, str(model_dir), "model")
    return tracker.create_model_version(REGISTRY_MODEL, source=f"{artifact_uri.rstrip('/')}/model", run_id=run_id,
                                        tags={"release_fingerprint": fingerprint, "release_version": manifest["release_version"]})


def publish(work, release_dir, rubric_path):
    snapshot, gate, _ = gate_report(work, rubric_path)
    if not gate["passed"] or not (work / "gate.json").is_file() or read_json(work / "gate.json") != gate:
        raise PipelineError("Publish requires the passing live gate for this snapshot, evaluation and rubric")
    git = snapshot["identity"]["git"]
    if git["dirty"] or git != git_state():
        raise PipelineError("Publish requires the same clean Git checkout used in prepare")
    if file_digest(Path(snapshot["local"]["weights"])) != snapshot["identity"]["weights_sha256"]:
        raise PipelineError("Weights changed since prepare")
    manifest = runtime_manifest(snapshot, gate)
    release_dir.mkdir(parents=True, exist_ok=True)
    with exclusive(release_dir / ".publish.lock"):
        destination = release_dir / manifest["release_version"] / "manifest.json"
        if destination.exists():
            if read_json(destination).get("release_fingerprint") != snapshot["fingerprint"]:
                raise PipelineError("Release version is already assigned to a different fingerprint")
            return destination
        tracker = client()
        run = tracker.get_run(gate["run_id"])
        evaluation = read_json(work / "evaluation.json")
        verify_run(run, snapshot, evaluation)
        if run.info.status != "FINISHED" or run.data.tags.get("lunar_bell.release_gate") != "pass":
            raise PipelineError("MLflow run is not finished with a passing release gate")
        artifact = tracker.download_artifacts(run.info.run_id, "evaluation.json")
        if digest(read_json(Path(artifact))) != gate["evaluation_sha256"]:
            raise PipelineError("MLflow evaluation hash mismatch")
        gate_artifact = tracker.download_artifacts(run.info.run_id, f"gates/{digest(gate)}/gate.json")
        rubric_artifact = tracker.download_artifacts(run.info.run_id, f"gates/{digest(gate)}/rubric.json")
        if digest(read_json(Path(gate_artifact))) != digest(gate) or digest(read_json(Path(rubric_artifact))) != gate["rubric_sha256"]:
            raise PipelineError("MLflow gate or rubric hash mismatch")
        registry = register(tracker, manifest, snapshot, run.info.artifact_uri)
        if registry.status != "READY":
            raise PipelineError(f"Registry version is not ready: {registry.status}")
        if registry.run_id != run.info.run_id:
            artifact = tracker.download_artifacts(registry.run_id, "model/artifacts/manifest.json")
            manifest = read_json(Path(artifact))
            if manifest.get("release_fingerprint") != snapshot["fingerprint"] or manifest.get("run_id") != registry.run_id:
                raise PipelineError("Bundled Registry manifest does not match the registered release")
        manifest.update({"registry_model": REGISTRY_MODEL, "registry_version": registry.version})
        destination.parent.mkdir(parents=True, exist_ok=True)
        write_json(destination, manifest)
        destination.chmod(0o644)
        return destination
