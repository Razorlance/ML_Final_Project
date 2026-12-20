import hashlib
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
import subprocess
import sys

from airflow.decorators import dag, task
from airflow.operators.python import get_current_context


ROOT = Path(__file__).resolve().parent.parent
REQUIRED = {"release_version", "prompt", "model_id", "weights", "runtime"}
OPTIONAL = {"model_metadata", "seed", "max_tokens", "temperature", "context_size", "threads"}


def repository():
    return Path(os.getenv("PIPELINE_REPO_ROOT", str(ROOT))).resolve()


def artifact_root():
    return Path(os.getenv("PIPELINE_ARTIFACT_DIR", str(repository() / ".runtime" / "pipeline"))).resolve()


def run(stage, directory, *flags):
    python = os.getenv("PIPELINE_PYTHON", sys.executable)
    subprocess.run([python, "-m", "pipeline", stage, "--work-dir", directory, *flags], cwd=repository(), check=True)


def rubric_flags():
    rubric = (get_current_context()["dag_run"].conf or {}).get("rubric")
    if rubric is None:
        return []
    if not isinstance(rubric, str) or not rubric.strip():
        raise ValueError("rubric must be the path to a rubric JSON file")
    return [f"--rubric={rubric}"]


@dag(dag_id="lunar_bell_release", schedule=None, start_date=datetime(2025, 1, 1, tzinfo=timezone.utc),
     catchup=False, max_active_runs=1, default_args={"retries": 1, "retry_delay": timedelta(seconds=5)})
def release_workflow():
    @task(task_id="prepare")
    def prepare_stage():
        dag_run = get_current_context()["dag_run"]
        conf = dag_run.conf or {}
        if not REQUIRED <= conf.keys() or conf.keys() - (REQUIRED | OPTIONAL | {"rubric"}):
            raise ValueError(f"Required DAG conf keys: {', '.join(sorted(REQUIRED))}; optional keys: {', '.join(sorted(OPTIONAL | {'rubric'}))}")
        flags = []
        for key in sorted(conf.keys() - {"rubric"}):
            value = conf[key]
            if type(value) not in (str, int, float) or not str(value).strip():
                raise ValueError(f"Invalid DAG conf value for {key}")
            flags.append(f"--{key.replace('_', '-')}={value}")
        run_key = hashlib.sha256(dag_run.run_id.encode()).hexdigest()
        directory = str(artifact_root() / "runs" / run_key)
        run("prepare", directory, *flags)
        return directory

    @task(task_id="evaluate")
    def evaluate_stage(directory):
        run("evaluate", directory)
        return directory

    @task(task_id="validate")
    def validate_stage(directory):
        run("validate", directory, *rubric_flags())
        return directory

    @task(task_id="publish")
    def publish_stage(directory):
        run("publish", directory, "--release-dir", str(artifact_root() / "releases"), *rubric_flags())

    publish_stage(validate_stage(evaluate_stage(prepare_stage())))


lunar_bell_release = release_workflow()
