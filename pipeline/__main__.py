import argparse
import json
import sys
from pathlib import Path

from .io import PipelineError, exclusive
from .workflow import evaluate, prepare, replay, validate


def parser():
    argp = argparse.ArgumentParser(prog="python -m pipeline", description="Evaluate and publish Lunar Bell releases")
    commands = argp.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("prepare", help="Snapshot the checked-out eval, rules and prompt with model metadata")
    setup.add_argument("--work-dir", type=Path, required=True)
    setup.add_argument("--release-version", required=True)
    setup.add_argument("--prompt", choices=("p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "regression"), required=True)
    setup.add_argument("--model-id", required=True, help="llama-server alias")
    setup.add_argument("--weights", type=Path, required=True)
    setup.add_argument("--runtime", required=True, help="llama-server version or build identifier")
    setup.add_argument("--model-metadata", type=Path, help="Optional JSON object describing weights source and license")
    setup.add_argument("--seed", type=int, default=42)
    setup.add_argument("--max-tokens", type=int, default=512)
    setup.add_argument("--temperature", type=float, default=0)
    setup.add_argument("--context-size", type=int, default=8192)
    setup.add_argument("--threads", type=int, default=4)
    for command, help_text in (("preview", "Run inference for manual review without recording a release evaluation"),
                               ("evaluate", "Run live inference and record an MLflow run")):
        stage = commands.add_parser(command, help=help_text)
        stage.add_argument("--work-dir", type=Path, required=True)
    gate = commands.add_parser("validate", help="Enforce the release gate or replay the offline contract gate")
    gate.add_argument("--work-dir", type=Path)
    gate.add_argument("--rubric", type=Path, help="JSON with predictions_sha256 and ratings by eval ID")
    gate.add_argument("--eval", type=Path, help="Replay-only dataset path")
    gate.add_argument("--predictions", type=Path, help="Replay-only evaluation artifact or predictions array")
    release = commands.add_parser("publish", help="Register a gated live run and atomically export its release manifest")
    release.add_argument("--work-dir", type=Path, required=True)
    release.add_argument("--rubric", type=Path, required=True)
    release.add_argument("--release-dir", type=Path, required=True)
    comparison = commands.add_parser("compare", help="Compare completed live MLflow runs on the same eval snapshot")
    comparison.add_argument("--baseline-run", required=True)
    comparison.add_argument("--candidate-run", required=True)
    return argp


def execute(args):
    if args.command == "compare":
        from .tracking import compare

        return compare(args.baseline_run, args.candidate_run)
    if args.command == "validate" and (args.eval is not None or args.predictions is not None):
        if args.eval is None or args.predictions is None or args.work_dir is not None or args.rubric is not None:
            raise PipelineError("Replay requires --eval and --predictions without --work-dir or --rubric")
        return replay(args.eval, args.predictions)
    if args.work_dir is None:
        raise PipelineError("This command requires --work-dir")
    args.work_dir = args.work_dir.resolve()
    if args.command == "prepare":
        args.work_dir.mkdir(parents=True, exist_ok=True)
    with exclusive(args.work_dir / ".step.lock"):
        if args.command == "prepare":
            return {"snapshot": str(prepare(args))}
        if args.command in ("preview", "evaluate"):
            from .io import read_json

            preview = args.command == "preview"
            path = evaluate(args.work_dir, preview=preview)
            output = {"report": str(path), "metrics": read_json(path)["metrics"]}
            if preview:
                output["rubric_template"] = str(args.work_dir / "rubric-template.json")
            else:
                output["run_id"] = read_json(args.work_dir / "tracking.json")["run_id"]
            return output
        if args.command == "validate":
            return validate(args.work_dir, args.rubric)
        from .publish import publish

        return {"manifest": str(publish(args.work_dir, args.release_dir.resolve(), args.rubric))}


def main():
    args = parser().parse_args()
    try:
        result = execute(args)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"{args.command}: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("passed", True) else 1


if __name__ == "__main__":
    sys.exit(main())
