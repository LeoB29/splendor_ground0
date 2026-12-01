"""Run the candidate trainer qualification once, on the independently approved candidate stage.

Mirrors PREP/training/actual_qualification01 (25 Nov, about 45 s): the same engineering inputs,
CPU, clock allowance and model flag, the original cycle release, and a new single-use folder.
It never runs a scientific fit. Run from the repository root:
  dry run : python -B -m tools.splendorust_cycle2_downstream_20261129.qualify --dry-run
            (checks the UNSIGNED candidate qualification contract; publishes nothing)
  run     : python -B -m tools.splendorust_cycle2_downstream_20261129.qualify --stage <freeze.json> --sha256 <sha>
"""
import argparse
import json
from pathlib import Path

from tools.splendorust_cycle2_20261125 import common as c
from . import prepare, training_execution
from .handover import PREVIOUS
from .inventory import require_candidate_sources


FOLDER = c.PREP / "training/downstream_c201_01/actual_qualification01"
ORIGINAL = c.PREP / "training/actual_qualification01/request.json"
UNSIGNED = prepare.DEST / "training/qualification_contract.json"


def arguments(stage):
    """Exact original qualification call, checked against a candidate stage contract."""
    old = c.read(ORIGINAL)
    release = c.read(PREVIOUS / "driver_request.json")["release"]
    mode = dict(component="training", mode="qualification", model=True,
                seconds=old["local"]["seconds"], cpus=old["cpus"])
    c.require(old["component"] == "training" and old["mode"] == "qualification" and old["model"] is True and
              old["release"] == release and old["plan"] == c.artifact(c.PLAN) and mode in stage["allowed_modes"],
              "Same mode, CPU, allowance, plan and original release as the accepted 25 Nov qualification")
    require_candidate_sources(stage)
    c.require(not FOLDER.exists(), "Single-use candidate qualification folder")
    return dict(plan_item=c.artifact(c.PLAN), release=release, inputs=old["inputs"], **mode)


def dry_run():
    stage = c.read(UNSIGNED)
    c.require("independent_review" not in stage, "Dry run uses the unsigned candidate contract only")
    training_execution.check_release(c.read(PREVIOUS / "driver_request.json")["release"], c.read(c.PLAN))
    call = arguments(stage)
    for name, item in call["inputs"].items():
        for value in (item if type(item) is list else [item]):
            for bound in ([value["document"]] if "document" in value else [value]):
                c.verify(bound)
    return dict(folder=FOLDER.relative_to(c.ROOT).as_posix(), unsigned_contract=c.artifact(UNSIGNED),
                **{k: v for k, v in call.items() if k not in ("inputs", "release")},
                inputs=sorted(call["inputs"]), engineering_games=len(call["inputs"]["engineering_games"]))


def run(stage_item):
    training_execution.validate_stage(stage_item, c.artifact(c.PLAN))
    prepare.reviewed(stage_item, UNSIGNED, training_execution)
    stage = training_execution.read_bound(stage_item)
    c.require(stage["purpose"] == "qualification", "Qualification stage only; never the scientific fit")
    out = training_execution.run_stage(FOLDER, stage_item=stage_item, **arguments(stage))
    return dict(status=out["status"], execution=out.get("execution"), folder=FOLDER.relative_to(c.ROOT).as_posix())


if __name__ == "__main__":
    from tools import future_training_rules_20261021 as guard
    guard.verify_runtime_sources()
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--stage")
    parser.add_argument("--sha256")
    args = parser.parse_args()
    if args.dry_run:
        print(json.dumps(dry_run(), indent=1))
        raise SystemExit(0)
    item = c.artifact(Path(args.stage).absolute())
    c.require(item["sha256"] == args.sha256, "Exact independently approved qualification stage")
    result = run(item)
    print(json.dumps(result, indent=1))
    raise SystemExit(0 if result["status"] == "passed" else 1)
