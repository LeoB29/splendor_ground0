"""Read-only admission of the finished c201 rerun collection by the successor queue."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from tools.splendorust_cycle2_20261125 import common as c
from tools.splendorust_cycle2_20261125 import reproduction_c201 as last
from tools.splendorust_cycle2_downstream_20261129 import handover, inventory, qualify, queue


@pytest.fixture(scope="module")
def closed():
    item = c.artifact(handover.COLLECTION)
    value = queue.completed_driver(item, "collection")
    assert value is not None and value["result"]["status"] == "passed"
    return item, value


def admit(item, closed):
    fake = SimpleNamespace(boundary=lambda: None, config=dict(collection_request=item))
    return queue.Coordinator.accepted_collection(fake, closed)


def changed_payload(value, **change):
    changed = deepcopy(value)
    changed["result"]["payload"].update(change)
    return changed


def test_real_c201_collection_accepted(closed):
    item, value = closed
    payload = value["result"]["payload"]
    assert value["request"]["root"] == queue.C201_ROOT
    assert admit(item, value) == dict(collection_acceptance=payload["collection_result"],
                                      collection_acceptance_exit=payload["acceptance"])


def test_receipt_mutations_stop(closed):
    item, value = closed
    payload = value["result"]["payload"]
    for change in (dict(c201_rerun_comparison=payload["c157_rerun_comparison"]),
                   dict(c201_rerun_comparison=dict(payload["c201_rerun_comparison"], sha256="0" * 64)),
                   dict(c157_rerun_comparison=payload["c201_rerun_comparison"]),
                   dict(c137_exact_reproduction=payload["c157_rerun_comparison"])):
        with pytest.raises(ValueError):
            admit(item, changed_payload(value, **change))


def test_other_collection_driver_stops(closed):
    item, value = closed
    changed = deepcopy(value)
    changed["request"]["root"] = queue.RECOVERY_ROOT
    with pytest.raises(ValueError):
        admit(item, changed)


@pytest.mark.parametrize("key,new", [("plies", last.PLIES - 1), ("status", "passed_exact_committed_prefix"),
                                     ("historical_execution", "passed"), ("fields", ["before"])])
def test_recomputed_comparison_must_equal_saved(monkeypatch, closed, key, new):
    item, value = closed
    saved = c.read(c.ROOT / queue.C201_ROOT / "c201_rerun_comparison.json")
    monkeypatch.setattr(last, "compare_batch", lambda root, boundary: dict(saved, **{key: new}))
    with pytest.raises(ValueError, match="c201"):
        admit(item, value)


def test_failed_c157_route_collection_is_never_closed():
    with pytest.raises(ValueError, match="Failed or alien driver result"):
        queue.completed_driver(c.artifact(last.PRIOR / "driver_request.json"), "collection")


def test_qualification_mirrors_the_accepted_original():
    original = c.read(qualify.ORIGINAL)
    stage = dict(c.read(c.PREP / "training/qualification_freeze03.json"))
    stage["sources"] = inventory.candidate_sources()
    call = qualify.arguments(stage)
    assert call == dict(plan_item=original["plan"], release=original["release"], inputs=original["inputs"],
                        component="training", mode="qualification", model=True,
                        seconds=original["local"]["seconds"], cpus=original["cpus"])
    with pytest.raises(ValueError):
        qualify.arguments(dict(stage, allowed_modes=[m for m in stage["allowed_modes"] if m["mode"] != "qualification"]))
    with pytest.raises(ValueError, match="complete downstream"):
        qualify.arguments(c.read(c.PREP / "training/qualification_freeze03.json"))


def test_comparison_failure_propagates(monkeypatch, closed):
    item, value = closed

    def mismatch(root, boundary):
        raise ValueError("CYCLE2: rerun move differs")
    monkeypatch.setattr(last, "compare_batch", mismatch)
    with pytest.raises(ValueError, match="rerun move differs"):
        admit(item, value)
