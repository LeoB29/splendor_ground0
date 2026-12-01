"""Read-only checks of the successor's admission of the self-stopped 29 Nov waiting queue."""
from copy import deepcopy
from pathlib import Path

import pytest

from tools.splendorust_cycle2_20261125 import common as c, execution_v4 as ex
from tools.splendorust_cycle2_20261125 import reproduction_c201 as rerun
from tools.splendorust_cycle2_downstream_20261129 import handover, inventory, prepare, queue_launcher

P = handover.PREVIOUS


@pytest.fixture(scope="module")
def records():
    exit_item = c.artifact(P / "observed_driver_exit.json")
    result_item = c.artifact(P / "driver_result.json")
    return dict(exit_record=ex.read_bound(exit_item), observer=c.read(P / "observer_result.json"),
                driver=c.read(P / "driver_release.json"), result=ex.read_bound(result_item),
                request=c.artifact(P / "driver_request.json"), observed_exit=exit_item, result_item=result_item)


@pytest.fixture(scope="module")
def old():
    return ex.read_bound(ex.read_bound(c.artifact(P / "driver_request.json"))["configuration"])


@pytest.fixture(scope="module")
def config(old):
    value = dict(old)
    del value["preserved_queue_exit"]
    value.update(predecessor_queue_request=c.artifact(P / "driver_request.json"),
                 collection_request=c.artifact(handover.COLLECTION), folders=dict(prepare.FOLDERS))
    return value


def check(r, alive=lambda _: False):
    handover.verify_self_stop(r["exit_record"], r["observer"], r["driver"], r["result"], r["request"],
                              r["observed_exit"], r["result_item"], alive)


def test_real_self_stopped_predecessor(records, config):
    check(records)
    assert handover.verify_stopped_queue(config) == records["observed_exit"]


OTHER_STOP = "ValueError: CYCLE2: Failed actual driver exit stops succession\n"


@pytest.mark.parametrize("part,key,value", [
    ("result", "status", "passed"), ("result", "payload", {}), ("result", "delegations_pending_or_complete", [{}]),
    ("result", "error", None), ("result", "error", "stop-text"), ("result", "error", "wait-text"),
    ("result", "error", "probe-text"), ("result", "identity", "other-identity"),
    ("exit_record", "result", None), ("exit_record", "actual_exit_code", 0), ("exit_record", "cleanup_errors", ["x"]),
    ("exit_record", "observed_command", []), ("exit_record", "status", "passed"),
    ("exit_record", "error", "ValueError: CYCLE2: Peak aggregate RSS limit\n"), ("exit_record", "identity", "other-identity"),
    ("observer", "status", "passed"), ("observer", "observed_exit", None), ("observer", "identity", "other-identity"),
    ("driver", "windows_job_assigned", False), ("driver", "role", "observer"), ("driver", "parent", "other-identity"),
])
def test_self_stop_mutations_stop(records, part, key, value):
    changed = deepcopy(records)
    if value == "stop-text":
        value = changed["result"]["error"].replace(handover.STOP, OTHER_STOP)
    elif value == "wait-text":
        value = changed["result"]["error"].replace(handover.WAIT, "closed = self.wait_driver(item, 'training')")
    elif value == "probe-text":
        value = changed["result"]["error"].replace("in completed_driver", "in accepted_collection")
    elif value == "other-identity":
        value = dict(pid=4, created=1.0)
    changed[part][key] = value
    with pytest.raises(ValueError):
        check(changed)


@pytest.mark.parametrize("key,value", [
    ("forced_retirement", False), ("clean_exit_claimed", True), ("actual_job_empty", False),
    ("all_job_members_accounted", False), ("cleanup_errors", ["x"]), ("status", "passed"),
    ("actual_exit_confirmed", False),
])
def test_custody_mutations_stop(records, key, value):
    changed = deepcopy(records)
    changed["exit_record"]["custody"][key] = value
    with pytest.raises(ValueError):
        check(changed)


def test_custody_accounting_mutations_stop(records):
    for mutate in (lambda proof: proof["job_accounting"].update(active=1),
                   lambda proof: proof.update(exit_codes=list(reversed(proof["exit_codes"]))),
                   lambda proof: proof.update(observed_owned_identities=proof["identities"][:1])):
        changed = deepcopy(records)
        mutate(changed["exit_record"]["custody"])
        with pytest.raises(ValueError):
            check(changed)


def test_live_predecessor_process_stops(records):
    watcher = records["driver"]["parent"]
    with pytest.raises(ValueError):
        check(records, alive=lambda x: x == watcher)
    with pytest.raises(ValueError):
        check(records, alive=lambda x: x == records["driver"]["identity"])


def test_configuration_mutations_stop(config, old):
    alien = dict(old["collection_request"])
    for change in ({"collection_request": alien}, {"collection_request": dict(alien, sha256=handover.COLLECTION_SHA)},
                   {"predecessor_queue_request": dict(config["predecessor_queue_request"], sha256="0" * 64)},
                   {"poll_seconds": 5}, {"clone_recovery_exit": dict(config["clone_recovery_exit"], bytes=1)}):
        with pytest.raises(ValueError):
            handover.verify_stopped_queue(dict(config, **change))
    reused = dict(config["folders"], training_driver=old["folders"]["training_driver"])
    with pytest.raises(ValueError, match="distinct"):
        handover.verify_stopped_queue(dict(config, folders=reused))


def test_other_waited_collection_stops(monkeypatch, config):
    record = handover.rerun.contract()
    other = dict(record, prior_request=dict(record["prior_request"], sha256="0" * 64))
    monkeypatch.setattr(handover.rerun, "contract", lambda: other)
    with pytest.raises(ValueError, match="waited on the failed c157-route collection"):
        handover.verify_stopped_queue(config)


@pytest.mark.parametrize("target", ["intents", "delegated", "collection_closed.json", "old_folder"])
def test_crossed_waiting_boundary_stops(monkeypatch, config, old, target):
    path = c.ROOT / old["folders"]["training_driver"] if target == "old_folder" else P / target
    exists = Path.exists
    monkeypatch.setattr(Path, "exists", lambda self, *a, **k: True if self == path else exists(self, *a, **k))
    with pytest.raises(ValueError, match="crossed the waiting boundary|remain unused"):
        handover.verify_stopped_queue(config)


def test_fresh_destinations_and_frozen_c201_sources():
    assert handover.SUCCESSOR == prepare.DEST / "scientific_driver"
    assert all("/downstream_c201_01/" in path for path in prepare.FOLDERS.values())
    # Before launch: the successor and its four runtime destinations are unused (DEST holds contracts).
    assert not handover.SUCCESSOR.exists() and all(not (c.ROOT / path).exists() for path in prepare.FOLDERS.values())
    frozen = c.read(rerun.PREP / "scientific_freeze01.json")["sources"]
    assert all(item in frozen for item in inventory.c201_sources())
    command = queue_launcher.command(c.artifact(P / "driver_request.json"), "driver")
    assert command[4] == "tools.splendorust_cycle2_downstream_20261129.queue"
