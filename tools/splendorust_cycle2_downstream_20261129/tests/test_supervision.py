from pathlib import Path
import tempfile
import time
from types import SimpleNamespace

import pytest

from tools.splendorust_cycle2_20261125 import common as c
from tools.splendorust_cycle2_downstream_20261129 import (
    binding_execution, cleanup, handover, inventory, queue, queue_launcher, training_execution, training_launcher,
)
from tools.splendorust_cycle2_live_downstream_20261129 import control, execution as live_execution, launcher, ownership
from tools.splendorust_cycle2_recovery_20261128 import job_snapshot


@pytest.fixture(scope="module")
def evidence():
    root = c.PREP / "downstream_20261129_01/test_runs"
    root.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="owned_fixture_", dir=root))


@pytest.fixture(scope="module")
def stage(evidence):
    # A detached model-free fixture is the original explicit approval-free mode.
    original = c.read(c.PREP / "live/fixture_freeze03.json")
    original.pop("independent_review", None)
    original.pop("implementation_plan", None)
    original["sources"] = inventory.candidate_sources()
    assert all(m["component"] == "fixture" and not m["model"] for m in original["allowed_modes"])
    return c.publish(evidence / "fixture_contract.json", original)


@pytest.mark.parametrize("executor", [training_execution, live_execution, binding_execution])
@pytest.mark.parametrize("mode", ["fixture_success", "fixture_failure", "fixture_exit_nonzero"])
def test_owned_workers(stage, evidence, executor, mode):
    release = c.read(handover.PREVIOUS / "driver_request.json")["release"]
    folder = evidence / executor.__name__.split(".")[-1] / mode
    out = executor.run_stage(folder, plan_item=c.artifact(c.PLAN), stage_item=stage, release=release,
                             component="fixture", mode=mode, inputs={}, model=False, seconds=120., cpus=[2])
    actual = c.read(folder / "observed_exit.json")
    assert actual["command"] == actual["observed_command"]
    assert actual["command"][4] == executor.__name__
    if mode == "fixture_success":
        assert out["status"] == "passed", actual["error"]
        assert actual["actual_exit_code"] == 0
        assert actual["custody"]["actual_job_empty"]
        executor.validate_exit(actual)
    else:
        assert out["status"] == "failed"
        assert actual["actual_exit_code"] != 0 or not actual["custody"]["clean_exit_claimed"]
        assert actual["cleanup_errors"] == []


def test_scope_and_freeze():
    for module in (training_execution, training_launcher, binding_execution, queue_launcher,
                   live_execution, launcher, control):
        assert module.JobCustody is cleanup.JobCustody
    assert queue.driver_module("training") is training_launcher
    assert queue.driver_module("live") is launcher
    assert queue.driver_module("collection").__name__.endswith("launch_recovery_c201")
    with pytest.raises(ValueError, match="complete downstream"):
        inventory.require_candidate_sources(c.read(c.PREP / "training/scientific_freeze03.json"))


def test_live_inner_job_retries_the_exact_reader(monkeypatch):
    calls = []
    def transient(self, handle):
        calls.append(handle)
        if len(calls) == 1:
            raise ValueError(job_snapshot.UNSTABLE)
        return [17]
    monkeypatch.setattr(job_snapshot.JobKernel, "members", transient)
    def observe(job, observed, *, api):
        observed["pids"] = api.members(job.handle)
    monkeypatch.setattr(cleanup.ownership, "observe_job", observe)
    observed = {}
    ownership.observe_job(SimpleNamespace(handle=8), observed)
    assert observed == {"pids": [17]} and calls == [8, 8]


def test_cleanup_uses_one_budget_and_preserves_failure(monkeypatch):
    now = [100.]
    monkeypatch.setattr(cleanup.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(cleanup.time, "time", lambda: now[0])
    boundary = SimpleNamespace(local=dict(monotonic_start=100., unix_start=100., seconds=85.),
                               release=dict(monotonic_deadline=1000., unix_deadline=1000.))
    waits = []
    class Held:
        def terminate(self):
            pass
        def empty_proof(self, *, forced, timeout):
            assert forced
            waits.append(timeout)
            now[0] += 61.
            if len(waits) == 2:
                raise RuntimeError("missing retained handle")
        def close(self):
            pass
    with pytest.raises(RuntimeError, match="missing retained handle"):
        cleanup.close_lanes([Held(), Held()], [], [], boundary, failed=True)
    assert waits == [85., 24.]

def test_cleanup_budget_has_a_floor_after_the_deadline(monkeypatch):
    now = [500.]
    monkeypatch.setattr(cleanup.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(cleanup.time, "time", lambda: now[0])
    boundary = SimpleNamespace(local=dict(monotonic_start=100., unix_start=100., seconds=85.),
                               release=dict(monotonic_deadline=1000., unix_deadline=1000.))
    budget = cleanup.CleanupBudget(boundary)
    assert budget.remaining() == cleanup.FLOOR_SECONDS == 30
    now[0] += 20.
    assert budget.remaining() == 10.
    now[0] += 20.
    assert budget.remaining() == 0.


def test_close_lanes_without_clocks_still_releases_every_handle(monkeypatch):
    now = [100.]
    monkeypatch.setattr(cleanup.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(cleanup.time, "time", lambda: now[0])
    events = []
    class Held:
        def terminate(self):
            events.append("terminate")
        def empty_proof(self, *, forced, timeout):
            events.append(("proof", forced, timeout))
            return {}
        def close(self):
            events.append("close")
    class Job:
        def close(self):
            events.append("job")
    cleanup.close_lanes([Held()], [Job()], [], lambda: None, failed=True)
    assert events == ["terminate", ("proof", True, 30.), "close", "job"]


def test_clean_live_retirement_waits_sixty_seconds():
    waits = []
    class Clean:
        def empty_proof(self, *, forced, timeout):
            waits.append((forced, timeout))
            return "proof"
    assert control.retirement_proof(Clean(), dict(services=[]), None, 0, 0) == "proof"
    assert waits == [(False, cleanup.CLEAN_SECONDS)] and cleanup.CLEAN_SECONDS == 60
