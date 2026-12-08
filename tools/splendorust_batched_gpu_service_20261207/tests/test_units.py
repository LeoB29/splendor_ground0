"""Model-free unit checks: messages, gathering, identity, journal, shared memory, rounding."""
import importlib.metadata
import json
import math
import struct
import subprocess
import sys

import pytest

from tools.splendorust_batched_gpu_service_20261207 import common as c
from tools.splendorust_batched_gpu_service_20261207 import identity as ident
from tools.splendorust_batched_gpu_service_20261207 import wire
from tools.splendorust_batched_gpu_service_20261207.client import deadline_of
from tools.splendorust_batched_gpu_service_20261207.journal import Journal, read_journal, seal
from tools.splendorust_batched_gpu_service_20261207.service import Gather
from tools.splendorust_batched_gpu_service_20261207.slab import Slab
from tools.splendorust_batched_gpu_service_20261207.tests import fakes

RULES = dict(ruleset_id="r", catalogue_sha256="c", turn_contract="t", sources_sha256="s")


def test_imports_load_no_tensor_framework_numpy_or_gpu_runtime():
    code = ("import sys\n"
            "import tools.splendorust_batched_gpu_service_20261207.launch\n"
            "import tools.splendorust_batched_gpu_service_20261207.gpu_forward\n"
            "bad = [m for m in ('torch', 'torch_directml', 'numpy') if m in sys.modules]\n"
            "print(bad)\n"
            "sys.exit(1 if bad else 0)\n")
    result = subprocess.run([sys.executable, "-B", "-c", code], cwd=c.ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_directml_distribution_metadata_is_present_without_importing_it():
    assert importlib.metadata.version("torch-directml")
    assert "torch_directml" not in sys.modules


def test_production_constants():
    assert (c.TOKENS, c.OUTPUTS, c.PHYSICAL_BATCH, c.MAX_WAIT_SECONDS) == (1488, 83, 128, 0.002)
    assert c.FORWARD_FACTORY.endswith("gpu_forward:build_directml_forward")


def test_startup_guard_binds_the_corrected_rules_once_per_process():
    from tools import future_training_rules_20261021 as guard
    receipt = c.startup_guard()
    assert receipt["ruleset_id"] == guard.RULESET_ID and receipt["catalogue_sha256"] == guard.CATALOGUE_SHA256
    assert receipt["turn_contract"] == guard.TURN_CONTRACT and len(receipt["sources_sha256"]) == 64
    assert c.startup_guard() == receipt


def test_load_callable_accepts_only_repository_functions():
    assert c.load_callable("tools.splendorust_batched_gpu_service_20261207.tests.fakes:play") is fakes.play
    for bad in ("os:system", "tools.x", "tools.a:b:c", 3):
        with pytest.raises(ValueError):
            c.load_callable(bad)


# -- messages ------------------------------------------------------------------------------------
def test_wire_round_trips():
    assert wire.decode(wire.encode_requests([(0, 1), (7, 2**40)])) == ("requests", [(0, 1), (7, 2**40)])
    assert wire.decode(wire.encode_bye()) == ("bye", None)
    assert wire.decode(wire.encode_ready({"a": 1})) == ("ready", {"a": 1})
    assert wire.decode(wire.encode_done(9, [(3, 4, 127)])) == ("done", (9, [(3, 4, 127)]))
    assert wire.decode(wire.encode_failure("x")) == ("failure", "x")


@pytest.mark.parametrize("message", [b"", b"Z", b"B1", b"R\x00\x00", b"R\x01\x00" + b"\x00" * 11,
                                     wire.encode_requests([(1, 1)]) + b"\x00", wire.encode_done(1, [(1, 1, 1)])[:-1],
                                     b"Y[1]"])
def test_wire_rejects_malformed_messages(message):
    with pytest.raises(ValueError):
        wire.decode(message)


# -- gathering -----------------------------------------------------------------------------------
def test_gather_dispatches_when_full_or_when_the_oldest_row_has_waited():
    gather = Gather(capacity=3, max_wait=0.002)
    assert not gather.due(0.0) and gather.timeout(0.0) is None
    gather.add(0, 5, 1, now=10.0)
    assert not gather.due(10.001) and gather.timeout(10.001) == pytest.approx(0.001)
    assert gather.due(10.0025)
    gather.add(1, 6, 1, now=10.0005)
    gather.add(0, 7, 1, now=10.0006)
    assert gather.due(10.0006)                         # full
    gather.add(1, 8, 1, now=10.0007)
    assert [row[1] for row in gather.take()] == [5, 6, 7]   # first come, first served, at most capacity
    assert len(gather) == 1 and gather.drop_host(1) == 1 and not gather


def test_gather_with_zero_wait_dispatches_any_row_at_once():
    gather = Gather(capacity=128, max_wait=0.0)
    gather.add(0, 1, 1, now=5.0)
    assert gather.due(5.0)


# -- identity ------------------------------------------------------------------------------------
def test_route_identity_is_never_the_cpu_route_and_production_is_strict():
    route = fakes._identity(128, RULES)
    assert route["cpu_equivalent"] is False and route["qualified"] is False
    assert ident.validate_route(route, production=False) == c.digest(route)
    with pytest.raises(ValueError):
        ident.validate_route(route, production=True)      # fake implementation and weights
    real = dict(route, implementation=ident.PRODUCTION_IMPLEMENTATION, model_id=ident.PRODUCTION_MODEL[0],
                weights_sha256=ident.PRODUCTION_MODEL[1])
    ident.validate_route(real, production=True)
    for change in (dict(physical_batch=256), dict(cpu_equivalent=True), dict(qualified=True), dict(extra=1),
                   dict(rules={"ruleset_id": "r"})):
        with pytest.raises(ValueError):
            ident.validate_route(dict(real, **change), production=True)


def test_scheduler_identity_bounds():
    s = ident.scheduler_identity(physical_batch=128, max_wait_seconds=0.002, hosts=8, slots_per_host=24)
    assert s["slots"] == 192 and s["retry"] is False and s["cpu_fallback"] is False
    for bad in (dict(max_wait_seconds=1.0), dict(max_wait_seconds=2), dict(hosts=0)):
        with pytest.raises(ValueError):
            ident.scheduler_identity(**dict(dict(physical_batch=128, max_wait_seconds=0.002, hosts=8,
                                                 slots_per_host=24), **bad))


# -- journal -------------------------------------------------------------------------------------
def test_journal_chain_fsync_batches_and_never_overwrites(tmp_path):
    synced = []
    path = tmp_path / "j.jsonl"
    journal = Journal(path, fsync_every=2, fsync=synced.append)
    for i in range(5):
        journal.write(dict(kind="x", i=i))
    assert len(synced) == 2
    journal.close()
    assert len(synced) == 3
    records = read_journal(path)
    assert [r["i"] for r in records] == list(range(5)) and [r["n"] for r in records] == list(range(5))
    with pytest.raises(FileExistsError):
        Journal(path)
    other = Journal(tmp_path / "k.jsonl")
    with pytest.raises(ValueError):
        other.write(dict(kind="x", n=1))
    other.close()


def test_journal_detects_edits_and_torn_lines(tmp_path):
    path = tmp_path / "j.jsonl"
    journal = Journal(path)
    for i in range(3):
        journal.write(dict(kind="x", i=i))
    journal.close()
    lines = path.read_bytes().splitlines(keepends=True)
    (tmp_path / "torn.jsonl").write_bytes(b"".join(lines)[:-5])
    edited = json.loads(lines[1])
    edited["i"] = 9
    (tmp_path / "edited.jsonl").write_bytes(lines[0] + (c.canonical(edited) + "\n").encode() + lines[2])
    (tmp_path / "dropped.jsonl").write_bytes(lines[0] + lines[2])
    for name in ("torn", "edited", "dropped"):
        with pytest.raises(ValueError):
            read_journal(tmp_path / (name + ".jsonl"))
    assert len(read_journal(path)) == 3
    with pytest.raises(ValueError):
        read_journal(path, finished=True)                  # cut-off whole lines: no closing record
    assert seal(path)["lines"] == 3 and seal(path)["bytes"] == path.stat().st_size


# -- shared memory and numbers ---------------------------------------------------------------------
def test_slab_layout_is_shared_between_handles():
    slab = Slab.create(3)
    try:
        other = Slab.attach(slab.name, 3)
        slab.inputs[2, 0] = 1.5
        other.outputs[1, 82] = -2.25
        assert other.inputs[2, 0] == 1.5 and slab.outputs[1, 82] == -2.25
        assert slab.inputs.shape == (3, 1488) and slab.outputs.shape == (3, 83)
        other.close()
        other.close()
        with pytest.raises(ValueError):
            Slab.attach(slab.name, 4000)
    finally:
        slab.close()


def test_float32_rounding_matches_the_callback_bit_hashing():
    import numpy
    values = [0.1, 1 / 3, -2 / 3, 1e-40, 3.4e38, 16777217.0, 0.0, -0.0, 5e-324, 1.0000000596046448]
    ours = numpy.array(values, dtype="<f4").tobytes()
    assert ours == struct.pack("<%df" % len(values), *values)
    assert numpy.array(values, dtype="<f4").tolist() == list(struct.unpack("<%df" % len(values), ours))


def test_deadline_comes_from_the_decision_and_must_be_finite():
    class A:
        active_deadline = 5.0
        deadline = 9.0
    class B:
        active_deadline = None
        deadline = 7
    assert deadline_of(A()) == 5.0 and deadline_of(B()) == 7.0
    for bad in (type("N", (), {"active_deadline": float("nan")})(), object(), type("S", (), {"deadline": "1"})()):
        with pytest.raises(ValueError):
            deadline_of(bad)
    assert math.isfinite(deadline_of(fakes.FakeAdapter(1.0)))
