"""A0 is bound as declared source edits and reaches every phase: checks, rebuild, acceptance and lane closing."""
import inspect
import json

import pytest

from tools.splendorust_checks_v2_20261205 import reads as a0

PLAN = 'outputs/splendorust_cycle3_preparation_20261206_01/cycle/plan.json'
# Modules whose JSON reads go through LV3 common.read (directly or via common.read_bound / verified phases).
PHASE_MODULES = ('owner', 'audit', 'replay', 'verifier', 'closure', 'acceptance', 'transport', 'service_audit',
                 'qualification', 'lane', 'driver', 'schedule', 'service', 'control', 'shared_records',
                 'provenance', 'checkpoint', 'contracts', 'preparation_v2', 'route', 'inventory')


@pytest.fixture
def counted(monkeypatch):
    calls = []
    original = a0.read_capped

    def read_capped(stream, limit, size_hint=None):
        calls.append(limit)
        return original(stream, limit, size_hint)
    monkeypatch.setattr(a0, 'read_capped', read_capped)
    return calls


def test_common_read_is_a0(lv3, counted):
    value = lv3.common.read(lv3.common.ROOT / PLAN)
    assert value == json.loads((lv3.common.ROOT / PLAN).read_bytes())
    assert counted == [a0.CAP + 1]
    assert 'a0.read(sys.modules[__name__],path)' in inspect.getsource(lv3.common.read)


def test_common_read_keeps_refusals(lv3, root):
    with pytest.raises(ValueError):
        lv3.common.read(lv3.common.ROOT / 'outputs/../AGENTS.md')


def test_shared_records_read_bound_is_a0(lv3, root, counted):
    item = root.artifact(root.ROOT / PLAN)
    seen = []
    value, raw = lv3.shared_records._read_bound(item, lambda: seen.append(1))
    assert value == json.loads(raw) and len(raw) == item['bytes'] and seen == [1]
    assert counted and all(limit == lv3.shared_records.MAX_JSON + 1 for limit in counted)
    assert 'a0.read_bound_record(c, sys.modules[__name__], item, boundary)' in inspect.getsource(
        lv3.shared_records._read_bound)
    with pytest.raises(ValueError, match='Changed retained shared-record input'):
        lv3.shared_records._read_bound(dict(item, sha256='0' * 64), lambda: None)


@pytest.mark.parametrize('name', PHASE_MODULES)
def test_every_phase_module_reads_through_lv3_common(lv3, name):
    module = getattr(lv3, name)
    assert module.c is lv3.common, name
    assert lv3.common.read.__module__ == lv3.common.__name__


def test_r3_root_users_reach_lv3_common_for_phase_reads(lv3):
    # execution/launcher/acceptance_recovery keep R3's frozen root as `c` for control records (as R2 kept the
    # cycle-2 root); their phase reads go through `live` (LV3 common) and LV3 execution/launcher.
    for name in ('launcher', 'acceptance_recovery'):
        assert getattr(lv3, name).live is lv3.common
    assert lv3.execution.MODULES['live'] == lv3.common.PACKAGE + '.owner'


def test_lane_closing_compaction_path_uses_lv3_a0(lv3):
    close = inspect.getsource(lv3.transport)
    assert 'from . import shared_records' in close and 'shared_records.compact(' in close
    compact = inspect.getsource(lv3.shared_records.compact)
    assert '_read_bound(' in compact and 'verify(' in inspect.getsource(lv3.shared_records)
    assert lv3.transport.__package__ == lv3.shared_records.__package__ == lv3.common.PACKAGE
    for name in ('verify', 'verified_context', 'inspect_context', 'open_wire', 'open_forensics', '_records', '_header'):
        assert '_read_bound(' in inspect.getsource(getattr(lv3.shared_records, name)) or name in (
            'open_wire', 'open_forensics'), name


def test_check_phases_verify_a0_placement_at_start(lv3):
    source = inspect.getsource(lv3.owner.run_mode)
    head = source.split('\n')[:6]
    assert any('route.require_check_placement(plan,mode)' in line for line in head)


def test_final_acceptance_and_rebuild_reach_a0(lv3):
    assert 'from . import common as c,closure' in inspect.getsource(lv3.acceptance)
    assert lv3.closure.c is lv3.common and lv3.verifier.c is lv3.common and lv3.replay.c is lv3.common


def test_a0_bound_in_list_is_declared_in_stage(lv3):
    text = ' '.join(lv3.stage.A0_BOUND_IN)
    for word in ('qualification_audit', 'audit', 'replay', 'block', 'look', 'verifier', 'acceptance', 'closure',
                 'transport.close', 'shared_records.compact'):
        assert word in text
