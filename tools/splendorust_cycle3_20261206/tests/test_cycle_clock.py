"""Cycle-3 original clock, same-boot identity and release, on temporary workspaces only."""
from copy import deepcopy
import random

import pytest

from tools.splendorust_cycle3_20261206 import common as c, cycle_clock as cl, execution, plan as p
from tools.splendorust_future_pause_20261122 import coordinator

PREP3 = 'outputs/splendorust_cycle3_preparation_20261206_01'


@pytest.fixture(scope='module')
def proposed():
    return p.proposal()


@pytest.fixture
def workspace(tmp_path, monkeypatch, proposed):
    root = tmp_path / 'ws'
    root.mkdir()
    prep = root / PREP3
    monkeypatch.setattr(c, 'ROOT', root)
    monkeypatch.setattr(c, 'PREP', prep)
    monkeypatch.setattr(c, 'OUT', prep / 'cycle')
    monkeypatch.setattr(c, 'PLAN', prep / 'cycle' / 'plan.json')
    monkeypatch.setattr(p, 'proposal', lambda: deepcopy(proposed))
    return root


def test_write_publishes_the_clock_and_boot_identity_once_and_the_release_validates(workspace):
    p.write()
    release = cl.write()
    clock, boot = c.read(cl.clock_path()), c.read(cl.boot_path())
    assert cl.clock_path().relative_to(c.ROOT).as_posix() == PREP3 + '/cycle/cycle_clock.json'
    assert cl.boot_path().relative_to(c.ROOT).as_posix() == PREP3 + '/cycle/cycle_boot_identity.json'
    assert clock['schema'] == 'cycle2_original_clock_v1' and clock['plan'] == c.artifact(c.PLAN)
    assert boot['schema'] == 'cycle2_clock_boot_binding_v1' and boot['boot_id'] == coordinator.boot_id()
    assert boot['clock'] == c.artifact(cl.clock_path()) and boot['original_clocks_changed'] is False
    assert abs(boot['utc_monotonic_elapsed_delta']) < 1
    for kind in ('unix', 'monotonic'):
        origin = clock[kind + '_origin']
        assert 0 < clock[kind + '_deadline'] - origin <= 21 * 86400
        assert 0 < clock['model_' + kind + '_deadline'] - origin <= 19 * 86400
        assert clock[kind + '_deadline'] - origin > 21 * 86400 - 1e-3
    assert release == cl.release() and release['clock'] == boot['clock'] and release['boot_identity'] == c.artifact(cl.boot_path())
    execution.check_release(release, c.read(c.PLAN))
    with pytest.raises(ValueError, match='written once'):
        cl.write()
    assert c.read(cl.clock_path()) == clock


def test_either_existing_file_refuses_a_new_clock(workspace):
    p.write()
    cl.boot_path().parent.mkdir(parents=True, exist_ok=True)
    cl.boot_path().write_text('{}', encoding='utf-8')
    with pytest.raises(ValueError, match='written once'):
        cl.write()
    assert not cl.clock_path().exists()


def test_a_reboot_makes_the_release_refuse_without_rewriting_clocks(workspace, monkeypatch):
    p.write()
    cl.write()
    before = cl.clock_path().read_bytes(), cl.boot_path().read_bytes()
    monkeypatch.setattr(coordinator, 'boot_id', lambda: 'windows:' + '00' * 16)
    with pytest.raises(ValueError, match='Cross-boot ordinary continuation is unqualified'):
        cl.release()
    with pytest.raises(ValueError, match='written once'):
        cl.write()
    assert (cl.clock_path().read_bytes(), cl.boot_path().read_bytes()) == before


def test_a_tampered_clock_is_refused(workspace):
    p.write()
    cl.write()
    clock = c.read(cl.clock_path())
    cl.clock_path().unlink()
    c.publish(cl.clock_path(), dict(clock, unix_deadline=clock['unix_deadline'] + 1))
    with pytest.raises(ValueError):
        cl.release()


def test_the_clock_needs_the_validated_cycle3_plan(workspace, proposed):
    with pytest.raises(Exception):
        cl.write()  # no plan
    changed = deepcopy(proposed)
    changed['limits']['model_seconds'] = 20 * 86400
    c.publish(c.PLAN, changed)
    with pytest.raises(ValueError, match='21-day overall'):
        cl.write()
    assert not cl.clock_path().exists() and not cl.boot_path().exists()


def test_a_same_play_plan_cannot_get_a_clock(workspace, proposed):
    changed = deepcopy(proposed)
    changed['teacher'] = dict(changed['teacher'], model_id='larger_r0')
    c.publish(c.PLAN, changed)
    with pytest.raises(ValueError, match='Exact adopted cycle2_r0 teacher binding'):
        cl.write()
    assert not cl.clock_path().exists()


def test_deadline_never_exceeds_the_ceiling():
    rng = random.Random(20261206)
    for _ in range(20000):
        origin = rng.choice([rng.uniform(1e9, 2e9), rng.uniform(0, 1e7), rng.uniform(1e5, 1e6)])
        for seconds in (21 * 86400, 19 * 86400):
            value = cl.deadline(origin, seconds)
            assert value - origin <= seconds and value > origin and seconds - (value - origin) < 1e-5


def test_cli_usage():
    assert cl.main(['bogus']) == 2
