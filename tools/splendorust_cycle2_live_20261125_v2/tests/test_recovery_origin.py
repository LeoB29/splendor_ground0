from copy import deepcopy
import time
import pytest
from tools.splendorust_cycle2_20261125 import common as root
from tools.splendorust_cycle2_live_20261125_v2 import recovery_origin as q


def inputs():
    return root.read(root.PREP/'live/recovery04/origin_inputs.json')


def service():
    return root.read(root.resolve(inputs()['original_service_exit']))


def test_exact_original_descriptors_are_the_only_admitted_origin():
    q.bind_inputs(inputs())
    for key in q.INPUT_KEYS:
        changed = inputs(); changed[key]['sha256'] = 'f'*64
        with pytest.raises(ValueError): q.bind_inputs(changed)
    with pytest.raises(ValueError): q.bind_inputs({**inputs(), 'plan_item': {}})


@pytest.mark.parametrize('field,value', [
    ('exit_code', 1), ('exact_owned_absence', False), ('failed_clock', {'timeout': True}),
    ('shared_records', {'invented': True}), ('status', 'passed'),
    ('error', 'A different missing file failed\n')])
def test_decision_exit_and_other_failure_types_are_not_recoverable(field, value):
    saved = service(); q.check_compaction_failure(saved)
    changed = deepcopy(saved); changed[field] = value
    with pytest.raises(ValueError): q.check_compaction_failure(changed)


def test_unrelated_nonzero_native_exit_is_never_hidden(monkeypatch):
    saved = root.read(root.resolve(inputs()['original_phase_exit']))
    nonzero = {q.key(saved['identity'])}
    monkeypatch.setattr(q, 'verify_observations', lambda *_: None)
    monkeypatch.setattr(q.original_execution, 'exact_alive', lambda _: False)
    q.check_custody(saved, nonzero)
    changed = deepcopy(saved)
    at = next(i for i, identity in enumerate(changed['custody']['identities']) if identity != changed['identity'])
    changed['custody']['exit_codes'][at] = 1
    with pytest.raises(ValueError): q.check_custody(changed, nonzero)


def test_still_running_member_or_incomplete_custody_rejects(monkeypatch):
    saved = root.read(root.resolve(inputs()['original_phase_exit']))
    monkeypatch.setattr(q, 'verify_observations', lambda *_: None)
    monkeypatch.setattr(q.original_execution, 'exact_alive', lambda _: True)
    with pytest.raises(ValueError): q.check_custody(saved, {q.key(saved['identity'])})
    changed = deepcopy(saved); changed['custody']['job_accounting']['total'] += 1
    with pytest.raises(ValueError): q.check_custody(changed, {q.key(saved['identity'])})


def test_original_deadline_cannot_be_exceeded_or_renewed():
    local = dict(unix_start=10, monotonic_start=20, seconds=5)
    release = dict(unix_deadline=99, monotonic_deadline=99)
    valid = dict(unix_start=11, unix_end=14, monotonic_start=21, monotonic_end=24)
    q.check_clock(valid, local, release)
    for domain in ('unix', 'monotonic'):
        with pytest.raises(ValueError): q.check_clock({**valid, domain+'_end': local[domain+'_start']+5}, local, release)


def test_actual_historical_origin_remains_valid_after_its_window(monkeypatch):
    # This is saved metadata/ownership validation only, never model execution or
    # permission to launch a late recovery. A later binding audit needs it.
    clock = root.read(root.resolve(inputs()['original_phase_clock']))
    monkeypatch.setattr(time, 'time', lambda: clock['unix_start'] + clock['seconds'] + 86400)
    actual = q.validate_origin(inputs())
    assert actual['original_failed_attempt_preserved'] is True
    assert actual['original_success_claimed'] is False
    assert actual['original_phase_clock'] == clock
