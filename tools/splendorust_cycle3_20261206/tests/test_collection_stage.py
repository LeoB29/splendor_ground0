"""End-to-end dry run of the cycle-3 collection qualification route on a temporary workspace (runbook steps 2-9).

plan write -> reservation scan and binding -> collection preparation -> independent review record -> freeze ->
execution.validate_stage -> cycle clock -> detached-fixture and qualification driver requests -> the driver's own
admission (pipeline.Driver). Nothing is launched: launch.launch is never called with a real request here.
"""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys

import pytest

from tools.splendorust_cycle3_20261206 import (bridge, collection_stage as cs, common as c, cycle_clock, execution, launch,
                                               pipeline, plan as p, reservation as r, stage_preparation as sp)
from tools.splendorust_cycle3_collection_20261206 import adapters, common as cc
from tools.splendorust_live4096_resume3_20261123 import common as scanner_common

REAL = Path(c.__file__).resolve().parents[2]
PREP3 = 'outputs/splendorust_cycle3_preparation_20261206_01'
OLD_FREEZE = 'outputs/res3_like_01/freeze.json'


@pytest.fixture(scope='module')
def proposed():
    return p.proposal()


def _passed_exit():
    return dict(schema='cycle3_observed_scan_exit_v1', command=['scan'], pid=1, actual_exit_code=0,
                unix_start=1.0, unix_end=2.0, monotonic_start=1.0, monotonic_end=2.0)


@pytest.fixture
def workspace(tmp_path, monkeypatch, proposed):
    root = tmp_path / 'ws'
    files = {f'{folder}/{x.name}' for folder in bridge.PACKAGES.values() for x in (REAL / folder).glob('*.py')}
    files |= set(bridge.IMPORTED_UNCHANGED) | {sp.GUARD, sp.R2_CHECKPOINT} | {x['path'] for x in proposed['source_inputs']}
    for name in files:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REAL / name, root / name)
    (root / 'outputs/old_study_01').mkdir(parents=True)
    (root / 'outputs/old_study_01/run_manifest.json').write_text('{"seed": 12345}', encoding='utf-8')
    external = tmp_path / 'ext' / 'runtime.dll'
    external.parent.mkdir()
    external.write_bytes(b'runtime')
    (root / OLD_FREEZE).parent.mkdir(parents=True)
    (root / OLD_FREEZE).write_text(json.dumps(dict(worker_inputs=[sp.runtime_artifact(sys.executable),
                                                                  sp.runtime_artifact(external)])), encoding='utf-8')
    prep = root / PREP3
    for module, attr, value in ((c, 'ROOT', root), (c, 'PREP', prep), (c, 'OUT', prep / 'cycle'),
                                (c, 'PLAN', prep / 'cycle' / 'plan.json'), (cc, 'ROOT', root),
                                (cc, 'PREP', prep / 'collection'), (cc, 'OUT', root / sp.GAMES3),
                                (scanner_common, 'ROOT', root), (r, 'SOURCE', root / 'tools/splendorust_cycle3_20261206/reservation.py'),
                                (sp, 'PREVIOUS_FREEZE', OLD_FREEZE)):
        monkeypatch.setattr(module, attr, value)
    monkeypatch.setattr(p, 'proposal', lambda: deepcopy(proposed))
    # source_equivalence() hashes the real adapter files through the collector's root; it is model-free and tested
    # by the collector suite, so the temporary workspace uses a stand-in.
    monkeypatch.setattr(adapters, 'source_equivalence', lambda: dict(status='source_equivalence_passed', models_run=0))
    monkeypatch.setattr(cs, 'shell_job', lambda: dict(in_job=False, breakaway_ok=None, can_launch=True))
    monkeypatch.setattr(launch, 'launch', lambda item: pytest.fail('launch.launch must not run in tests'))
    return root


def _review(summary, **changes):
    value = dict(schema=cs.REVIEW_SCHEMA, status='passed', approved=True, blocking_findings=[],
                 stage_contract=summary['contract'], stage_contract_sha256=summary['stage_contract_sha256'],
                 reviewer='test', required_execution_order=cs.REQUIRED_ORDER)
    value.update(changes)
    return value


def _through_freeze():
    p.write()
    r.scan()
    r.bind(_passed_exit())
    summary = c.read(c.resolve(cs.prepare()))
    review = c.publish(c.PREP / cs.REVIEW, _review(summary))
    return summary, review, cs.freeze(summary['contract'], review)


def test_the_qualification_route_end_to_end(workspace):
    report = cs.preflight()
    assert report['plan'] is None and report['binding'] is None and report['cycle_clock'] is None
    assert report['bridge'] == 'passed' and report['shell']['can_launch'] is True
    plan_item = p.write()
    r.scan()
    r.bind(_passed_exit())
    assert cs.check_binding(c.artifact(c.PREP / 'reservation01/binding.json'))['targets'] == 6160

    summary_item = cs.prepare()
    assert summary_item['path'] == PREP3 + '/collection/prepared01/result.json'
    summary = c.read(c.resolve(summary_item))
    contract = execution.read_bound(summary['contract'])
    assert summary['contract']['path'] == PREP3 + '/collection/prepared01/qualification_contract.json'
    assert summary['implementation_plan']['path'] == PREP3 + '/collection/prepared01/effective/implementation_plan.json'
    assert summary['stage_contract_sha256'] == c.digest(contract) and summary['plan'] == plan_item
    assert summary['review']['destination'] == PREP3 + '/reviews/collection_qualification_contract01.json'
    assert contract['purpose'] == 'qualification' and contract['stage_seconds'] == 12 * 3600
    assert contract['driver_operations'] == ['collection_qualification', 'detached_fixture']
    assert 'qualification_prefix' not in contract and 'original_qualification_clock' not in contract
    implementation = execution.read_bound(contract['implementation_plan'])
    assert implementation['global_plan'] == plan_item and implementation['cpus'] == [0, 2, 4, 6]
    assert implementation['teacher']['model_id'] == 'cycle2_r0' and len(implementation['engineering_specs']) == 4

    review = c.publish(c.PREP / cs.REVIEW, _review(summary))
    frozen = cs.freeze(summary['contract'], review)
    assert frozen['path'] == PREP3 + '/collection/qualification_freeze01.json'
    stage = execution.validate_stage(frozen, plan_item)
    assert stage == {**contract, 'independent_review': review}

    with pytest.raises(Exception):
        cs.driver('detached_fixture', frozen)  # no cycle clock yet: a driver needs the release
    assert not (c.PREP / 'collection/detached_fixture01').exists()
    cycle_clock.write()
    assert cs.preflight()['cycle_clock'] == 'valid_same_boot'

    fixture = cs.driver('detached_fixture', frozen)
    value = launch.request(fixture['request'])
    assert value['operation'] == 'detached_fixture' and value['seconds'] == 300.
    assert value['root'] == PREP3 + '/collection/detached_fixture01'
    assert value['release'] == cycle_clock.release()
    assert fixture['launch'][-4:] == ['tools.splendorust_cycle3_20261206.collection_stage', 'launch', '--request',
                                      fixture['request']['path']]
    assert fixture['frozen_launch'][3:6] == ['tools.splendorust_cycle3_20261206.launch', 'launch', '--request']

    qualification = cs.driver('collection_qualification', frozen)
    value = launch.request(qualification['request'])
    assert value['operation'] == 'collection_qualification' and value['seconds'] == 43200
    clock = execution.read_bound(value['stage_clock'])
    assert clock['boot_identity'] == value['release']['boot_identity'] and 'inherited_clock' not in clock
    driver = pipeline.Driver(qualification['request'])  # the driver's own admission, as in its process
    assert driver.stage == stage and len(driver.plan['engineering_specs']) == 4
    assert cs.status('collection/actual_qualification01')['present'] == [
        'driver_request.json', 'phase_clock.json', 'original_release.json']


def test_freeze_refuses_a_review_that_does_not_bind_the_exact_contract(workspace):
    p.write()
    r.scan()
    r.bind(_passed_exit())
    summary = c.read(c.resolve(cs.prepare()))
    for name, changes, message in (
            ('a', dict(schema='other'), 'Independent review of this exact stage contract'),
            ('b', dict(status='running'), 'Independent review of this exact stage contract'),
            ('c', dict(stage_contract=summary['implementation_plan']), 'Independent review of this exact stage contract'),
            ('d', dict(stage_contract_sha256='0' * 64), 'Exact independent stage contract approval'),
            ('e', dict(blocking_findings=['x']), 'Exact independent stage contract approval')):
        review = c.publish(c.PREP / 'reviews' / (name + '.json'), _review(summary, **changes))
        with pytest.raises(ValueError, match=message):
            cs.freeze(summary['contract'], review)
    elsewhere = c.publish(c.PREP / 'collection' / 'review.json', _review(summary))
    with pytest.raises(ValueError, match='under PREP3/reviews'):
        cs.freeze(summary['contract'], elsewhere)
    assert not (c.PREP / cs.QUALIFICATION_FREEZE).exists()


def test_drivers_refuse_other_operations_roots_and_duplicates(workspace):
    summary, review, frozen = _through_freeze()
    cycle_clock.write()
    with pytest.raises(ValueError, match='New collection destinations only'):
        cs.driver('detached_fixture', frozen, root='drivers/fixture01')
    with pytest.raises(ValueError, match='Frozen scientific stage'):
        cs.driver('collection', frozen)  # a qualification freeze cannot start the scientific collection
    with pytest.raises(ValueError, match='Frozen driver allowance'):
        cs.driver('collection_qualification', frozen, root='collection/long01', seconds=43201.)
    cs.driver('detached_fixture', frozen)
    with pytest.raises(ValueError, match='Fresh driver attempt'):
        cs.driver('detached_fixture', frozen)


def test_launch_refuses_inside_a_job_before_writing_anything(workspace, monkeypatch):
    summary, review, frozen = _through_freeze()
    cycle_clock.write()
    request = cs.driver('detached_fixture', frozen)['request']
    before = sorted(x.name for x in c.resolve(request).parent.iterdir())
    monkeypatch.setattr(cs, 'shell_job', lambda: dict(in_job=True, breakaway_ok=False, can_launch=False))
    with pytest.raises(ValueError, match="launch from the user's Terminal tab"):
        cs.launch_request(request)
    assert sorted(x.name for x in c.resolve(request).parent.iterdir()) == before
    calls = []
    monkeypatch.setattr(cs, 'shell_job', lambda: dict(in_job=False, breakaway_ok=None, can_launch=True))
    monkeypatch.setattr(launch, 'launch', lambda item: calls.append(item) or 'launched')
    assert cs.launch_request(request) == 'launched' and calls == [request]


def test_acceptance_needs_a_real_observed_driver_exit(workspace):
    summary, review, frozen = _through_freeze()
    cycle_clock.write()
    request = cs.driver('detached_fixture', frozen)['request']
    with pytest.raises(Exception):
        cs.accept_fixture(dict(request, path=request['path'].replace('driver_request', 'observed_driver_exit')))
    fake = c.publish(c.resolve(request).parent / 'observed_driver_exit.json',
                     dict(status='failed', actual_exit_code=1, error='x', cleanup_errors=[]))
    with pytest.raises(ValueError, match='Actual clean driver exit'):
        cs.accept_fixture(fake)
    with pytest.raises(ValueError, match='Actual clean driver exit'):
        cs.accept_qualification(fake)
    assert not (c.resolve(request).parent / 'qualification.json').exists()


def test_the_real_tool_shell_cannot_launch():
    """Documents why launches go to the user's Terminal tab; skipped where the shell is not in a Job."""
    shell = cs.shell_job()
    if not shell['in_job']:
        pytest.skip('this shell is not inside a Windows Job')
    assert shell['can_launch'] is shell['breakaway_ok']


def test_cli_usage():
    with pytest.raises(SystemExit):
        cs.main(['bogus'])


# ---------------------------------------------------------------- the scientific stage (runbook steps 14+)
# A real qualification run cannot happen in a test. The copied launch.validate_driver_exit / execution.validate_exit
# check the native custody of real processes; here a stand-in keeps their request/result binding and status checks,
# so the glue's own conditions (bindings, acceptance, closeout, clocks, reviews) are what is tested.

GONE = dict(pid=999999, created=1.0)


def _fake_driver_run(request_item, payload, *, result_status='passed', exit_status='passed'):
    root = c.resolve(request_item).parent
    result = c.publish(root / 'driver_result.json', dict(status=result_status, identity=GONE, request=request_item,
                                                         payload=payload, error=None, executions=[]))
    return c.publish(root / 'observed_driver_exit.json', dict(
        status=exit_status, actual_exit_code=0 if exit_status == 'passed' else 1, error=None, cleanup_errors=[],
        request=request_item, result=result))


def _stand_in_validators(monkeypatch):
    def validate_driver_exit(item, *, paused=False):
        value = execution.read_bound(item)
        c.require(value['status'] == 'passed' and value['actual_exit_code'] == 0, 'Actual clean driver exit')
        original = launch.request(value['request'])
        result = execution.read_bound(value['result'])
        c.require(result['status'] == ('paused' if paused else 'passed'), 'Exact completed or clean paused driver state')
        return original, result
    monkeypatch.setattr(launch, 'validate_driver_exit', validate_driver_exit)
    monkeypatch.setattr(execution, 'validate_exit', lambda receipt, request_item=None: receipt)


def _qualification_payload(root, **changes):
    counter = c.publish(root / 'phases/counterexamples/observed_exit.json', dict(status='passed'))
    audit = c.publish(root / 'phases/engineering_final_audit/observed_exit.json', dict(status='passed'))
    accepted = c.publish(root / 'phases/engineering_final_audit/worker/component_result.json', dict(
        status='accepted_cycle2_cell', engineering=True, game_count=4, training_updates=0, replay_count=212,
        eligible_roots=212, cell_id='engineering'))
    return dict(dict(status='passed', counterexamples=counter, engineering_audit=audit, engineering_result=accepted,
                     scientific_games=0, training_updates=0, actual_midmove_pause=True, original_clocks_retained=True),
                **changes)


def _closeout(exit_item, **changes):
    return dict(dict(schema=cs.CLOSEOUT_SCHEMA, status='passed', actual_driver_exit=exit_item, actual_driver_exit_code=0,
                     engineering_games=4, production_launch_approved=False, reviewer='test'), **changes)


def _scientific_review(prepared, **changes):
    required = prepared['review']['required']
    return dict(dict(schema=cs.REVIEW_SCHEMA, reviewer='test', **required), **changes)


def _through_qualification(monkeypatch, **payload_changes):
    summary, review, frozen = _through_freeze()
    cycle_clock.write()
    _stand_in_validators(monkeypatch)
    request = cs.driver('collection_qualification', frozen)['request']
    exit_item = _fake_driver_run(request, _qualification_payload(c.resolve(request).parent, **payload_changes))
    return frozen, exit_item


def _through_scientific_freeze(monkeypatch):
    qfreeze, exit_item = _through_qualification(monkeypatch)
    check = cs.accept_qualification(exit_item)
    closeout = c.publish(c.PREP / cs.CLOSEOUT, _closeout(exit_item))
    prepared = cs.prepare_scientific(exit_item, closeout)
    review = c.publish(c.PREP / cs.SCIENTIFIC_REVIEW, _scientific_review(prepared))
    return dict(qfreeze=qfreeze, exit=exit_item, check=check, closeout=closeout, prepared=prepared, review=review,
                frozen=cs.freeze_scientific(prepared['contract'], review))


def test_the_scientific_route_end_to_end(workspace, monkeypatch):
    qfreeze, exit_item = _through_qualification(monkeypatch)
    closeout = c.publish(c.PREP / cs.CLOSEOUT, _closeout(exit_item))
    with pytest.raises(ValueError, match='Accepted qualification self-check'):
        cs.prepare_scientific(exit_item, closeout)  # passed but not yet accepted
    check = cs.accept_qualification(exit_item)
    assert execution.read_bound(check)['stage'] == qfreeze
    prepared = cs.prepare_scientific(exit_item, closeout)
    assert prepared['contract']['path'] == PREP3 + '/collection/scientific_contract01.json'
    contract, qualified = execution.read_bound(prepared['contract']), execution.read_bound(qfreeze)
    assert contract['purpose'] == 'scientific' and contract['driver_operations'] == ['collection']
    assert contract['stage_seconds'] == 216 * 3600
    for key in ('implementation_plan', 'sources', 'runtime_inputs', 'runtime_rebindings', 'allowed_modes', 'plan',
                'controller_cpus', 'cacheable_modes'):
        assert contract[key] == qualified[key], key
    assert set(contract) - set(qualified) == set(cs.BINDINGS) and set(qualified) - set(contract) == {'independent_review'}
    assert (contract['collection_qualification_freeze'], contract['collection_qualification_exit'],
            contract['collection_qualification_acceptance'], contract['collection_qualification_review']) == (
        qfreeze, exit_item, check, closeout)
    assert contract['collection_qualification_result'] == execution.read_bound(exit_item)['result']
    assert prepared['stage_contract_sha256'] == c.digest(contract)

    review = c.publish(c.PREP / cs.SCIENTIFIC_REVIEW, _scientific_review(prepared))
    frozen = cs.freeze_scientific(prepared['contract'], review)
    assert frozen['path'] == PREP3 + '/collection/scientific_freeze01.json'
    stage = execution.validate_stage(frozen, c.artifact(c.PLAN))

    request = cs.driver('collection', frozen)
    value = launch.request(request['request'])
    assert value['operation'] == 'collection' and value['seconds'] == 216 * 3600
    assert value['root'] == PREP3 + '/collection/scientific_driver01' and value['release'] == cycle_clock.release()
    driver = pipeline.Driver(request['request'])  # the scientific driver's own admission
    assert driver.stage == stage and driver.request['operation'] == 'collection'

    with pytest.raises(ValueError, match='Pause only a launched, running scientific driver'):
        cs.pause('collection/scientific_driver01')
    calls = []
    monkeypatch.setattr(launch, 'launch', lambda item: calls.append(item) or 'launched')
    assert cs.launch_request(request['request']) == 'launched' and calls == [request['request']]
    root = c.resolve(request['request']).parent
    c.publish(root / 'launch_receipt.json', dict(status='launched', identity=GONE, request=request['request']))
    assert execution.read_bound(cs.pause('collection/scientific_driver01'))['request'] == request['request']

    acceptance = c.publish(root / 'phases/collection_acceptance/observed_exit.json', dict(status='passed'))
    result = c.publish(root / 'phases/collection_acceptance/worker/component_result.json', dict(
        status='accepted_cycle2_collection', training_games=4096, assessment_games=256, training_updates=0,
        engineering_excluded=True, raw_integrity=dict(status='passed')))
    ended = _fake_driver_run(request['request'], dict(status='passed', acceptance=acceptance, collection_result=result,
                                                      completed_games=4352))
    with pytest.raises(ValueError, match='Collection qualification passed'):
        cs.accept_qualification(ended)
    checked = execution.read_bound(cs.accept_scientific(ended))
    assert checked['status'] == 'passed' and checked['completed_games'] == 4352 and checked['stage'] == frozen
    report = cs.status('collection/scientific_driver01')
    assert {'pause_request.json', 'collection_check.json', 'observed_driver_exit.json'} <= set(report['present'])
    assert report['observer_alive'] is False and report['driver_exit'] == dict(status='passed', actual_exit_code=0)


def test_a_cleanly_paused_scientific_driver_resumes_in_a_new_root(workspace, monkeypatch):
    route = _through_scientific_freeze(monkeypatch)
    first = cs.driver('collection', route['frozen'])['request']
    pipeline.Driver(first)  # publishes original_release.json, as the real driver does
    paused = _fake_driver_run(first, dict(status='paused', completed_cell_audits=[], next_cell='c000', inside_cell=False,
                                          phase='next_cell'), result_status='paused')
    with pytest.raises(ValueError, match='explicit new root'):
        cs.driver('collection', route['frozen'], resume_from=paused)
    second = cs.driver('collection', route['frozen'], root='collection/scientific_driver02', resume_from=paused)['request']
    value, original = launch.request(second), launch.request(first)
    assert value['resume_from'] == paused and value['stage_clock'] == original['stage_clock']
    assert value['seconds'] == original['seconds'] and not (c.resolve(second).parent / 'phase_clock.json').exists()
    resumed = pipeline.Driver(second)
    assert resumed.resume_state['next_cell'] == 'c000'
    assert (c.resolve(second).parent / 'inherited_release.json').exists()


def test_a_scientific_contract_needs_a_passed_accepted_and_closed_out_qualification(workspace, monkeypatch):
    qfreeze, exit_item = _through_qualification(monkeypatch, actual_midmove_pause=False)
    closeout = c.publish(c.PREP / cs.CLOSEOUT, _closeout(exit_item))
    with pytest.raises(ValueError, match='Collection qualification passed without scientific games'):
        cs.prepare_scientific(exit_item, closeout)
    with pytest.raises(ValueError, match='Collection qualification passed without scientific games'):
        cs.accept_qualification(exit_item)
    with pytest.raises(Exception):
        cs.prepare_scientific(dict(path=PREP3 + '/collection/actual_qualification09/observed_driver_exit.json',
                                   bytes=1, sha256='0' * 64), closeout)
    assert not (c.PREP / cs.SCIENTIFIC_CONTRACT).exists()


def test_a_failed_qualification_exit_is_refused(workspace, monkeypatch):
    summary, review, frozen = _through_freeze()
    cycle_clock.write()
    _stand_in_validators(monkeypatch)
    request = cs.driver('collection_qualification', frozen)['request']
    failed = _fake_driver_run(request, None, result_status='failed', exit_status='failed')
    closeout = c.publish(c.PREP / cs.CLOSEOUT, _closeout(failed))
    for call in (lambda: cs.accept_qualification(failed), lambda: cs.prepare_scientific(failed, closeout)):
        with pytest.raises(ValueError, match='Actual clean driver exit'):
            call()


@pytest.mark.parametrize('changes, folder', [
    (dict(schema='other'), 'reviews'), (dict(status='running'), 'reviews'), (dict(actual_driver_exit_code=1), 'reviews'),
    (dict(actual_driver_exit=dict(path='x', bytes=1, sha256='0' * 64)), 'reviews'), (dict(), 'collection')])
def test_the_closeout_must_be_the_independent_closeout_of_this_qualification(workspace, monkeypatch, changes, folder):
    qfreeze, exit_item = _through_qualification(monkeypatch)
    cs.accept_qualification(exit_item)
    closeout = c.publish(c.PREP / folder / 'closeout.json', _closeout(exit_item, **changes))
    with pytest.raises(ValueError, match='Independent closeout of this exact qualification'):
        cs.prepare_scientific(exit_item, closeout)


def test_the_qualified_bytes_must_still_be_the_package_bytes(workspace, monkeypatch):
    qfreeze, exit_item = _through_qualification(monkeypatch)
    cs.accept_qualification(exit_item)
    closeout = c.publish(c.PREP / cs.CLOSEOUT, _closeout(exit_item))
    module = workspace / 'tools/splendorust_cycle3_20261206/collection_stage.py'
    module.write_text(module.read_text(encoding='utf-8') + '\n# changed after qualification\n', encoding='utf-8')
    with pytest.raises(ValueError):
        cs.prepare_scientific(exit_item, closeout)
    assert not (c.PREP / cs.SCIENTIFIC_CONTRACT).exists()


def test_clocks_must_be_the_qualifications_original_ones(workspace, monkeypatch):
    qfreeze, exit_item = _through_qualification(monkeypatch)
    cs.accept_qualification(exit_item)
    closeout = c.publish(c.PREP / cs.CLOSEOUT, _closeout(exit_item))
    real = cycle_clock.release
    with monkeypatch.context() as m:
        m.setattr(cycle_clock, 'release', lambda: dict(real(), unix_origin=real()['unix_origin'] + 1))
        with pytest.raises(ValueError, match='Qualification ran under the same original cycle clock'):
            cs.prepare_scientific(exit_item, closeout)
    prepared = cs.prepare_scientific(exit_item, closeout)
    review = c.publish(c.PREP / cs.SCIENTIFIC_REVIEW, _scientific_review(prepared))
    frozen = cs.freeze_scientific(prepared['contract'], review)
    with monkeypatch.context() as m:
        m.setattr(cycle_clock, 'release', lambda: dict(real(), unix_origin=real()['unix_origin'] + 1))
        with pytest.raises(ValueError, match="Scientific stage runs under the qualification's original cycle clock"):
            cs.driver('collection', frozen)
    from tools.splendorust_future_pause_20261122 import coordinator
    with monkeypatch.context() as m:
        m.setattr(coordinator, 'boot_id', lambda: 'windows:' + '00' * 16)
        with pytest.raises(ValueError, match='Cross-boot ordinary continuation is unqualified'):
            cs.driver('collection', frozen)
    assert not (c.PREP / 'collection/scientific_driver01').exists()


@pytest.mark.parametrize('changes, message', [
    (dict(production_launch_approved=False), 'Independent production approval'),
    (dict(actual_qualification_exit=dict(path='x', bytes=1, sha256='0' * 64)), 'Independent production approval'),
    (dict(qualification_closeout=dict(path='x', bytes=1, sha256='0' * 64)), 'Independent production approval'),
    (dict(stage_contract_sha256='0' * 64), 'Exact independent stage contract approval'),
    (dict(status='running'), 'Independent review of this exact stage contract'),
])
def test_the_scientific_freeze_needs_the_exact_production_review(workspace, monkeypatch, changes, message):
    qfreeze, exit_item = _through_qualification(monkeypatch)
    cs.accept_qualification(exit_item)
    closeout = c.publish(c.PREP / cs.CLOSEOUT, _closeout(exit_item))
    prepared = cs.prepare_scientific(exit_item, closeout)
    review = c.publish(c.PREP / 'reviews/scientific_review.json', _scientific_review(prepared, **changes))
    with pytest.raises(ValueError, match=message):
        cs.freeze_scientific(prepared['contract'], review)
    assert not (c.PREP / cs.SCIENTIFIC_FREEZE).exists()


def test_stage_kinds_cannot_be_swapped(workspace, monkeypatch):
    route = _through_scientific_freeze(monkeypatch)
    with pytest.raises(ValueError, match='Qualification contract'):
        cs.freeze(route['prepared']['contract'], route['review'], 'collection/other_freeze.json')
    with pytest.raises(ValueError, match='Scientific contract'):
        cs.freeze_scientific(c.artifact(c.PREP / cs.PREPARED / 'qualification_contract.json'),
                             c.artifact(c.PREP / cs.REVIEW), 'collection/other_freeze.json')
    with pytest.raises(ValueError, match='Frozen scientific stage'):
        cs.driver('collection', route['qfreeze'])
    with pytest.raises(ValueError, match='Exact reviewed driver operation'):
        cs.driver('collection_qualification', route['frozen'], root='collection/actual_qualification02')


def test_a_scientific_launch_inside_a_job_writes_nothing(workspace, monkeypatch):
    route = _through_scientific_freeze(monkeypatch)
    request = cs.driver('collection', route['frozen'])['request']
    before = sorted(x.name for x in c.resolve(request).parent.iterdir())
    monkeypatch.setattr(cs, 'shell_job', lambda: dict(in_job=True, breakaway_ok=False, can_launch=False))
    with pytest.raises(ValueError, match="launch from the user's Terminal tab"):
        cs.launch_request(request)
    assert sorted(x.name for x in c.resolve(request).parent.iterdir()) == before
