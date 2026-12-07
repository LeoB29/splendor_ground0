"""D7: which accepted collection the training uses, with synthetic records in a temporary workspace.

Stand-ins (the frozen tests' pattern): the R3 root paths point at the workspace; validate_stage reads the stage;
validate_exit returns the receipt; validate_driver_exit returns (request, result) of a passed driver; the RR3 rerun
module (chain, numbers, check_stage, validate_record, require_comparisons, closeout_path) is a fake whose values the
test sets. The N6 pins (SCIENCE_FREEZE, FIRST_REQUEST) point at the synthetic records. Everything admission.py itself
checks runs unchanged. No real record, driver, SQLite or game is read, except the rerun package review JSON and the
scientific_freeze01.json pin check (by explicit path; never anything under the running driver root).
"""
from copy import deepcopy
import hashlib
import json
from types import SimpleNamespace

import pytest

from tools.splendorust_cycle3_20261206 import common as c, execution, launch, stage_preparation as sp
from tools.splendorust_cycle3_training_stage_20261206 import admission
from conftest import REAL

P3 = 'outputs/splendorust_cycle3_preparation_20261206_01'
TEACHER = dict(model_id='cycle2_r0', weights_sha256=admission.TEACHER_WEIGHTS)
RR3 = 'tools/splendorust_cycle3_rerun_20261206/'
K = 7  # the rerun cell index


def rel(path):
    return path.relative_to(c.ROOT).as_posix()


def descriptor(name, n=0):
    return dict(path=f'{P3}/collection/synthetic/{name}.json', bytes=10 + n, sha256=f'{n:064x}')


class World:
    def __init__(self):
        self.plan = c.artifact(c.PLAN)
        self.implementation = c.publish(c.PREP / 'collection/prepared01/effective/implementation_plan.json',
                                        dict(identity=dict(c.IDENTITY), teacher=dict(TEACHER)))
        base = dict(plan=self.plan, implementation_plan=self.implementation, sources=[])
        self.science = c.publish(c.PREP / 'collection/scientific_freeze01.json',
                                 dict(base, purpose='scientific', driver_operations=['collection']))
        self.qualification = c.publish(c.PREP / 'collection/qualification_freeze01.json',
                                       dict(base, purpose='qualification', driver_operations=['collection_qualification']))
        self.audits = [dict(path=f'{P3}/collection/scientific_driver01/phases/audit_{i:03d}/observed_exit.json',
                            bytes=100 + i, sha256=f'{i:064x}') for i in range(admission.CELLS)]
        self.rows = []
        self.numbers = []
        self.comparisons = [dict(rerun=1, cell_index=K, equal=True)]
        self.rerun = SimpleNamespace(
            numbers=lambda: list(self.numbers), chain=lambda root: deepcopy(self.rows),
            check_stage=lambda stage, recompute=True: stage,
            validate_record=lambda record, deep=True: dict(record=record, audits=self.audits[:K]),
            require_comparisons=lambda record, own: list(self.comparisons),
            closeout_path=lambda n: c.PREP / f'reviews/collection_rerun_{n:02d}_closeout.json')

    # ------------------------------------------------ records
    def acceptance(self, driver, *, stage=None, component='collection', mode='acceptance', cells=None, **changes):
        folder = c.PREP / 'collection' / driver / 'phases' / 'acceptance'
        accepted = dict(status='accepted_cycle2_collection', training_games=4096, assessment_games=256,
                        training_updates=0, engineering_excluded=True, fresh_training_only=True,
                        raw_integrity=dict(status='passed'), cell_audits=[f'cell_{i:03d}' for i in range(272)],
                        teacher=dict(TEACHER), plan=self.implementation, training_manifest=descriptor('training', 1),
                        assessment_manifest=descriptor('assessment', 2), schedule=descriptor('schedule', 3))
        accepted.update(changes)
        result = c.publish(folder / 'worker' / 'collection_acceptance.json', accepted)
        request = c.publish(folder / 'request.json', dict(
            component=component, mode=mode, stage=stage or self.science, plan=self.plan,
            inputs=dict(cell_executions=list(self.audits if cells is None else cells))))
        return c.publish(folder / 'observed_exit.json', dict(request=request, payload=dict(result=result))), result

    def driver(self, name, *, kind='scientific', stage=None, resume_from=None, accepted=None, executions=None,
               payload=None, rerun_contract=None, status='passed'):
        root = c.PREP / 'collection' / name
        acceptance, result = accepted or self.acceptance(name)
        request = c.publish(root / 'driver_request.json', dict(
            schema='cycle2_driver_request_v1', operation='collection', stage=stage or self.science, plan=self.plan,
            root=rel(root), resume_from=resume_from))
        if name == 'scientific_driver01':  # the N6 pin names this synthetic request
            admission.FIRST_REQUEST.update(path=request['path'], sha256=request['sha256'])
        value = dict(status='passed', completed_games=4352, acceptance=acceptance, collection_result=result, **(payload or {}))
        driver_result = c.publish(root / 'driver_result.json', dict(
            status=status, payload=value,
            executions=list(self.audits) + [acceptance] if executions is None else executions))
        exit_item = c.publish(root / 'observed_driver_exit.json', dict(status='passed', request=request, result=driver_result))
        self.rows.append(dict(root=rel(root), kind=kind, rerun_contract=rerun_contract, request=request,
                              observed_exit=exit_item, driver_result=driver_result))
        return SimpleNamespace(root=root, request=request, exit=exit_item, result=driver_result, payload=value,
                               stage=stage or self.science, resume_from=resume_from)

    def check(self, d, *, schema=admission.SCIENTIFIC_CHECK_SCHEMA, closeout=None, **changes):
        value = dict(schema=schema, status='passed', actual_driver_exit=d.exit, stage=d.stage, resumed_from=d.resume_from,
                     acceptance=d.payload['acceptance'], collection_result=d.payload['collection_result'],
                     training_games=4096, assessment_games=256, completed_games=4352, training_updates=0,
                     all_exact_owned_and_observer_absent=True,
                     independent_closeout_required=closeout or rel(c.PREP / admission.SCIENTIFIC_CLOSEOUT))
        value.update(changes)
        return c.publish(d.root / 'collection_check.json', value)

    def closeout(self, check_item, *, path=None, **changes):
        template = admission.closeout_template(check_item)
        value = dict(template['required'], reviewer='test')
        value.update(changes)
        return c.publish(c.ROOT / (path or template['destination']), value)

    # ------------------------------------------------ cases
    def scientific(self, name='scientific_driver01', **changes):
        d = self.driver(name)
        check = self.check(d, **changes)
        return d, check

    def resumed(self):
        paused = self.driver('scientific_driver01', status='paused', executions=self.audits[:100])
        d = self.driver('scientific_driver01_resume01', kind='resume', resume_from=paused.exit)
        return d, self.check(d)

    def rerun_case(self, *, first='scientific_driver01', amended=True, review=True, sources=None, executions=None,
                   comparisons=None, accepted_stage=None):
        folder = f'{sp.GAMES3}/amended_rerun_01/cell_{K:04d}'
        cell_root = folder if amended else f'{sp.GAMES3}/cells/cell_{K:04d}'
        root = c.PREP / 'collection' / 'scientific_rerun_01'
        audit_request = c.publish(root / 'phases' / f'audit_{K:03d}' / 'request.json', dict(
            component='collection', mode='audit', inputs=dict(cell_root=str(c.ROOT / cell_root))))
        self.audits[K] = c.publish(root / 'phases' / f'audit_{K:03d}' / 'observed_exit.json', dict(request=audit_request))
        incident = c.publish(c.PREP / 'collection/rerun_01/incident.json', dict(
            rerun=1, cell_id=f'cell_{K:04d}', cell_index=K, destination=folder, original_scientific_stage=self.science))
        modules = [dict(path=RR3 + name, bytes=1000 + i, sha256=f'{i + 500:064x}')
                   for i, name in enumerate(('__init__.py', 'bridge.py', 'cli.py', 'launch.py', 'pipeline.py', 'rerun.py'))]
        package_review = c.publish(c.PREP / 'reviews/rerun_package01.json', dict(
            schema='stand_in_review', status='passed' if review else 'failed', approved=True, blocking_findings=[],
            package=RR3.rstrip('/'), package_files=modules + [dict(path=RR3 + 'tests/test_x.py', bytes=1, sha256='e' * 64)]))
        stage = c.publish(c.PREP / 'collection/rerun_01/scientific_rerun_freeze.json', dict(
            purpose='scientific', driver_operations=['collection'], plan=self.plan, implementation_plan=self.implementation,
            rerun_contract=incident,
            sources=(modules if sources is None else sources) + [descriptor('r3_common', 9)]))
        self.package_reviews = {RR3: package_review}
        admission.RERUN_PACKAGE_REVIEWS[RR3] = package_review
        self.driver(first, executions=[a for i, a in enumerate(self.audits) if i != K], accepted=(None, None))
        self.numbers = [1]
        accepted = self.acceptance('scientific_rerun_01', stage=accepted_stage)
        d = self.driver('scientific_rerun_01', kind='rerun', stage=stage, accepted=accepted, rerun_contract=incident,
                        executions=[self.audits[K], accepted[0]] if executions is None else executions,
                        payload=dict(rerun_comparisons=self.comparisons))
        check = self.check(d, schema=admission.RERUN_CHECK_SCHEMA,
                           closeout=rel(c.PREP / 'reviews/collection_rerun_01_closeout.json'),
                           original_scientific_stage=self.science, rerun_contract=incident,
                           rerun_comparisons=self.comparisons if comparisons is None else comparisons)
        return d, check


@pytest.fixture
def world(tmp_path, monkeypatch):
    root = tmp_path / 'ws'
    root.mkdir()
    prep = root / P3
    for attr, value in (('ROOT', root), ('PREP', prep), ('OUT', prep / 'cycle'), ('PLAN', prep / 'cycle' / 'plan.json')):
        monkeypatch.setattr(c, attr, value)
    c.publish(c.PLAN, dict(schema='stand_in_plan'))
    monkeypatch.setattr(execution, 'validate_stage', lambda item, plan_item: execution.read_bound(item))
    monkeypatch.setattr(execution, 'validate_exit', lambda receipt, request_item=None: receipt)

    def validate_driver_exit(item, *, paused=False):
        value = execution.read_bound(item)
        c.require(value['status'] == 'passed', 'Actual clean driver exit')
        result = execution.read_bound(value['result'])
        c.require(result['status'] == ('paused' if paused else 'passed'), 'Exact completed or paused driver state')
        return execution.read_bound(value['request']), result
    monkeypatch.setattr(launch, 'validate_driver_exit', validate_driver_exit)
    monkeypatch.setattr(admission, 'FIRST_REQUEST', {})       # World.driver fills it for scientific_driver01
    value = World()
    monkeypatch.setattr(admission, 'SCIENCE_FREEZE', dict(path=value.science['path'], sha256=value.science['sha256']))
    monkeypatch.setattr(admission, 'rerun_module', lambda: value.rerun)
    monkeypatch.setattr(admission, 'rerun_launch', lambda: SimpleNamespace(validate_driver_exit=validate_driver_exit))
    monkeypatch.setattr(admission, 'RERUN_PACKAGE_REVIEWS', {})  # rerun_case() adds its stand-in review
    return value


# ---------------------------------------------------------------- accepted cases

def test_admits_the_scientific_collection(world):
    d, check = world.scientific()
    closeout = world.closeout(check)
    item = admission.admit(check, closeout)
    assert item['path'] == f'{P3}/training/admission01/admission.json'
    value = admission.check(item)
    assert value['case'] == 'scientific' and value['rerun'] is None and value['chain'] == [f'{P3}/collection/scientific_driver01']
    assert value['collection_acceptance'] == d.payload['collection_result'] and value['collection_acceptance_exit'] == d.payload['acceptance']
    assert value['science_stage'] == value['collection_stage'] == world.science and value['implementation_plan'] == world.implementation
    assert value['teacher'] == TEACHER and value['identity'] == c.IDENTITY and value['actual_driver_exit'] == d.exit
    with pytest.raises(ValueError):
        admission.admit(check, closeout)  # written once


def test_admits_a_resumed_scientific_chain(world):
    d, check = world.resumed()
    value = admission.check(admission.admit(check, world.closeout(check)))
    assert value['case'] == 'scientific' and value['chain'] == [f'{P3}/collection/scientific_driver01',
                                                                f'{P3}/collection/scientific_driver01_resume01']


def test_admits_the_rerun_collection(world):
    d, check = world.rerun_case()
    value = admission.check(admission.admit(check, world.closeout(check)))
    assert value['case'] == 'rerun' and value['rerun'] == 1 and value['rerun_comparisons'] == world.comparisons
    assert value['science_stage'] == world.science and value['collection_stage'] == d.stage
    assert value['chain'] == [f'{P3}/collection/scientific_driver01', f'{P3}/collection/scientific_rerun_01']
    assert value['rerun_package_review'] == world.package_reviews[RR3]


def test_closeout_template_names_every_required_field(world):
    _, check = world.scientific()
    template = admission.closeout_template(check)
    assert template['destination'] == f'{P3}/reviews/collection_scientific_closeout01.json'
    assert template['required']['training_use_approved'] is True and template['required']['collection_check'] == check
    assert template['manual_checks'] == {} and not set(admission.RERUN_MANUAL_CHECKS) & set(template['required'])


def test_rerun_closeout_template_names_the_package_review_and_the_manual_checks(world):
    """Review 01 N7: rerun_package01's manual checks (its N1-N3) are recorded fields of the rerun closeout."""
    d, check = world.rerun_case()
    template = admission.closeout_template(check)
    assert template['destination'] == f'{P3}/reviews/collection_rerun_01_closeout.json'
    required = template['required']
    assert required['rerun_package_review'] == world.package_reviews[RR3]
    assert required['rerun_contract'] == execution.read_bound(d.stage)['rerun_contract']
    assert all(required[k] is True for k in admission.RERUN_MANUAL_CHECKS)
    assert set(template['manual_checks']) == set(admission.RERUN_MANUAL_CHECKS)


@pytest.mark.parametrize('change', [dict(incident_error_records_checked_in_full=False),
                                    dict(chain_starts_at_scientific_driver01_confirmed=None),
                                    dict(audit_k_from_amended_folder_confirmed='yes'),
                                    dict(rerun_package_review=None), dict(rerun_contract=None)])
def test_refuses_a_rerun_closeout_without_the_manual_checks(world, change):
    _, check = world.rerun_case()
    with pytest.raises(ValueError, match='manual incident checks'):
        admission.admit(check, world.closeout(check, **change))
    assert not (c.PREP / admission.DESTINATION).exists()


def test_refuses_a_rerun_closeout_that_omits_the_manual_checks(world):
    _, check = world.rerun_case()
    template = admission.closeout_template(check)
    value = {k: v for k, v in template['required'].items() if k not in admission.RERUN_MANUAL_CHECKS}
    closeout = c.publish(c.ROOT / template['destination'], dict(value, reviewer='test'))
    with pytest.raises(ValueError, match='manual incident checks'):
        admission.admit(check, closeout)


# ---------------------------------------------------------------- N6: the pinned stage and first request

@pytest.mark.parametrize('case', ['scientific', 'resumed', 'rerun'])
def test_refuses_a_scientific_stage_other_than_the_pinned_freeze(world, monkeypatch, case):
    _, check = dict(scientific=world.scientific, resumed=world.resumed, rerun=world.rerun_case)[case]()
    closeout = world.closeout(check)
    monkeypatch.setattr(admission, 'SCIENCE_FREEZE', dict(admission.SCIENCE_FREEZE, sha256='0' * 64))
    with pytest.raises(ValueError, match=r'pinned scientific collection stage scientific_freeze01 \(N6\)'):
        admission.admit(check, closeout)
    assert not (c.PREP / admission.DESTINATION).exists()


@pytest.mark.parametrize('case', ['scientific', 'resumed', 'rerun'])
def test_refuses_a_first_driver_request_other_than_the_pinned_one(world, monkeypatch, case):
    _, check = dict(scientific=world.scientific, resumed=world.resumed, rerun=world.rerun_case)[case]()
    closeout = world.closeout(check)
    monkeypatch.setattr(admission, 'FIRST_REQUEST', dict(admission.FIRST_REQUEST, sha256='0' * 64))
    with pytest.raises(ValueError, match=r'pinned collection/scientific_driver01 request \(N6\)'):
        admission.admit(check, closeout)


def test_refuses_a_first_driver_that_ran_another_stage(world):
    paused = world.driver('scientific_driver01', status='paused', stage=world.qualification, executions=world.audits[:100])
    d = world.driver('scientific_driver01_resume01', kind='resume', resume_from=paused.exit)
    check = world.check(d)
    with pytest.raises(ValueError, match='runs the pinned scientific stage'):
        admission.admit(check, world.closeout(check))


def test_n6_pins_name_the_running_collection():
    """The scientific freeze pin equals the real record's bytes (outside the running driver root). The first driver's
    request is inside the running driver root, so only its path is checked here, never its bytes."""
    raw = (REAL / admission.SCIENCE_FREEZE['path']).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == admission.SCIENCE_FREEZE['sha256']
    assert admission.SCIENCE_FREEZE['path'] == f'{P3}/collection/scientific_freeze01.json'
    assert admission.FIRST_REQUEST == dict(
        path=f'{P3}/collection/scientific_driver01/driver_request.json',
        sha256='b348b850fa105925ab7cf98a0033e57a52c3f48098822820543b211717acd941')


# ---------------------------------------------------------------- refusals

@pytest.mark.parametrize('change', [dict(status='failed'), dict(approved=False), dict(blocking_findings=['F1']),
                                    dict(training_use_approved=False), dict(schema='cycle3_collection_closeout_v0'),
                                    dict(collection_acceptance=None)])
def test_refuses_a_failed_closeout(world, change):
    _, check = world.scientific()
    closeout = world.closeout(check, **change)
    with pytest.raises(ValueError):
        admission.admit(check, closeout)
    assert not (c.PREP / admission.DESTINATION).exists()


def test_refuses_a_missing_or_misplaced_closeout(world):
    _, check = world.scientific()
    misplaced = world.closeout(check, path=f'{P3}/reviews/another_closeout.json')
    with pytest.raises(ValueError, match='The closeout the self-check names'):
        admission.admit(check, misplaced)
    missing = dict(path=f'{P3}/reviews/collection_scientific_closeout01.json', bytes=10, sha256='0' * 64)
    with pytest.raises((ValueError, OSError)):
        admission.admit(check, missing)
    assert not (c.PREP / admission.DESTINATION).exists()


def test_refuses_a_chain_not_starting_at_scientific_driver01(world):
    _, check = world.scientific(name='scientific_driver02')
    with pytest.raises(ValueError, match='scientific_driver01'):
        admission.admit(check, world.closeout(check))


def test_refuses_a_rerun_chain_not_starting_at_scientific_driver01(world):
    _, check = world.rerun_case(first='scientific_driver02')
    with pytest.raises(ValueError, match='scientific_driver01'):
        admission.admit(check, world.closeout(check))


def test_refuses_a_scientific_chain_that_contains_a_rerun(world):
    _, check = world.scientific()
    world.rows.append(dict(world.rows[0], kind='rerun', root=f'{P3}/collection/scientific_rerun_01'))
    with pytest.raises(ValueError, match='without reruns'):
        admission.admit(check, world.closeout(check))


def test_refuses_audit_k_not_from_its_amended_folder(world):
    _, check = world.rerun_case(amended=False)
    with pytest.raises(ValueError, match='amended_rerun_NN'):
        admission.admit(check, world.closeout(check))


def test_refuses_an_accepted_audit_from_outside_the_chain(world):
    _, check = world.rerun_case(executions=[])
    with pytest.raises(ValueError, match='driver of this chain'):
        admission.admit(check, world.closeout(check))


def test_refuses_an_unreviewed_rerun_package(world):
    other = [dict(path='tools/splendorust_cycle3_rerun_v2_20261210/rerun.py', bytes=1, sha256='f' * 64)]
    _, check = world.rerun_case(sources=other)
    with pytest.raises(ValueError, match='independent package review'):
        admission.admit(check, world.closeout(check))


def test_refuses_rerun_sources_that_differ_from_the_review(world):
    changed = [dict(path=RR3 + 'rerun.py', bytes=1, sha256='f' * 64)]
    _, check = world.rerun_case(sources=changed)
    with pytest.raises(ValueError, match='reviewed package modules'):
        admission.admit(check, world.closeout(check))


def test_refuses_a_failed_rerun_package_review(world):
    _, check = world.rerun_case(review=False)
    with pytest.raises(ValueError, match='Passed independent rerun package review'):
        admission.admit(check, world.closeout(check))


def test_refuses_unequal_rerun_comparisons(world):
    _, check = world.rerun_case(comparisons=[dict(rerun=1, cell_index=K, equal=False)])
    with pytest.raises(ValueError, match='compared exactly'):
        admission.admit(check, world.closeout(check))


@pytest.mark.parametrize('teacher', [dict(model_id='larger_r0', weights_sha256=admission.TEACHER_WEIGHTS),
                                     dict(model_id='cycle2_r0', weights_sha256='1965afb0' + '0' * 56)])
def test_refuses_the_wrong_teacher(world, teacher):
    d = world.driver('scientific_driver01', accepted=world.acceptance('scientific_driver01', teacher=teacher))
    check = world.check(d)
    with pytest.raises(ValueError, match='cycle2_r0 teacher'):
        admission.admit(check, world.closeout(check))


@pytest.mark.parametrize('change', [dict(training_games=4095), dict(assessment_games=255), dict(training_updates=1),
                                    dict(cell_audits=['x'] * 271), dict(status='accepted_cycle2_qualification'),
                                    dict(raw_integrity=dict(status='failed')), dict(engineering_excluded=False)])
def test_refuses_wrong_acceptance_counts_or_status(world, change):
    d = world.driver('scientific_driver01', accepted=world.acceptance('scientific_driver01', **change))
    check = world.check(d)
    with pytest.raises(ValueError):
        admission.admit(check, world.closeout(check))


@pytest.mark.parametrize('change', [dict(completed_games=4351), dict(training_games=4095), dict(training_updates=1),
                                    dict(status='failed'), dict(all_exact_owned_and_observer_absent=False)])
def test_refuses_wrong_self_check_counts(world, change):
    _, check = world.scientific(**change)
    with pytest.raises(ValueError):
        admission.admit(check, world.closeout(check))


def test_refuses_an_acceptance_over_fewer_than_272_audits(world):
    d = world.driver('scientific_driver01', accepted=world.acceptance('scientific_driver01', cells=world.audits[:271]))
    check = world.check(d)
    with pytest.raises(ValueError, match='272'):
        admission.admit(check, world.closeout(check))


@pytest.mark.parametrize('schema', ['cycle3_collection_qualification_self_check_v1', 'cycle2_collection_self_check_v1', None])
def test_refuses_a_self_check_schema_mismatch(world, schema):
    _, check = world.scientific(schema=schema)
    with pytest.raises(ValueError, match='Unknown collection self-check schema'):
        admission.evaluate(check, dict(path=f'{P3}/reviews/x.json', bytes=1, sha256='0' * 64))


def test_refuses_a_rerun_self_check_on_a_scientific_driver(world):
    _, check = world.scientific(schema=admission.RERUN_CHECK_SCHEMA)
    with pytest.raises((ValueError, KeyError)):
        admission.admit(check, world.closeout(check))


@pytest.mark.parametrize('source', ['qualification_stage', 'fixture_component', 'qualification_mode', 'other_plan'])
def test_refuses_an_acceptance_from_a_qualification_or_fixture(world, source):
    kwargs = dict(qualification_stage=dict(stage=world.qualification), fixture_component=dict(component='fixture'),
                  qualification_mode=dict(mode='qualification'), other_plan={})[source]
    accepted = world.acceptance('scientific_driver01', **kwargs)
    if source == 'other_plan':
        request_item = execution.read_bound(accepted[0])['request']
        changed = dict(execution.read_bound(request_item), plan=dict(world.plan, sha256='0' * 64))
        folder = c.PREP / 'collection/scientific_driver01/phases/acceptance_other'
        request_item = c.publish(folder / 'request.json', changed)
        accepted = (c.publish(folder / 'observed_exit.json', dict(request=request_item, payload=dict(result=accepted[1]))),
                    accepted[1])
    d = world.driver('scientific_driver01', accepted=accepted)
    check = world.check(d)
    with pytest.raises(ValueError, match='not a qualification or fixture'):
        admission.admit(check, world.closeout(check))


def test_refuses_a_qualification_driver_as_the_collection(world):
    d = world.driver('scientific_driver01', stage=world.qualification)
    check = world.check(d)
    with pytest.raises(ValueError, match='frozen scientific collection stage'):
        admission.admit(check, world.closeout(check))


@pytest.mark.parametrize('where', ['driver_root', 'incident_folder'])
def test_refuses_while_a_rerun_is_pending(world, where):
    _, check = world.scientific()
    closeout = world.closeout(check)
    if where == 'driver_root':
        (c.PREP / 'collection' / 'scientific_rerun_01').mkdir()
    else:
        world.numbers = [1]
    assert admission.pending_reruns() == [1]
    with pytest.raises(ValueError, match='No rerun is pending'):
        admission.admit(check, closeout)


def test_a_later_rerun_invalidates_a_written_admission(world):
    _, check = world.scientific()
    item = admission.admit(check, world.closeout(check))
    assert admission.check(item)['case'] == 'scientific'
    (c.PREP / 'collection' / 'scientific_rerun_01_resume01').mkdir(parents=True)
    with pytest.raises(ValueError, match='No rerun is pending'):
        admission.check(item)


def test_a_rerun_admission_blocks_on_a_second_rerun(world):
    _, check = world.rerun_case()
    closeout = world.closeout(check)
    world.numbers = [1, 2]
    with pytest.raises(ValueError, match='No rerun is pending'):
        admission.admit(check, closeout)


def test_check_re_derives_the_admission(world):
    _, check = world.scientific()
    item = admission.admit(check, world.closeout(check))
    value = execution.read_bound(item)
    forged = c.publish(c.PREP / 'training/admission02/admission.json', dict(value, case='rerun'))
    with pytest.raises(ValueError, match='re-derived'):
        admission.check(forged)
    misplaced = c.publish(c.PREP / 'collection/admission.json', value)
    with pytest.raises(ValueError, match='under P3/training'):
        admission.check(misplaced)


def test_rerun_package_review_pin_matches_the_real_review():
    """The F8 table names the reviewed rerun package review byte for byte, and it covers the RR3 modules today."""
    (package, item), = admission.RERUN_PACKAGE_REVIEWS.items()
    raw = (REAL / item['path']).read_bytes()
    assert (len(raw), hashlib.sha256(raw).hexdigest()) == (item['bytes'], item['sha256'])
    review = json.loads(raw)
    assert review['status'] == 'passed' and review['approved'] is True and review['blocking_findings'] == []
    assert review['package'] + '/' == package
    modules = {x['path']: x for x in review['package_files'] if '/' not in x['path'][len(package):]}
    current = {f'{package}{p.name}': p for p in (REAL / package).glob('*.py')}
    assert set(modules) == set(current)
    for path, file in current.items():
        data = file.read_bytes()
        assert (modules[path]['bytes'], modules[path]['sha256']) == (len(data), hashlib.sha256(data).hexdigest()), path
