"""D9: the scientific training driver request, validated by the frozen launch.request, with stand-ins.

Stand-ins (as in the RR3 tests): the R3 root paths point at a temporary workspace; validate_stage reads the stage;
validate_exit returns the receipt; check_release accepts; cycle_clock.release returns a fixed release; the admission,
package-review and source-bridge checks (tested in their own modules) return fixed values. request.py, the stage
checks it calls (check_qualification, same_stage, check_qualification_closeout) and launch.request run unchanged.
Review 01: B1 (request inputs and accept bound to the admitted collection), N3 (hash-pinned launch), N5 (the closeout
binds its qualification stage), N11 (driver roots P3/training/scientific_driverNN only), each with refusals.
"""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from tools.splendorust_cycle3_20261206 import (collection_stage as cs, common as c, cycle_clock, execution, launch,
                                               pipeline)
from tools.splendorust_cycle3_training_stage_20261206 import admission, bridge, cli, request as rq, stage as st
from conftest import REAL

P3 = 'outputs/splendorust_cycle3_preparation_20261206_01'


def item(name, n=0):
    return dict(path=f'{P3}/{name}', bytes=10 + n, sha256=f'{n:064x}')


class World:
    def __init__(self):
        self.plan = c.artifact(c.PLAN)
        self.release = dict(clock=item('cycle/cycle_clock.json', 1), boot_identity=item('cycle/boot.json', 2),
                            model_unix_deadline=4.0e9)
        self.acceptance, self.acceptance_exit = item('collection/acc.json', 3), item('collection/acc_exit.json', 4)
        self.admission = c.publish(c.PREP / admission.DESTINATION, dict(schema=admission.SCHEMA, status='admitted'))
        self.base = dict(schema='cycle2_stage_freeze_v1', plan=self.plan, implementation_plan=item('impl.json', 5),
                         sources=[item('src.py', 6)], runtime_inputs=[], runtime_rebindings=[],
                         allowed_modes=st.training_modes(), cacheable_modes=[], controller_cpus=list(st.CONTROLLER_CPUS),
                         original_clocks_required=True, observed_exit_required=True, automatic_retries=0,
                         training_package_review=item('reviews/training_package02.json', 7),
                         collection_admission=self.admission, training_source_bridge=item('training/source_bridge01.json', 8))
        self.qfreeze = self.freeze('training/qualification_freeze01.json', purpose='qualification')

    def freeze(self, path, *, purpose, **changes):
        value = dict(self.base, purpose=purpose, driver_operations=[] if purpose == 'qualification' else ['training'],
                     stage_seconds=st.QUALIFICATION_SECONDS if purpose == 'qualification' else st.SCIENTIFIC_SECONDS,
                     independent_review=item(f'reviews/{path.replace("/", "_")}', 9))
        value.update(changes)
        return c.publish(c.PREP / path, value)

    def qualification(self, folder='training/actual_qualification01', *, stage=None, mode='qualification', **inner):
        root = c.PREP / folder
        cqe = item('collection/actual_qualification01/phases/counterexamples/observed_exit.json', 11)
        value = dict(schema='cycle2_training_qualification_v1', status='passed', optimizer_calls=16,
                     scientific_optimizer_calls=0, assessment_records_read=0, production_fit_launched=False,
                     full_and_partial_batches_exact=True, actual_production_cache_and_batch_checked=True,
                     old_optimizer_or_rng_restored_as_initializer=False, initializer_weights_sha256=bridge.PARENT_WEIGHTS,
                     collection_qualification_exit=cqe, **c.IDENTITY)
        value.update(inner)
        result = c.publish(root / 'worker' / 'qualification.json', value)
        request = c.publish(root / 'request.json', dict(
            component='training', mode=mode, stage=stage or self.qfreeze, plan=self.plan, release=self.release,
            inputs=dict(collection_qualification_exit=cqe, engineering_games=[])))
        return c.publish(root / 'observed_exit.json', dict(request=request, payload=dict(result=result))), result

    def closeout(self, exit_item, *, path=None, **changes):
        template = st.qualification_closeout_template(exit_item)
        value = dict(template['required'], reviewer='test')
        value.update(changes)
        return c.publish(c.ROOT / (path or template['destination']), value)

    def scientific(self, path='training/scientific_freeze01.json', *, exit_item=None, result=None, closeout=None,
                   qfreeze=None, **changes):
        if exit_item is None:
            exit_item, result = self.qualification()
        closeout = closeout or self.closeout(exit_item)
        bindings = dict(training_qualification_freeze=qfreeze or self.qfreeze, training_qualification_exit=exit_item,
                        training_qualification_result=result, training_qualification_closeout=closeout)
        return self.freeze(path, purpose='scientific', **{**bindings, **changes}), exit_item


@pytest.fixture
def world(tmp_path, monkeypatch):
    root = tmp_path / 'ws'
    root.mkdir()
    prep = root / P3
    for attr, value in (('ROOT', root), ('PREP', prep), ('OUT', prep / 'cycle'), ('PLAN', prep / 'cycle' / 'plan.json')):
        monkeypatch.setattr(c, attr, value)
    c.publish(c.PLAN, dict(schema='stand_in_plan'))
    monkeypatch.setattr(execution, 'validate_stage', lambda item, plan_item: (
        c.require(plan_item == c.artifact(c.PLAN), 'Stand-in plan') or execution.read_bound(item)))
    monkeypatch.setattr(execution, 'validate_exit', lambda receipt, request_item=None: receipt)
    monkeypatch.setattr(execution, 'check_release', lambda release, plan: None)
    value = World()
    monkeypatch.setattr(cycle_clock, 'release', lambda: deepcopy(value.release))

    def admitted(admission_item, *, recompute=True):
        c.require(admission_item == value.admission, 'The stand-in admission')
        return dict(collection_acceptance=value.acceptance, collection_acceptance_exit=value.acceptance_exit,
                    rerun=None, case='scientific')
    monkeypatch.setattr(admission, 'check', admitted)
    monkeypatch.setattr(st, 'check_package_review', lambda item: {'status': 'passed'})
    monkeypatch.setattr(st, 'check_source_bridge', lambda item: {'status': 'passed'})
    monkeypatch.setattr(launch, 'launch', lambda item: pytest.fail('launch.launch must not run in tests'))
    return value


# ---------------------------------------------------------------- the written request

def test_train_all_reads_exactly_these_inputs():
    text = (REAL / 'tools/splendorust_cycle3_20261206/pipeline.py').read_text(encoding='utf-8')
    assert "inputs['training_qualification_exit']" in text
    assert "for k in ('collection_acceptance','collection_acceptance_exit')" in text
    assert set(rq.INPUT_KEYS) == {'training_qualification_exit', 'collection_acceptance', 'collection_acceptance_exit'}
    assert hasattr(pipeline.Driver, 'train_all')


def test_request_passes_the_frozen_launch_request(world):
    stage, exit_item = world.scientific()
    written = rq.write(stage, exit_item, world.admission)
    assert written['path'] == f'{P3}/training/scientific_driver01/driver_request.json'
    value = launch.request(written)
    assert set(value) == set(rq.FIELDS) and value['operation'] == 'training' and value['resume_from'] is None
    assert value['inputs'] == dict(training_qualification_exit=exit_item, collection_acceptance=world.acceptance,
                                   collection_acceptance_exit=world.acceptance_exit)
    assert value['seconds'] == st.SCIENTIFIC_SECONDS and value['controller_cpus'] == st.CONTROLLER_CPUS
    assert value['release'] == world.release and value['stage'] == stage
    clock = execution.read_bound(value['stage_clock'])
    assert clock['operation'] == 'training' and clock['seconds'] == st.SCIENTIFIC_SECONDS
    assert rq.check_request(written) == value
    assert rq.launch_command(written)[-4:] == ['--request', written['path'], '--sha256', written['sha256']]
    assert rq.frozen_launch_command(written)[-2:] == ['--sha256', written['sha256']]


def test_request_is_written_once(world):
    stage, exit_item = world.scientific()
    rq.write(stage, exit_item, world.admission)
    with pytest.raises(ValueError, match='Fresh driver attempt'):
        rq.write(stage, exit_item, world.admission)


def refused(world, stage, exit_item, admission_item=None, match=None, errors=ValueError):
    with pytest.raises(errors, match=match):
        rq.write(stage, exit_item, admission_item or world.admission)
    assert not (c.PREP / st.DRIVER_ROOT).exists()


# ---------------------------------------------------------------- refusals

def test_refuses_a_stage_mismatch(world):
    stage, exit_item = world.scientific()
    other, _ = world.qualification('training/actual_qualification02')
    refused(world, stage, other, match='The qualification this stage binds')
    refused(world, world.qfreeze, exit_item, match='Frozen scientific training stage')


@pytest.mark.parametrize('change', [dict(driver_operations=['collection']), dict(stage_seconds=st.QUALIFICATION_SECONDS),
                                    dict(allowed_modes=st.training_modes()[:11])])
def test_refuses_a_stage_other_than_the_frozen_training_contract(world, change):
    stage, exit_item = world.scientific(**change)
    refused(world, stage, exit_item, match='Frozen scientific training stage')


def test_refuses_a_qualification_under_another_freeze(world):
    other = world.freeze('training/qualification_freeze02.json', purpose='qualification')
    exit_item, result = world.qualification(stage=other)
    stage, _ = world.scientific(exit_item=exit_item, result=result)
    refused(world, stage, exit_item, match='under this qualification freeze')


@pytest.mark.parametrize('mode', ['fit_r0', 'offline', 'cache_train'])
def test_refuses_a_non_qualification_mode(world, mode):
    exit_item, result = world.qualification(mode=mode)
    with pytest.raises(ValueError, match='Actual owned training qualification'):
        world.scientific(exit_item=exit_item, result=result)  # even the closeout template refuses it
    stage = world.freeze('training/scientific_freeze_x.json', purpose='scientific', training_qualification_freeze=world.qfreeze,
                         training_qualification_exit=exit_item, training_qualification_result=result,
                         training_qualification_closeout=item('reviews/training_qualification01_closeout.json', 12))
    refused(world, stage, exit_item, match='Actual owned training qualification')


@pytest.mark.parametrize('inner', [dict(status='failed'), dict(optimizer_calls=15), dict(scientific_optimizer_calls=1),
                                   dict(assessment_records_read=3), dict(production_fit_launched=True),
                                   dict(initializer_weights_sha256=bridge.OLD_WEIGHTS),
                                   dict(old_optimizer_or_rng_restored_as_initializer=True),
                                   dict(catalogue_sha256='0' * 64), dict(schema='cycle2_fixture_v1')])
def test_refuses_a_failed_qualification(world, inner):
    exit_item, result = world.qualification(**inner)
    with pytest.raises(ValueError, match='Passed actual training qualification'):
        st.qualification_closeout_template(exit_item)
    stage = world.freeze('training/scientific_freeze_x.json', purpose='scientific', training_qualification_freeze=world.qfreeze,
                         training_qualification_exit=exit_item, training_qualification_result=result,
                         training_qualification_closeout=item('reviews/training_qualification01_closeout.json', 12))
    refused(world, stage, exit_item, match='Passed actual training qualification')


def test_refuses_a_missing_closeout(world):
    exit_item, result = world.qualification()
    missing = item('reviews/training_qualification01_closeout.json', 12)
    stage, _ = world.scientific(exit_item=exit_item, result=result, closeout=missing)
    refused(world, stage, exit_item, errors=(ValueError, OSError))


@pytest.mark.parametrize('change', [dict(status='failed'), dict(approved=False), dict(blocking_findings=['Q1']),
                                    dict(schema='cycle3_independent_collection_closeout_v1'),
                                    dict(qualification_result=item('x.json')),
                                    dict(qualification_stage=item('training/qualification_freeze02.json', 17)),
                                    dict(qualification_stage=None)])
def test_refuses_a_failed_closeout(world, change):
    exit_item, result = world.qualification()
    closeout = world.closeout(exit_item, **change)
    stage, _ = world.scientific(exit_item=exit_item, result=result, closeout=closeout)
    refused(world, stage, exit_item, match='Independent closeout of this exact qualification')


def test_closeout_binds_the_qualification_stage_and_re_checks_the_exit(world):
    """Review 01 N5: the closeout is checked against the stage and exit it covers (qualification under that freeze)."""
    exit_item, result = world.qualification()
    closeout = world.closeout(exit_item)
    assert execution.read_bound(closeout)['qualification_stage'] == world.qfreeze
    assert st.check_qualification_closeout(closeout, exit_item, result, world.qfreeze)['reviewer'] == 'test'
    other = world.freeze('training/qualification_freeze02.json', purpose='qualification')
    with pytest.raises(ValueError, match='Independent closeout of this exact qualification'):
        st.check_qualification_closeout(closeout, exit_item, result, other)
    scientific = world.freeze('training/scientific_x.json', purpose='scientific')
    forged = world.closeout(exit_item, path=f'{P3}/reviews/forged_closeout.json', qualification_stage=scientific)
    with pytest.raises(ValueError, match='Independent closeout|under this qualification freeze'):
        st.check_qualification_closeout(forged, exit_item, result, scientific)


def test_closeout_refuses_a_stage_that_is_not_a_training_qualification_stage(world, monkeypatch):
    exit_item, result = world.qualification()
    closeout = world.closeout(exit_item)
    real = execution.validate_stage
    monkeypatch.setattr(execution, 'validate_stage', lambda item, plan_item: dict(
        real(item, plan_item), allowed_modes=st.training_modes()[:-1]))
    with pytest.raises(ValueError, match='frozen training qualification stage'):
        st.check_qualification_closeout(closeout, exit_item, result, world.qfreeze)


def test_refuses_a_closeout_outside_the_reviews_folder(world):
    exit_item, result = world.qualification()
    closeout = world.closeout(exit_item, path=f'{P3}/training/my_closeout.json')
    stage, _ = world.scientific(exit_item=exit_item, result=result, closeout=closeout)
    refused(world, stage, exit_item, match='Independent closeout of this exact qualification')


@pytest.mark.parametrize('key,value', [('sources', []), ('implementation_plan', item('impl2.json', 13)),
                                       ('cacheable_modes', ['offline']), ('runtime_inputs', [item('rt', 14)])])
def test_refuses_a_scientific_stage_other_than_the_qualified_one(world, key, value):
    stage, exit_item = world.scientific(**{key: value})
    refused(world, stage, exit_item, match='differ only in|Same qualified trainer')


def test_refuses_another_admission(world):
    stage, exit_item = world.scientific()
    other = c.publish(c.PREP / 'training/admission02/admission.json', dict(schema=admission.SCHEMA, status='admitted'))
    refused(world, stage, exit_item, other, match='The admitted collection this stage binds')


def test_refuses_another_cycle_clock(world, monkeypatch):
    stage, exit_item = world.scientific()
    monkeypatch.setattr(cycle_clock, 'release', lambda: dict(world.release, boot_identity=item('cycle/boot2.json', 15)))
    refused(world, stage, exit_item, match="qualification's original cycle clock")


def test_refuses_an_unadmitted_collection(world, monkeypatch):
    stage, exit_item = world.scientific()

    def not_admitted(item, *, recompute=True):
        raise ValueError('CYCLE2: No rerun is pending above the admitted collection')
    monkeypatch.setattr(admission, 'check', not_admitted)
    refused(world, stage, exit_item, match='No rerun is pending')


# ---------------------------------------------------------------- hand-written requests

def rewritten(world, written, name, change, *, folder='training'):
    value = execution.read_bound(written)
    root = c.PREP / folder / name
    value = dict(value, root=root.relative_to(c.ROOT).as_posix())
    change(value)
    return c.publish(root / 'driver_request.json', value)


OTHER_COLLECTION = dict(collection_acceptance=item('collection/other_acceptance.json', 40),
                        collection_acceptance_exit=item('collection/other_acceptance_exit.json', 41))


@pytest.mark.parametrize('n,change,match', [
    (2, lambda v: v['inputs'].pop('collection_acceptance_exit'), 'exactly the three'),
    (3, lambda v: v['inputs'].update(training_cache={'path': 'x'}), 'exactly the three'),
    (4, lambda v: v.pop('inputs'), 'exactly the three'),
    (5, lambda v: v.update(inputs=[]), 'exactly the three'),
    (6, lambda v: v['inputs'].update(training_qualification_exit=item('q2.json', 16)), 'bound by the frozen stage'),
    (7, lambda v: v.update(operation='collection'), 'Exact reviewed driver operation'),
    (8, lambda v: v.update(seconds=100.0), 'Original bounded driver phase clock'),
    (9, lambda v: v['inputs'].update(OTHER_COLLECTION), r'admitted collection and the bound qualification \(B1\)'),
    (10, lambda v: v['inputs'].update(collection_acceptance=OTHER_COLLECTION['collection_acceptance']), r'\(B1\)'),
    (11, lambda v: v['inputs'].update(collection_acceptance_exit=OTHER_COLLECTION['collection_acceptance_exit']), r'\(B1\)')])
def test_check_request_refuses_a_hand_written_request(world, n, change, match):
    stage, exit_item = world.scientific()
    written = rq.write(stage, exit_item, world.admission)
    with pytest.raises(ValueError, match=match):
        rq.check_request(rewritten(world, written, f'scientific_driver{n:02d}', change))


def test_review01_b1_probe_is_refused_by_request_launch_and_accept(world, monkeypatch):
    """Review 01 B1: a hand-written request in a fresh root with another accepted collection passed check_request,
    check_stage and launch_request. Now every entry refuses it before launch.launch."""
    stage, exit_item = world.scientific()
    written = rq.write(stage, exit_item, world.admission)
    probe = rewritten(world, written, 'scientific_driver02', lambda v: v['inputs'].update(OTHER_COLLECTION))
    with pytest.raises(ValueError, match=r'\(B1\)'):
        rq.check_request(probe)
    monkeypatch.setattr(cs, 'shell_job', lambda: dict(in_job=False, breakaway_ok=None, can_launch=True))
    with pytest.raises(ValueError, match=r'\(B1\)'):
        cli.launch_request(probe, probe['sha256'])
    run = trained(world, monkeypatch, request=probe)
    with pytest.raises(ValueError, match=r'\(B1\)'):
        cli.accept(run.exit)
    assert not (c.PREP / 'training/training_check.json').exists()


@pytest.mark.parametrize('folder,name', [('collection', 'scientific_driver02'), ('training', 'driver_x'),
                                         ('training', 'scientific_driver2'), ('training/sub', 'scientific_driver02'),
                                         ('training', 'actual_qualification02')])
def test_check_request_refuses_a_root_outside_training_scientific_drivers(world, folder, name):
    """Review 01 N11."""
    stage, exit_item = world.scientific()
    written = rq.write(stage, exit_item, world.admission)
    with pytest.raises(ValueError, match='Driver root training/scientific_driverNN only'):
        rq.check_request(rewritten(world, written, name, lambda v: None, folder=folder))


@pytest.mark.parametrize('root', ['collection/scientific_driver02', 'training/driver_x', 'scientific_driver02',
                                  'training/scientific_driver02/x', '../training/scientific_driver02',
                                  'training/../collection/scientific_driver02'])
def test_write_refuses_a_root_outside_training_scientific_drivers(world, root):
    """Review 01 N11: request --root is P3/training/scientific_driverNN only; nothing is written."""
    stage, exit_item = world.scientific()
    with pytest.raises(ValueError, match='Driver root training/scientific_driverNN only'):
        rq.write(stage, exit_item, world.admission, root=root)
    assert not (c.PREP / 'training' / 'scientific_driver02').exists() and not (c.PREP / 'collection').exists()


def test_write_accepts_another_scientific_driver_root(world):
    stage, exit_item = world.scientific()
    written = rq.write(stage, exit_item, world.admission, root='training/scientific_driver02')
    assert written['path'] == f'{P3}/training/scientific_driver02/driver_request.json'
    assert rq.check_request(written)['root'] == f'{P3}/training/scientific_driver02'


def test_cli_launch_refuses_inside_a_job_and_checks_before_launching(world, monkeypatch):
    stage, exit_item = world.scientific()
    written = rq.write(stage, exit_item, world.admission)
    monkeypatch.setattr(cs, 'shell_job', lambda: dict(in_job=True, breakaway_ok=False, can_launch=False))
    with pytest.raises(ValueError, match="Terminal tab"):
        cli.launch_request(written, written['sha256'])
    launched = []
    monkeypatch.setattr(cs, 'shell_job', lambda: dict(in_job=False, breakaway_ok=None, can_launch=True))
    monkeypatch.setattr(launch, 'launch', lambda request_item: launched.append(request_item) or 'launched')
    assert cli.launch_request(written, written['sha256']) == 'launched' and launched == [written]


@pytest.mark.parametrize('sha', ['0' * 64, None, '', 'B' * 64])
def test_cli_launch_refuses_a_request_without_its_pinned_sha256(world, monkeypatch, sha):
    """Review 01 N3: launch --request P --sha256 H; a mismatch refuses before the Job check and every other check."""
    stage, exit_item = world.scientific()
    written = rq.write(stage, exit_item, world.admission)
    monkeypatch.setattr(cs, 'shell_job', lambda: pytest.fail('Job check before the hash pin'))
    with pytest.raises(ValueError, match='pinned sha256'):
        cli.launch_request(written, sha)


def test_cli_launch_refuses_a_request_changed_after_it_was_printed(world, monkeypatch):
    stage, exit_item = world.scientific()
    written = rq.write(stage, exit_item, world.admission)
    printed = rq.launch_command(written)
    path = c.resolve(written)
    path.write_bytes(path.read_bytes() + b' ')
    monkeypatch.setattr(launch, 'launch', lambda request_item: pytest.fail('launched a changed request'))
    monkeypatch.setattr(cs, 'shell_job', lambda: dict(in_job=False, breakaway_ok=None, can_launch=True))
    with pytest.raises(ValueError, match='pinned sha256'):
        cli.launch_request(cli.item_of(printed[printed.index('--request') + 1]), printed[printed.index('--sha256') + 1])


def test_cli_main_launch_requires_the_sha256(monkeypatch, capsys):
    from tools import future_training_rules_20261021 as guard
    monkeypatch.setattr(guard, 'verify_runtime_sources', lambda: None)
    monkeypatch.setattr(cli, 'launch_request', lambda *a, **k: pytest.fail('launched without --sha256'))
    with pytest.raises(SystemExit):
        cli.main(['launch', '--request', f'{P3}/training/scientific_driver01/driver_request.json'])
    assert '--sha256' in capsys.readouterr().err


# ---------------------------------------------------------------- accept (B1): the trained population is the admitted one

def trained(world, monkeypatch, *, request=None, source=None, parts=None):
    """A stand-in passed training driver: the records TR3 writes (cache manifests and acceptances, commitment,
    offline result) with only the fields check_population reads, under the driver root; the seal stand-in is
    validate_commitment = read_bound (the real one re-derives sealed_population from the same fields)."""
    parts = parts or {}
    if request is None:
        stage, exit_item = world.scientific()
        request = rq.write(stage, exit_item, world.admission)
    value = execution.read_bound(request)
    root = c.ROOT / value['root']
    source = source or dict(collection_acceptance=world.acceptance, collection_acceptance_exit=world.acceptance_exit)

    def record(name, **fields):
        return c.publish(root / 'phases' / name, dict(fields, **parts.get(name.split('/')[0], {})))
    manifest_fields = dict(schema='cycle2_cache_v1', qualification_only=False, historical_data_relabelled=False, **source)
    train_manifest = record('training_cache/worker/cache_manifest.json', role='train', commitment=None, **manifest_fields)
    train = record('training_cache_audit/worker/cache_acceptance.json', schema='cycle2_cache_acceptance_v1',
                   status='independently_verified', role='train', manifest=train_manifest)
    population = dict(training_cache_acceptance=train, training_cache_manifest=train_manifest, **source)
    population.update(parts.get('population', {}))
    models = [dict(id=f'cycle3_r{i}', weights_sha256=f'{i + 50:064x}', checkpoint=item(f'ck{i}.json', 50 + i)) for i in (0, 1)]
    commitment = record('commit_both_models/worker/commitment.json', schema='cycle2_models_committed_v1',
                        corpus_acceptance=train, sealed_population=population, models=models)
    assessment_manifest = record('assessment_cache/worker/cache_manifest.json', role='assessment', commitment=commitment,
                                 **manifest_fields)
    assessment = record('assessment_cache_audit/worker/cache_acceptance.json', schema='cycle2_cache_acceptance_v1',
                        status='independently_verified', role='assessment', manifest=assessment_manifest)
    offline = record('offline_evaluation/worker/offline_result.json', schema='cycle2_offline_result_v1',
                     commitment=commitment, training_cache=train, assessment_cache=assessment)
    audit = record('offline_saved_audit/worker/offline_audit.json', status='passed')
    audit_exit = record('offline_saved_audit/observed_exit.json', payload=dict(result=audit))
    payload = dict(status='passed', commitment=commitment, training_cache=train, assessment_cache=assessment,
                   offline=offline, offline_audit=audit, offline_audit_exit=audit_exit, models_fixed=2,
                   checkpoint_selection=False, best_seed_selection=False, automatic_promotion=False)
    driver_exit = c.publish(root / 'observed_driver_exit.json', dict(status='passed', request=request))
    monkeypatch.setattr(launch, 'validate_driver_exit', lambda item: (
        c.require(item == driver_exit, 'Stand-in driver exit') or value, dict(status='passed', payload=payload)))
    monkeypatch.setattr(st, 'trainer', lambda name='common': SimpleNamespace(validate_commitment=execution.read_bound))
    return SimpleNamespace(exit=driver_exit, request=request, payload=payload, train_manifest=train_manifest,
                           assessment_manifest=assessment_manifest)


def test_accept_binds_the_population_to_the_admission(world, monkeypatch):
    run = trained(world, monkeypatch)
    check = execution.read_bound(cli.accept(run.exit))
    assert check['population'] == dict(collection_acceptance=world.acceptance,
                                       collection_acceptance_exit=world.acceptance_exit,
                                       training_cache_manifest=run.train_manifest,
                                       assessment_cache_manifest=run.assessment_manifest)
    assert check['commitment'] == run.payload['commitment'] and check['case'] == 'scientific'
    assert [m['id'] for m in check['models']] == ['cycle3_r0', 'cycle3_r1']


@pytest.mark.parametrize('parts,match', [
    (dict(population=OTHER_COLLECTION), 'commitment seals the admitted collection'),
    (dict(population=dict(collection_acceptance_exit=item('collection/x_exit.json', 42))), 'commitment seals the admitted'),
    (dict(population=dict(training_cache_acceptance=item('training/other_cache.json', 43))), 'fitted on this driver'),
    (dict(population=dict(training_cache_manifest=item('training/other_manifest.json', 44))), 'sealed training cache manifest'),
    (dict(commit_both_models=dict(corpus_acceptance=item('training/other_cache.json', 43))), 'fitted on this driver'),
    (dict(training_cache=OTHER_COLLECTION), 'train cache comes from the admitted collection'),
    (dict(training_cache=dict(qualification_only=True)), 'train cache comes from the admitted collection'),
    (dict(training_cache=dict(historical_data_relabelled=True)), 'train cache comes from the admitted collection'),
    (dict(training_cache=dict(role='engineering')), 'train cache comes from the admitted collection'),
    (dict(training_cache_audit=dict(status='failed')), 'independently verified train cache'),
    (dict(training_cache_audit=dict(role='assessment')), 'independently verified train cache'),
    (dict(assessment_cache=OTHER_COLLECTION), 'assessment cache comes from the admitted collection'),
    (dict(assessment_cache=dict(commitment=None)), 'assessment cache comes from the admitted collection'),
    (dict(assessment_cache_audit=dict(schema='cycle2_cache_v1')), 'independently verified assessment cache'),
    (dict(offline_evaluation=dict(commitment=item('training/other_commitment.json', 45))), 'offline result covers'),
    (dict(offline_evaluation=dict(assessment_cache=None)), 'offline result covers')])
def test_accept_refuses_a_population_other_than_the_admitted_collection(world, monkeypatch, parts, match):
    run = trained(world, monkeypatch, parts=parts)
    with pytest.raises(ValueError, match=match):
        cli.accept(run.exit)
    assert not (c.PREP / 'training/training_check.json').exists()


def test_accept_refuses_models_trained_on_another_accepted_collection(world, monkeypatch):
    """B1 end to end: request inputs are the admitted ones, but every TR3 record names another accepted collection."""
    run = trained(world, monkeypatch, source=OTHER_COLLECTION)
    with pytest.raises(ValueError, match=r'commitment seals the admitted collection \(B1\)'):
        cli.accept(run.exit)
    assert not (c.PREP / 'training/training_check.json').exists()
