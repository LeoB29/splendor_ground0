"""Admission of the accepted cycle-3 training result: synthetic fixtures, every refusal."""
import copy

import pytest

PREP = 'outputs/splendorust_cycle3_preparation_20261206_01/'


def _d(name):
    return dict(path=PREP + name, bytes=100, sha256=(name.encode().hex() * 64)[:64])


@pytest.fixture
def world(lv3):
    admission = lv3.admission
    check_item = dict(path=PREP + 'training/training_check.json', bytes=10, sha256='1' * 64)
    closeout_item = dict(path=PREP + 'reviews/training_scientific_closeout01.json', bytes=10, sha256='2' * 64)
    models = [dict(id='cycle3_r0', weights_sha256='a' * 64, checkpoint=_d('r0.zip')),
              dict(id='cycle3_r1', weights_sha256='b' * 64, checkpoint=_d('r1.zip'))]
    check = dict(admission.CHECK_FLAGS, schema=admission.CHECK_SCHEMA, actual_driver_exit=_d('exit.json'),
                 stage=_d('stage.json'), driver_request=_d('request.json'), collection_admission=_d('adm.json'),
                 commitment=_d('commitment.json'), models=models, driver_root=PREP + 'training/scientific_driver01',
                 independent_closeout_required=PREP + 'reviews/training_scientific_closeout01.json')
    closeout = dict(admission.closeout_template(check_item, check)['required'], reviewer='independent session')
    original = dict(operation='training', stage=check['stage'], root=check['driver_root'])
    result = dict(payload=dict(status='passed', commitment=check['commitment'], checkpoint_selection=False,
                               best_seed_selection=False, automatic_promotion=False))
    store = {check_item['path']: check, closeout_item['path']: closeout}
    state = dict(check_item=check_item, closeout_item=closeout_item, check=check, closeout=closeout,
                 original=original, result=result, commitment=dict(models=copy.deepcopy(models)), store=store)

    def evaluate(**override):
        s = dict(state, **override)
        return admission.evaluate(s['check_item'], s['closeout_item'], read=lambda item: s['store'][item['path']],
                                  validate_driver_exit=lambda item: (s['original'], s['result']),
                                  validate_commitment=lambda item: s['commitment'])
    state['evaluate'] = evaluate
    return state


def test_admits_exact_synthetic_result(world, lv3):
    value = world['evaluate']()
    assert value['status'] == 'admitted' and value['candidates'] == ['cycle3_r0', 'cycle3_r1']
    assert value['reference'] == 'cycle2_r0' and value['designated_candidate'] == 'cycle3_r0'
    assert value['rules']['ruleset_id'] == 'splendor_base_qualified_rules_20261018_v1'
    assert value['models'] == world['check']['models']


@pytest.mark.parametrize('key,bad', [('status', 'failed'), ('schema', 'other'), ('models_fixed', 3),
                                     ('checkpoint_selection', True), ('best_seed_selection', True),
                                     ('automatic_promotion', True), ('all_exact_owned_and_observer_absent', False),
                                     ('models_fixed', 2.0), ('independent_closeout_required', PREP + 'reviews/x.json')])
def test_refuses_bad_self_check(world, key, bad):
    world['check'][key] = bad
    with pytest.raises(ValueError):
        world['evaluate']()


@pytest.mark.parametrize('case', ['swapped', 'same_weights', 'extra_field', 'three'])
def test_refuses_bad_models(world, case):
    models = world['check']['models']
    if case == 'swapped':
        models.reverse()
    elif case == 'same_weights':
        models[1]['weights_sha256'] = models[0]['weights_sha256']
    elif case == 'extra_field':
        models[0]['score'] = 0.6
    else:
        models.append(dict(models[0], id='cycle3_r2'))
    with pytest.raises(ValueError):
        world['evaluate']()


def test_refuses_wrong_record_paths(world):
    with pytest.raises(ValueError, match='training_check.json'):
        world['evaluate'](check_item=dict(world['check_item'], path=PREP + 'training/other.json'))
    with pytest.raises(ValueError, match='closeout the self-check names'):
        world['evaluate'](closeout_item=dict(world['closeout_item'], path=PREP + 'reviews/other.json'))


@pytest.mark.parametrize('key,bad', [('status', 'failed'), ('approved', False), ('blocking_findings', ['x']),
                                     ('live_use_approved', False), ('commitment', None), ('training_check', None),
                                     ('schema', 'other'), ('actual_driver_exit', None), ('models', [])])
def test_refuses_bad_closeout(world, key, bad):
    world['closeout'][key] = bad
    with pytest.raises(ValueError, match='Independent passed training closeout'):
        world['evaluate']()


def test_refuses_missing_closeout_field(world):
    del world['closeout']['live_use_approved']
    with pytest.raises(ValueError):
        world['evaluate']()


@pytest.mark.parametrize('case', ['operation', 'stage', 'status', 'commitment', 'selection', 'promotion'])
def test_refuses_bad_training_driver(world, case):
    original, payload = world['original'], world['result']['payload']
    if case == 'operation':
        original['operation'] = 'collection'
    elif case == 'stage':
        original['stage'] = _d('other_stage.json')
    elif case == 'status':
        payload['status'] = 'paused'
    elif case == 'commitment':
        payload['commitment'] = _d('other.json')
    elif case == 'selection':
        payload['checkpoint_selection'] = True
    else:
        payload['automatic_promotion'] = True
    with pytest.raises(ValueError, match='Actual completed scientific training driver'):
        world['evaluate']()


def test_refuses_commitment_that_differs_from_the_check(world):
    world['commitment']['models'][1]['weights_sha256'] = 'c' * 64
    with pytest.raises(ValueError, match='no selection'):
        world['evaluate']()


def test_driver_validator_failure_propagates(world, lv3):
    def refuse(item):
        raise ValueError('CYCLE2: not an observed driver exit')
    with pytest.raises(ValueError, match='observed driver exit'):
        lv3.admission.evaluate(world['check_item'], world['closeout_item'],
                               read=lambda item: world['store'][item['path']], validate_driver_exit=refuse,
                               validate_commitment=lambda item: world['commitment'])


def test_check_rederives_admission_exactly(world, lv3):
    admission = lv3.admission
    value = world['evaluate']()
    item = dict(path=PREP + admission.DESTINATION, bytes=1, sha256='3' * 64)
    store = dict(world['store'], **{item['path']: value})
    kwargs = dict(read=lambda i: store[i['path']], validate_driver_exit=lambda i: (world['original'], world['result']),
                  validate_commitment=lambda i: world['commitment'])
    assert admission.check(item, **kwargs) == value
    store[item['path']] = dict(value, designated_candidate='cycle3_r1')
    with pytest.raises(ValueError, match='re-derives exactly'):
        admission.check(item, **kwargs)
    with pytest.raises(ValueError, match='admission01'):
        admission.check(dict(item, path=PREP + 'live/admission02/admission.json'), **kwargs)


def test_real_admission_requires_tr3_validators(lv3, world, monkeypatch):
    # Without injected validators admission binds the frozen R3 launcher and TR3 seal (rendered here in a temp root).
    from tools.splendorust_cycle3_20261206 import launch
    from tools.splendorust_cycle3_training_20261206 import seal
    assert lv3.admission._validators() == (launch.validate_driver_exit, seal.validate_commitment)
