from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import hashlib

import pytest

from tools.splendorust_cycle2_binding_review_20261125_v2 import checker as q, worker


def item(path):
    return dict(path=str(path), bytes=1, sha256=hashlib.sha256(str(path).encode()).hexdigest())


def clone_plan():
    return dict(global_plan=item('science.json'), qualification_only=True, commitment=None,
        placement=dict(controller_cpus=[12, 13, 14, 15, 16, 17, 18, 19], audit_cpus=[8], model_cpus=[0, 2, 4, 6]))


@pytest.mark.parametrize('left,right', [(True, 1), (False, 0), (1, 1.0), ({'x': 1}, {'x': True})])
def test_equality_is_type_sensitive(left, right):
    with pytest.raises(ValueError): q.equal(left, right, 'strict')


def test_static_recipe_has_only_fixed_modes_and_no_clocks_to_renew():
    value = q.static_contract(clone_plan())
    assert value['stage_seconds'] == 168*3600 and value['automatic_retries'] == 0
    assert [x['mode'] for x in value['allowed_modes']] == [
        'qualification', 'qualification_audit', 'play', 'audit', 'replay', 'block', 'look', 'acceptance']
    assert [x['mode'] for x in value['allowed_modes'] if x['model']] == ['qualification', 'play', 'replay']
    assert value['cacheable_modes'] == ['audit', 'block'] and value['runtime_rebindings'] == []
    assert not {'unix_origin', 'monotonic_origin', 'unix_deadline', 'monotonic_deadline'}.intersection(value)


@pytest.fixture
def submitted(monkeypatch, tmp_path):
    inputs = {key: item(key+'.json') for key in q.INPUT_KEYS}
    stage = item('reviewer_stage.json'); release = {'original_clock': 10}
    template = dict(prepared_folder='fixed/effective', contract_static=q.static_contract(clone_plan()))
    implementation = dict(source_inputs=[item('local.py'), item(r'C:\Python\python.exe')])
    expected = q.expected_contract(template, inputs['implementation'], implementation['source_inputs'], stage, inputs['template'])
    docs = {inputs['contract']['path']: deepcopy(expected)}
    monkeypatch.setattr(q, 'validate_template', lambda *_a, **_k: (template, clone_plan(), {}))
    monkeypatch.setattr(q, 'authenticate_training', lambda *_a, **_k: ({}, deepcopy(release), item('commit_exit.json')))
    monkeypatch.setattr(q, 'authenticate_clone', lambda *_a, **_k: deepcopy(release))
    monkeypatch.setattr(q, 'reconstruct_implementation', lambda *_a, **_k: deepcopy(implementation))
    monkeypatch.setattr(q, 'checked_inputs', lambda *_a, **_k: [inputs['template']])
    monkeypatch.setattr(q, '_path_root', lambda _: tmp_path/'effective')
    monkeypatch.setattr(q.c, 'artifact', lambda _: inputs['contract'])
    monkeypatch.setattr(q.c, 'read_bound', lambda ref, *_a: docs[ref['path']])
    monkeypatch.setattr(q.c, 'verify', lambda *_a, **_k: None)
    return SimpleNamespace(inputs=inputs, stage=stage, release=release, expected=expected,
                           contract=docs[inputs['contract']['path']], docs=docs)


def test_success_is_an_exact_binding_review_not_a_launch(submitted):
    f = submitted; proof = q.review(f.inputs, f.stage, f.release)
    assert proof['approved'] and proof['actual_owned_exit_required']
    assert proof['stage_contract_sha256'] == q.c.digest(f.expected)
    assert proof['approval_type'] == 'qualified_binding_review_v1'
    assert proof['model_calls'] == proof['new_games'] == proof['retries'] == 0
    assert proof['actual_future_endpoint_qualification_still_required'] and proof['operational_games_still_required'] == 8


@pytest.mark.parametrize('change', ['source', 'runtime', 'extra_mode', 'mode_model', 'mode_cpu', 'mode_seconds',
    'stage_cap', 'retry', 'new_clock', 'reviewer_stage', 'template', 'implementation', 'manual_approval', 'exit_envelope',
    'extra_field', 'purpose', 'cache_mode', 'driver_operation'])
def test_submitted_contract_cannot_grant_itself_changes(submitted, change):
    f = submitted; v = f.contract
    if change == 'source': v['sources'].append(item('unreviewed.py'))
    elif change == 'runtime': v['runtime_inputs'][0]['sha256'] = 'f'*64
    elif change == 'extra_mode': v['allowed_modes'].append(dict(component='training', mode='refit', model=True, seconds=1.0, cpus=[0]))
    elif change == 'mode_model': v['allowed_modes'][3]['model'] = True
    elif change == 'mode_cpu': v['allowed_modes'][0]['cpus'] = [0]
    elif change == 'mode_seconds': v['allowed_modes'][0]['seconds'] += 1
    elif change == 'stage_cap': v['stage_seconds'] += 1
    elif change == 'retry': v['automatic_retries'] = 1
    elif change == 'new_clock': v['unix_origin'] = 123
    elif change == 'reviewer_stage': v['binding_review_stage'] = item('other.json')
    elif change == 'template': v['binding_review_template'] = item('other.json')
    elif change == 'implementation': v['implementation_plan'] = item('other.json')
    elif change == 'manual_approval': v['independent_review'] = item('self_approved.json')
    elif change == 'exit_envelope': v['independent_review_execution'] = item('invented_exit.json')
    elif change == 'extra_field': v['hidden_override'] = True
    elif change == 'purpose': v['purpose'] = 'qualification'
    elif change == 'cache_mode': v['cacheable_modes'].append('play')
    elif change == 'driver_operation': v['driver_operations'].append('training')
    with pytest.raises(ValueError, match='Exact scientific contract'): q.review(f.inputs, f.stage, f.release)


@pytest.mark.parametrize('which', ['training', 'clone'])
def test_original_release_must_match_both_completed_predecessors(submitted, monkeypatch, which):
    f = submitted
    if which == 'training':
        monkeypatch.setattr(q, 'authenticate_training', lambda *_a, **_k: ({}, {'renewed_clock': 10}, item('commit.json')))
    else: monkeypatch.setattr(q, 'authenticate_clone', lambda *_a, **_k: {'renewed_clock': 10})
    with pytest.raises(ValueError, match='original study clocks'): q.review(f.inputs, f.stage, f.release)


@pytest.fixture
def template_case(monkeypatch):
    inputs = {key: item(key+'.json') for key in q.INPUT_KEYS}; clone = clone_plan()
    clone['global_plan'] = inputs['global_plan']
    stage_item = item('reviewer.json')
    stage = dict(binding_review_template=inputs['template'], binding_review_static_inventory=inputs['static_inventory'],
        purpose='qualification', cacheable_modes=[], allowed_modes=[dict(component='binding_review', mode='review',
        model=False, seconds=3600.0, cpus=[8])])
    template = dict(schema='cycle2_live_binding_template_v2', global_plan=inputs['global_plan'],
        static_inventory=inputs['static_inventory'], clone_implementation=item('clone.json'),
        clone_qualification_stage=item('clone_stage.json'), training_stage=item('training_stage.json'),
        training_driver_root='training', clone_driver_root='clone', prepared_folder='prepared',
        clone_recovery_stage=item('recovery_stage.json'), clone_recovery_root='recovery',
        clone_recovery_original_inputs={key:item(key+'.json') for key in q.ORIGIN_KEYS},
        contract_static=q.static_contract(clone))
    inventory = dict(sources=[], runtime_inputs=[], runtime_rebindings=[])
    docs = {inputs['template']['path']: template, inputs['static_inventory']['path']: inventory, 'clone.json': clone}
    monkeypatch.setattr(q.root, 'artifact', lambda _: inputs['global_plan'])
    monkeypatch.setattr(q.root, 'read', lambda _: stage)
    monkeypatch.setattr(q.root, 'resolve', lambda _: Path('reviewer.json'))
    monkeypatch.setattr(q.root, 'verify', lambda _: None)
    monkeypatch.setattr(q.c, 'read_bound', lambda ref, *_a: docs[ref['path']])
    monkeypatch.setattr(q.c, 'verify', lambda *_a, **_k: None)
    monkeypatch.setattr(q, '_path_root', lambda _: Path('allowed'))
    return SimpleNamespace(inputs=inputs, stage_item=stage_item, stage=stage, template=template, clone=clone, inventory=inventory)


def test_approved_reviewer_stage_pins_both_immutable_inputs(template_case):
    f = template_case
    assert q.validate_template(f.inputs, f.stage_item) == (f.template, f.clone, f.inventory)


@pytest.mark.parametrize('change', ['template_pin', 'inventory_pin', 'purpose', 'model', 'cpu', 'cap', 'extra_input',
    'extra_template', 'source_substitution', 'different_global', 'scientific_clone', 'clone_commit', 'new_mode', 'runtime_rebind'])
def test_template_cannot_authorize_itself_or_weaken_review(template_case, change):
    f = template_case
    if change == 'template_pin': f.stage['binding_review_template'] = item('wrong')
    elif change == 'inventory_pin': f.stage['binding_review_static_inventory'] = item('wrong')
    elif change == 'purpose': f.stage['purpose'] = 'scientific'
    elif change == 'model': f.stage['allowed_modes'][0]['model'] = True
    elif change == 'cpu': f.stage['allowed_modes'][0]['cpus'] = [0]
    elif change == 'cap': f.stage['allowed_modes'][0]['seconds'] = 3601.
    elif change == 'extra_input': f.inputs['override'] = True
    elif change == 'extra_template': f.template['override'] = True
    elif change == 'source_substitution': f.template['static_inventory'] = item('other')
    elif change == 'different_global': f.template['global_plan'] = item('other')
    elif change == 'scientific_clone': f.clone['qualification_only'] = False
    elif change == 'clone_commit': f.clone['commitment'] = item('earlier_networks')
    elif change == 'new_mode': f.template['contract_static']['allowed_modes'].append({})
    elif change == 'runtime_rebind': f.inventory['runtime_rebindings'] = [{'override': True}]
    with pytest.raises(ValueError): q.validate_template(f.inputs, f.stage_item)


@pytest.fixture
def exports(monkeypatch, tmp_path):
    committed = dict(models=[dict(id='cycle2_r0', weights_sha256='a'*64), dict(id='cycle2_r1', weights_sha256='b'*64)])
    inputs = dict(commitment=item('commitment.json')); template = dict(prepared_folder='prepared')
    docs = {}; proofs = {}; manifests = {}
    fixed = {'larger_r0': q.checkpoint.training.PARENT_WEIGHTS, **{x['id']: x['weights_sha256'] for x in committed['models']}}
    for mid, weight in fixed.items():
        loc=tmp_path/'checkpoints'/mid/weight; ref=item(loc/'checkpoint_manifest.json')
        value=dict(model_id=mid, qualification_only=False, metadata=dict(weights_sha256=weight),
            source_commitment=inputs['commitment'], checkpoint=item(loc/'model.bin'), tensor_manifest=item(loc/'state_tensors.json'))
        docs[ref['path']]=value; manifests[mid]=value
        proof=dict(status='passed', model_id=mid, manifest=ref)
        proofs[ref['path']]=proof; docs[str(loc/'export_proof.json')]=proof
    monkeypatch.setattr(q, '_path_root', lambda _: tmp_path)
    monkeypatch.setattr(q.c, 'artifact', item)
    monkeypatch.setattr(q.c, 'read_bound', lambda ref, *_a: docs[ref['path']])
    monkeypatch.setattr(q.checkpoint, 'candidate_sources', lambda ref, **_k: (docs[ref['path']], {}))
    monkeypatch.setattr(q.checkpoint, 'verify_candidate_export', lambda ref, *_a, **_k: proofs[ref['path']])
    return SimpleNamespace(inputs=inputs, template=template, committed=committed, manifests=manifests, docs=docs)


def test_all_three_fixed_exports_are_required(exports):
    f=exports; manifests,weights,proofs=q.model_bindings(f.inputs,f.template,f.committed)
    assert set(manifests)==set(q.c.MODEL_IDS) and len(proofs)==3 and weights['cycle2_r0']=='a'*64


@pytest.mark.parametrize('change', ['wrong_model','wrong_weights','clone','wrong_commit','wrong_binary','wrong_tensors','wrong_seed_set','extra_seed'])
def test_wrong_or_substituted_endpoint_is_rejected(exports,change):
    f=exports; m=f.manifests['cycle2_r0']
    if change=='wrong_model':m['model_id']='cycle2_r1'
    elif change=='wrong_weights':m['metadata']['weights_sha256']='f'*64
    elif change=='clone':m['qualification_only']=True
    elif change=='wrong_commit':m['source_commitment']=item('other_commit.json')
    elif change=='wrong_binary':m['checkpoint']=item('other.bin')
    elif change=='wrong_tensors':m['tensor_manifest']=item('other.json')
    elif change=='wrong_seed_set':f.committed['models'][0]['id']='selected_best'
    elif change=='extra_seed':f.committed['models'].append(dict(id='cycle2_r2',weights_sha256='c'*64))
    with pytest.raises(ValueError):q.model_bindings(f.inputs,f.template,f.committed)


def test_worker_passes_original_release_and_corrected_startup(monkeypatch,tmp_path):
    from tools import future_training_rules_20261021 as guard
    inputs={'fixed':'inputs'};release={'old':'clock'};stage=item('reviewer.json')
    req=dict(component='binding_review',mode='review',model=False,inputs=inputs,release=release,stage=stage)
    calls=[];published=[]
    monkeypatch.setattr(worker.c,'read',lambda path: req if path.name=='request.json' else {'live':{'same':True}})
    monkeypatch.setattr(worker.checker,'review',lambda *a,**k:calls.append((a,k)) or {'approved':True})
    monkeypatch.setattr(worker.c,'publish',lambda path,value:published.append((path,value)) or item('result.json'))
    result=worker.run_mode('review',{'live':{'same':True}},inputs,tmp_path/'worker',lambda:None,guard.SOURCE_HASHES,release)
    assert calls[0][0]==(inputs,stage,release) and result=={'result':item('result.json')}
    assert published[0][0].name=='component_result.json'
    req['model']=True
    with pytest.raises(ValueError,match='owning independent-review'):worker.run_mode('review',{'live':{'same':True}},inputs,tmp_path/'worker',lambda:None,guard.SOURCE_HASHES,release)
