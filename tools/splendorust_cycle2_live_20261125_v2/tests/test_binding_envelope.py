"""Qualified review is accepted only through its exact observed owned execution."""
from copy import deepcopy
import pytest
from tools.splendorust_cycle2_live_20261125_v2 import execution as e,contracts,common as c
from tools.splendorust_cycle2_20261125 import execution_binding_v2 as execution_binding


@pytest.fixture
def envelope(monkeypatch):
    def item(name):return dict(path=name,bytes=1,sha256='a'*64)
    inputs={key:item(key) for key in ('global_plan','template','static_inventory','implementation','contract','commitment','training_driver_exit','clone_qualification_exit')}
    contract=dict(plan=inputs['global_plan'],implementation_plan=inputs['implementation'],binding_review_template=inputs['template'],binding_review_stage=item('reviewer_stage'))
    request=dict(component='binding_review',mode='review',model=False,plan=contract['plan'],stage=contract['binding_review_stage'],inputs=inputs)
    review=dict(schema='cycle2_independent_live_binding_review_v1',approval_type='qualified_binding_review_v1',status='passed',
        approved=True,blocking_findings=[],reviewer='frozen_independent_binding_worker',
        **{key:value for key,value in inputs.items() if key!='contract'},
        stage_contract=inputs['contract'],stage_contract_sha256=e.c.digest(contract),binding_review_stage=request['stage'],
        model_calls=0,new_games=0,retries=0,checked_input_items=[inputs['contract']])
    review_item=item('review');exit_item=item('observed_exit');request_item=item('request')
    actual=dict(request=request_item);outer=dict(payload=dict(result=review_item))
    documents={'review':review,'observed_exit':actual,'request':request,'contract':contract}
    monkeypatch.setattr(e,'read_bound',lambda descriptor:documents[descriptor['path']])
    checked=[];monkeypatch.setattr(execution_binding,'validate_exit',lambda value:(checked.append(value) or outer))
    stage=dict(contract,independent_review=review_item,independent_review_execution=exit_item)
    return dict(stage=stage,request=request,review=review,actual=actual,outer=outer,documents=documents,checked=checked)


def test_qualified_approval_excludes_only_envelopes_and_requires_owned_projection(envelope):
    row=envelope
    assert e.validate_independent_review(row['stage'])==row['review']
    assert row['checked']==[row['actual']]


@pytest.mark.parametrize('mutation',['missing_exit','wrong_component','wrong_mode','model_work','wrong_stage','wrong_plan',
    'wrong_inner','extra_payload','changed_contract','wrong_contract_descriptor','wrong_template','wrong_implementation',
    'nonzero_models','boolean_models','wrong_reviewer','bad_schema','missing_discriminator','wrong_input_commitment','not_approved','missing_input_closure'])
def test_qualified_binding_cannot_bypass_actual_exact_read_set(envelope,mutation):
    row=envelope
    if mutation=='missing_exit':row['stage'].pop('independent_review_execution')
    elif mutation=='wrong_component':row['request']['component']='fixture'
    elif mutation=='wrong_mode':row['request']['mode']='other'
    elif mutation=='model_work':row['request']['model']=True
    elif mutation=='wrong_stage':row['request']['stage']={}
    elif mutation=='wrong_plan':row['request']['plan']={}
    elif mutation=='wrong_inner':row['outer']['payload']['result']={}
    elif mutation=='extra_payload':row['outer']['payload']['extra']=True
    elif mutation=='changed_contract':row['documents']['contract']={}
    elif mutation=='wrong_contract_descriptor':row['review']['stage_contract']={}
    elif mutation=='wrong_template':row['review']['template']={}
    elif mutation=='wrong_implementation':row['review']['implementation']={}
    elif mutation=='nonzero_models':row['review']['model_calls']=1
    elif mutation=='boolean_models':row['review']['model_calls']=False
    elif mutation=='wrong_reviewer':row['review']['reviewer']='self_declared'
    elif mutation=='bad_schema':row['review']['schema']='unknown'
    elif mutation=='missing_discriminator':row['review'].pop('approval_type')
    elif mutation=='wrong_input_commitment':row['request']['inputs']['commitment']={}
    elif mutation=='not_approved':row['review']['approved']=False
    elif mutation=='missing_input_closure':row['review']['checked_input_items']=[]
    with pytest.raises(ValueError):e.validate_independent_review(row['stage'])


def test_failed_actual_review_exit_is_not_replaced_by_worker_success(envelope,monkeypatch):
    def failed(_):raise ValueError('actual worker exit nonzero')
    monkeypatch.setattr(execution_binding,'validate_exit',failed)
    with pytest.raises(ValueError,match='nonzero'):e.validate_independent_review(envelope['stage'])


def test_manual_review_digest_is_unchanged_and_rejects_extra_exit(monkeypatch):
    contract={'plan':{'original':'science'},'implementation_plan':{'original':'source'}}
    review=dict(approved=True,blocking_findings=[],stage_contract_sha256=e.c.digest(contract))
    monkeypatch.setattr(e,'read_bound',lambda _:review)
    stage=dict(contract,independent_review={'review':'manual'})
    assert e.validate_independent_review(stage)==review
    with pytest.raises(ValueError):e.validate_independent_review(dict(stage,independent_review_execution={'fake':'exit'}))


@pytest.mark.parametrize('purpose',['qualification','scientific'])
def test_deterministic_mode_and_clock_template(monkeypatch,purpose):
    original=dict(path='science',bytes=1,sha256='a'*64);source=dict(path='source',bytes=1,sha256='b'*64)
    inventory=dict(sources=[source],runtime_inputs=[],runtime_rebindings=[])
    plan=dict(global_plan=original,source_inputs=[source],qualification_only=purpose=='qualification',
        placement=dict(controller_cpus=[12,13,14,15,16,17,18,19],audit_cpus=[8]))
    monkeypatch.setattr(c,'read_bound',lambda _:plan);monkeypatch.setattr(contracts.provenance,'merge',lambda values:values)
    item={'implementation':'fixed'};result=contracts.live_contract(item,inventory,purpose=purpose)
    modes={x['mode']:x for x in result['allowed_modes']}
    assert modes['qualification']['seconds']==5*3600 and modes['qualification_audit']['seconds']==6*3600
    assert result['original_clocks_required'] and result['automatic_retries']==0
    assert 'independent_review' not in result
    if purpose=='qualification':
        assert set(modes)=={'qualification','qualification_audit'} and result['stage_seconds']==6*3600
        assert result['driver_operations']==['live_qualification']
    else:
        assert set(modes)=={'qualification','qualification_audit','play','audit','replay','block','look','acceptance'}
        assert result['stage_seconds']==168*3600 and modes['acceptance']['seconds']==48*3600
        assert result['cacheable_modes']==['audit','block'] and result['driver_operations']==['live']


def test_contract_builder_rejects_omitted_generated_input(monkeypatch):
    source=dict(path='source',bytes=1,sha256='a'*64)
    monkeypatch.setattr(c,'read_bound',lambda _:dict(source_inputs=[source]))
    monkeypatch.setattr(contracts.provenance,'merge',lambda values:values)
    with pytest.raises(ValueError):contracts.live_contract({},dict(sources=[],runtime_inputs=[],runtime_rebindings=[]))


def test_qualified_review_implicit_reads_join_saved_phase_closure(monkeypatch,tmp_path):
    from tools.splendorust_cycle2_live_20261125_v2 import closure
    def item(name):return dict(path=name,bytes=1,sha256='a'*64)
    docs={}
    def stored(name,value):docs[name]=value;return item(name)
    clock=item('clock');boot=item('boot');plan=item('plan');implementation=item('implementation')
    review_stage=stored('reviewer_stage',dict(independent_review=item('manual_reviewer_approval'),implementation_plan=implementation,
        sources=[item('checker_source')],runtime_inputs=[]))
    review_request=stored('review_request',dict(component='binding_review',plan=plan,release=dict(clock=clock,boot_identity=boot),
        stage=review_stage,inputs={'contract':item('raw_contract')},semantic_spec=None))
    review_outer=stored('review_outer',dict(payload={'result':item('qualified_approval')}))
    review_exit=stored('review_exit',dict(request=review_request,result=review_outer))
    stored('qualified_approval',dict(checked_input_items=[item('transitive_training_driver_proof')]))
    stage=stored('live_stage',dict(independent_review=item('qualified_approval'),independent_review_execution=review_exit,
        implementation_plan=implementation,sources=[item('live_source')],runtime_inputs=[]))
    request=stored('live_request',dict(component='live',plan=plan,release=dict(clock=clock,boot_identity=boot),stage=stage,
        inputs={},semantic_spec=item('semantic_spec')))
    outer=stored('live_outer',dict(payload={'result':item('live_result')}))
    actual=stored('live_exit',dict(request=request,result=outer))
    monkeypatch.setattr(c,'read_bound',lambda descriptor:docs[descriptor['path']])
    monkeypatch.setattr(c,'resolve',lambda descriptor:tmp_path/descriptor['path'])
    inv=object.__new__(closure.Inventory);inv.executions=set();seen=[]
    inv.add=lambda descriptor:seen.append(descriptor['path']);inv.folder=lambda _:None
    inv.execution(actual)
    assert {'review_exit','review_request','review_outer','reviewer_stage','manual_reviewer_approval','checker_source',
        'qualified_approval','raw_contract','clock','boot','plan','implementation','semantic_spec','live_result','transitive_training_driver_proof'}<=set(seen)
