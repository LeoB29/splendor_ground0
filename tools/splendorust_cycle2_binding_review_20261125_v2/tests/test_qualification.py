from copy import deepcopy
import pytest
from tools.splendorust_cycle2_binding_review_20261125_v2 import checker as q, qualification


def test_connector_is_explicitly_nonapproving_and_checks_original_release(monkeypatch):
    plan={'live':{'reference':'larger_r0'}};clock={'path':'clock.json','bytes':1,'sha256':'a'*64}
    monkeypatch.setattr(q.root,'artifact',lambda _:clock)
    monkeypatch.setattr(q.c,'read_bound',lambda _:plan)
    result=qualification.run(plan,{'clock':clock},{'fixture':'binding_connector_v1'})
    assert result['status']=='passed_qualification' and result['approved'] is False
    assert result['usable_as_scientific_review'] is False and result['actual_future_endpoint_checks_exercised'] is False
    assert len(result['rejected_mutations'])==7 and all(x['rejected'] for x in result['rejected_mutations'])
    assert result['schema']!=q.SCHEMA and 'approval_type' not in result
    assert result['model_calls']==result['new_games']==result['retries']==0
    with pytest.raises(ValueError,match='original release'):
        qualification.run(plan,{'clock':{'different':True}},{'fixture':'binding_connector_v1'})
    with pytest.raises(ValueError,match='explicit excluded'):
        qualification.run(plan,{'clock':clock},{'fixture':'binding_connector_v1','approve':True})


def test_recipe_and_seed_metadata_cannot_match_after_mutation():
    original={'training':{'passes':1,'seeds':[202611071,202611072],
        'recipe':{'lr':1e-5,'weight_decay':1e-4,'policy_weight':1.0,'value_weight':1.0,'batch_size':32},
        'value_formula':'(z+0.837*(2*root_value-1))/1.837'}}
    for change in ('lr','passes','seed','value_formula','precision'):
        wrong=deepcopy(original)
        if change=='lr':wrong['training']['recipe']['lr']=1e-4
        elif change=='passes':wrong['training']['passes']=2
        elif change=='seed':wrong['training']['seeds'].reverse()
        elif change=='value_formula':wrong['training']['value_formula']='terminal_only'
        else:wrong['precision']='float16'
        with pytest.raises(ValueError):q.equal(wrong,original,'Every implementation field independently reconstructed')


def test_source_and_clock_descriptors_are_bit_exact_even_when_paths_match():
    before={'path':'clock.json','bytes':1,'sha256':'a'*64}
    for wrong in ({**before,'bytes':2},{**before,'sha256':'b'*64},{**before,'path':'CLOCK.JSON'}):
        with pytest.raises(ValueError):q.equal(wrong,before,'Exact frozen descriptor')
