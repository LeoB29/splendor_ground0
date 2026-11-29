"""Prospective resource formulas and separation of preparation from main launch."""
import math
from pathlib import Path
import pytest
from tools.splendorust_live4096_resume2_20261122 import preparation as p,common as c


def test_measured_resource_limits_exact_formula_and_independent_margins():
    summary=dict(bytes_per_game=12_345_678.5,peak_process_rss=1.1*c.GiB,peak_aggregate_rss=5.2*c.GiB)
    limits,disk=p.measured_limits(summary)
    assert limits['evidence_bytes']==math.ceil(1.25*summary['bytes_per_game']*3600)
    assert disk==limits['evidence_bytes']+5*c.GiB
    assert limits['process_rss']==3*c.GiB and limits['aggregate_rss']==11*c.GiB
    assert limits['total_seconds']==192*3600 and limits['model_seconds']==144*3600
    small=dict(bytes_per_game=1,peak_process_rss=1,peak_aggregate_rss=1)
    limits,_=p.measured_limits(small)
    assert limits['process_rss']==2*c.GiB and limits['aggregate_rss']==8*c.GiB


@pytest.mark.parametrize('key',['bytes_per_game','peak_process_rss','peak_aggregate_rss'])
@pytest.mark.parametrize('bad',[True,0,-1,float('nan'),float('inf'),'42'])
def test_resource_measurements_fail_closed(key,bad):
    summary=dict(bytes_per_game=1,peak_process_rss=1,peak_aggregate_rss=1);summary[key]=bad
    with pytest.raises(ValueError):p.measured_limits(summary)


def test_design_cannot_promote_or_authorize_main():
    d=p.design()
    assert d['reference']=='parent' and d['candidates']==['larger_r0','larger_r1']
    assert d['designated_candidate']=='larger_r0' and d['outcome_rule']=='sequential_superiority'
    assert d['main_launch_authorized'] is False and d['automatic_promotion'] is False
    assert d['simulations']==512 and d['worlds']==3 and d['internal_seconds']==119 and d['external_seconds']==120
    assert d['automatic_retries']==d['replacement_games']==0


def test_binding_conflicts_fail_closed():
    a=dict(path='x',bytes=1,sha256='a'*64)
    assert p.unique([a,a])==[a]
    with pytest.raises(ValueError):p.unique([a,{**a,'sha256':'b'*64}])


def test_final_freeze_requires_existing_qualification(tmp_path,monkeypatch):
    monkeypatch.setattr(c,'QUAL_PLAN',tmp_path/'qualification.json')
    monkeypatch.setattr(c,'PLAN',tmp_path/'main.json')
    with pytest.raises(ValueError,match='qualification precedes'):p.freeze_final(None,None,None)


def test_source_closure_is_separate_and_no_models_imported():
    items=p.source_inputs()
    own=c.PACKAGE.replace('.','/')+'/'
    paths={i['path'] for i in items}
    assert own+'checkpoint.py' in paths and own+'live/service.py' in paths
    assert all('splendorust_parallel_throughput' not in name for name in paths)
    assert c.artifact(c.BRIEF) in items and c.artifact(c.PROTOCOL) in items
