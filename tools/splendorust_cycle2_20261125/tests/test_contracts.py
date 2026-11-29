from copy import deepcopy
import pytest
from tools.splendorust_cycle2_20261125 import common as c, execution_v2 as e, sequential


@pytest.mark.parametrize('path,value',[
    (('teacher','model_id'),'EF8A'),(('teacher','simulations'),1024),
    (('teacher','complete_seconds'),121.),(('collection','training_games'),4095),
    (('training','recipe','passes'),2),(('training','seeds'),[1,2]),
    (('limits','total_seconds'),99999999),(('limits','forecast_admission'),True),
    (('live','max_games'),4000),(('live','timeouts'),'accept_late'),
])
def test_effective_plan_cannot_change_frozen_science(monkeypatch,path,value):
    original=c.read(c.PLAN); altered=deepcopy(original)
    node=altered
    for key in path[:-1]:node=node[key]
    node[path[-1]]=value
    monkeypatch.setattr(e,'read_bound',lambda _:altered)
    with pytest.raises(ValueError,match='Scientific plan unchanged'):
        e.effective_plan(dict(implementation_plan={},sources=original['source_inputs'],runtime_inputs=[]),original)


def test_effective_plan_accepts_additive_binding_but_not_unknown_source(monkeypatch):
    original=c.read(c.PLAN);additive=deepcopy(original)
    additive['teacher']['capture_native']={'explicit':'new binding'}
    monkeypatch.setattr(e,'read_bound',lambda _:additive)
    stage=dict(implementation_plan={},sources=original['source_inputs'],runtime_inputs=[])
    assert e.effective_plan(stage,original)==additive
    additive['source_inputs'].append(dict(path='unreviewed.py',bytes=0,sha256='0'*64))
    with pytest.raises(ValueError,match='frozen reviewed closure'):
        e.effective_plan(stage,original)


@pytest.mark.parametrize('key',[
    'unix_origin','monotonic_origin','unix_deadline','monotonic_deadline',
    'model_unix_deadline','model_monotonic_deadline',
])
def test_new_phase_cannot_renew_any_original_clock(key):
    plan=c.read(c.PLAN);clock=c.read(c.OUT/'cycle_clock.json')
    release={k:clock[k] for k in ('unix_origin','monotonic_origin','unix_deadline','monotonic_deadline',
                                 'model_unix_deadline','model_monotonic_deadline')}
    release['clock']=c.artifact(c.OUT/'cycle_clock.json')
    release['boot_identity']=c.artifact(c.OUT/'cycle_boot_identity.json');e.check_release(release,plan)
    release[key]+=1
    with pytest.raises(ValueError,match='reset original study clocks'):
        e.check_release(release,plan)


def test_sequential_rebinding_keeps_exact_qualified_math():
    from tools.splendorust_live4096_20261120 import sequential as old
    for scores in ([.5]*200,[1.]*200,[0.]*200):
        result=sequential.analyze(scores)
        assert result['original_numeric_proof']==old.analyze_pairs(scores,sequential.calibration())
    assert sequential.specification()['designated_candidate']=='cycle2_r0'
    assert sequential.specification()['reference']=='larger_r0'


def test_extra_look_and_continuing_after_success_reject():
    with pytest.raises(ValueError,match='scheduled looks'):
        sequential.analyze([.5]*201)
    with pytest.raises(ValueError,match='earlier frozen stopping'):
        sequential.analyze([1.]*400)


@pytest.mark.parametrize('bad',['../x','a//b','a/./b','C:/x','a\\b','a/CON.json','a/file:stream'])
def test_noncanonical_evidence_paths_reject(bad):
    with pytest.raises(ValueError):
        c.resolve(dict(path=bad,bytes=0,sha256='0'*64))
