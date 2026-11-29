"""Saved-only acceptance rejects missing clocks, ownership, pairs and barriers."""
from copy import deepcopy
import json
import pytest
from tools.splendorust_phased_verification_20261124 import acceptance as a
from tools.splendorust_live4096_resume3_20261123 import common as c,schedule,sequential as s
from tools.splendorust_collection4096_resume_20261118_v2.ownership import METHOD,FILETIME_EPOCH


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value),encoding='utf-8')
    return c.artifact(path)


def calibrated():
    return dict(schema='live4096_statistical_qualification_v1',status='passed',configuration=s.configuration(),
        configuration_sha256=s.digest(s.configuration()),acceptance=dict(null_family_simultaneous_upper_max=.024,
        all_null_directions_pass=True,power_is_launch_gate=False,
        calibration_validation_seeds_disjoint=True,production_scalar_vector_agreement=True))


def descriptors():
    result=[]
    for pair in range(1800):
        specs=sorted([schedule.expected_spec('main',pair,leg) for leg in (0,1)],key=lambda x:x['candidate_seat'])
        result.append(dict(pair_index=pair,pair_id=specs[0]['pair_id'],candidate=specs[0]['candidate'],
            setup_sha256=f'{pair:064x}',game_ids=[x['game_id'] for x in specs]))
    return result


def games(block=0,points=2):
    return [dict(spec=x,candidate_points2=points) for x in schedule.stage_specs('main',block)]


def execution(tmp_path):
    plan=dict(limits=dict(total_seconds=100,model_seconds=80));plan_item=save(tmp_path/'plan.json',plan)
    claim=save(tmp_path/'claim.json',dict(monotonic_origin=100.,unix_origin=1000.))
    ident=dict(pid=23121,created=1000.)
    request=dict(mode='fixture',fail=False);module=c.PACKAGE+'.fixture'
    owner=dict(identity=ident,module=module,request=request,plan=plan_item,claim=claim,
        windows_job_assigned=True,model_work=False,monotonic_origin=100.,unix_origin=1000.,
        monotonic_deadline=200.,unix_deadline=1100.)
    save(tmp_path/'job/owner.json',owner)
    result=save(tmp_path/'job/worker/result.json',dict(status='passed',error=None,identity=ident,
        module=module,request=request,payload=dict(status='passed',models=0,games=0)))
    data=dict(status='passed',exit_code=0,error=None,cleanup_errors=[],retries=0,plan=plan_item,
        request=request,module=module,identity=ident,observed_owned_identities=[ident],
        ownership_method=METHOD,job_membership_observations=[dict(identity=ident,method=METHOD,
            creation_filetime=FILETIME_EPOCH+1000*10000000,retained_job_handle=123,
            kernel_membership=True,live_handle_checked=True)],
        monotonic_start=110.,monotonic_end=120.,unix_start=1010.,unix_end=1020.,result=result,model_work=False)
    return plan,data,tmp_path/'job/execution.json'


def test_actual_owned_execution_and_original_clock(tmp_path,monkeypatch):
    monkeypatch.setattr(c,'exact_alive',lambda x:False)
    plan,data,path=execution(tmp_path)
    result=a.verify_execution(save(path,data),plan,expected_request=data['request'],expected_module=data['module'])
    assert result['membership']['proof_count']==1 and result['payload']['models']==0


@pytest.mark.parametrize('mutation',[
    lambda x:x.update(exit_code=1),lambda x:x.update(exit_code=False),lambda x:x.update(retries=1),
    lambda x:x.update(cleanup_errors=['bad']),lambda x:x.update(error='bad'),
    lambda x:x.update(job_membership_observations=[]),lambda x:x.update(monotonic_end=201.),
    lambda x:x.update(unix_start=999.),lambda x:x.update(module=c.PACKAGE+'.other'),
    lambda x:x['job_membership_observations'][0].update(kernel_membership=False),
])
def test_reject_false_execution_success(tmp_path,monkeypatch,mutation):
    monkeypatch.setattr(c,'exact_alive',lambda x:False)
    plan,data,path=execution(tmp_path);mutation(data)
    with pytest.raises(ValueError):a.verify_execution(save(path,data),plan)


def test_live_exact_identity_cannot_be_complete(tmp_path,monkeypatch):
    monkeypatch.setattr(c,'exact_alive',lambda x:True)
    plan,data,path=execution(tmp_path)
    with pytest.raises(ValueError,match='has exited'):a.verify_execution(save(path,data),plan)


def test_bound_result_cannot_be_modified(tmp_path,monkeypatch):
    monkeypatch.setattr(c,'exact_alive',lambda x:False)
    plan,data,path=execution(tmp_path);item=save(path,data)
    c.resolve(data['result']).write_text('{}',encoding='utf-8')
    with pytest.raises(ValueError,match='Changed bound input'):a.verify_execution(item,plan)


def test_immutable_original_owner_deadline(tmp_path,monkeypatch):
    monkeypatch.setattr(c,'exact_alive',lambda x:False)
    plan,data,path=execution(tmp_path)
    owner=c.read(tmp_path/'job/owner.json');owner['monotonic_deadline']=210.
    save(tmp_path/'job/owner.json',owner)
    with pytest.raises(ValueError,match='unextended'):a.verify_execution(save(path,data),plan)


def test_mandatory_replays_are_prospective_and_complete():
    assert a.mandatory_replay_ids('operational',-1)==[f'operational_g{i:04d}' for i in range(8)]
    for block in range(9):
        assert a.mandatory_replay_ids('main',block)==[f'main_g{i:04d}' for i in range(400*block,400*block+4)]


def test_pairs_sort_by_candidate_seat_not_finish_or_leg_order():
    ds=descriptors();gs=list(reversed(games()))
    for row in gs:row['candidate_points2']=2*row['spec']['candidate_seat']
    rows=a.pair_records(gs,ds)
    assert len(rows)==200 and all(row['game_scores']==[0.,1.] for row in rows)
    assert ds[2]['game_ids']==['main_g0005','main_g0004']


@pytest.mark.parametrize('mutation',[
    lambda gs,ds:gs.pop(),lambda gs,ds:gs.append(deepcopy(gs[0])),
    lambda gs,ds:gs[0].update(candidate_points2=True),
    lambda gs,ds:ds[2].update(game_ids=list(reversed(ds[2]['game_ids']))),
    lambda gs,ds:ds[0].update(candidate='larger_r1'),
])
def test_bad_scored_pair_inventory(mutation):
    gs,ds=games(),descriptors();mutation(gs,ds)
    with pytest.raises(ValueError):a.pair_records(gs,ds)


def look_receipt(tmp_path,blocks):
    ds=descriptors();cal=calibrated();items=[];all_games=[]
    for index,block in enumerate(blocks):
        all_games.extend(block);records=a.pair_records(all_games,ds);n=200*(index+1)
        report=s.analyze_ordered(ds,records,cal,n)
        value=dict(status='passed',look_pairs=n,completed=records,analysis=report,
            independent_arithmetic_check=s.verify_ordered(ds,records,cal,n,report),
            preceding_stage={'block':index},preceding_serial_replays={'serial':index})
        items.append(save(tmp_path/f'look{n}.json',value))
    return ds,cal,items


def test_independent_look_recomputes_scores_and_terminal_stop(tmp_path):
    blocks=[games()];ds,cal,items=look_receipt(tmp_path,blocks)
    reports=a.verify_analysis_chain(items,blocks,ds,cal,stages=[{'block':0}],replays=[{'serial':0}])
    assert reports[-1]['decision']['classification']=='proven_better'


def test_nonstopping_look_cannot_be_final(tmp_path):
    blocks=[games(points=1)];ds,cal,items=look_receipt(tmp_path,blocks)
    with pytest.raises(ValueError,match='must reach'):a.verify_analysis_chain(items,blocks,ds,cal)


@pytest.mark.parametrize('mutation',[
    lambda r:r.update(look_pairs=400),lambda r:r['completed'][0].update(game_scores=[0.,0.]),
    lambda r:r.update(independent_arithmetic_check={}),lambda r:r.update(preceding_stage={'block':1}),
    lambda r:r.update(preceding_serial_replays={'serial':1}),
])
def test_look_arithmetic_and_barrier_receipts_are_checked(tmp_path,mutation):
    blocks=[games()];ds,cal,items=look_receipt(tmp_path,blocks)
    value=c.read(c.resolve(items[0]));mutation(value);items[0]=save(c.resolve(items[0]),value)
    with pytest.raises(ValueError):a.verify_analysis_chain(items,blocks,ds,cal,stages=[{'block':0}],replays=[{'serial':0}])


def test_acceptance_has_no_model_entrypoint_import():
    import ast
    tree=ast.parse(__import__('inspect').getsource(a))
    assert not any(isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and
        node.func.attr in ('play_game','decision','request','load_models','construct_models') for node in ast.walk(tree))


def test_timing_summary_preserves_all_original_completed_clocks():
    report=a.timing_summary([0,1,2,3,4,5,10,30,60,120])
    assert report['count']==10 and sum(report['histogram_counts'])==10
    assert report['median']==4.5 and report['maximum']==120 and report['over_one_second']==8
    assert report['histogram_counts'][0]==2 and report['histogram_counts'][-1]==1


@pytest.mark.parametrize('values',[[],[121],[float('nan')],[True],[-1]])
def test_invalid_completed_clock_summary(values):
    with pytest.raises(ValueError):a.timing_summary(values)
def test_acceptance_affinity_failure_stops_before_evidence_or_models(monkeypatch):
    import psutil
    from tools.splendorust_live4096_resume3_20261123 import acceptance
    class WrongAffinity:
        def cpu_affinity(self,values=None):return [0]
    monkeypatch.setattr(psutil,'Process',WrongAffinity)
    with pytest.raises(ValueError,match='assigned audit CPU'):
        acceptance.run(None,dict(placement=dict(audit_cpus=[8])),None,lambda:None,{})

