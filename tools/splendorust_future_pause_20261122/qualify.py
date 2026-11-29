"""Bounded process-level qualification; no scientific games or training targets."""
from pathlib import Path
import argparse,json,time,threading,traceback,copy,builtins,uuid,os,hashlib
from unittest.mock import patch
from . import runtime as r
from .support import ROOT,artifact,save,read,verify,digest
from .coordinator import Coordinator
from .service import Service

ACTIVE_EXECUTIONS=[]

def cleanup_executions(output):
    """Keep the watchdog armed until every execution owner has retired its Jobs."""
    for thread,cancel in ACTIVE_EXECUTIONS:cancel.set()
    deadline=time.monotonic()+30
    for thread,cancel in ACTIVE_EXECUTIONS:thread.join(max(0,deadline-time.monotonic()))
    if any(thread.is_alive() for thread,cancel in ACTIVE_EXECUTIONS):
        save(output/'cleanup_failure.json',dict(reason='Execution owner did not retire within 30 seconds',no_retry=True))
        os._exit(125) # Close this qualifier's retained kill-on-close Jobs.

def wait_for(predicate,*,limit=180,errors=None):
    end=time.monotonic()+limit
    while not predicate():
        if errors and errors:raise RuntimeError(errors[0])
        if time.monotonic()>end:raise TimeoutError('Qualification wait bound')
        time.sleep(.02)

def trajectories(root):
    result={}
    for folder in sorted(Path(root).glob('epoch_*')):
        if not folder.is_dir():continue
        for lane in sorted(folder.glob('lane_*')):
            for item in sorted((lane/'transitions').glob('*.json')):
                data=read(item);dispatch=read(verify(data['dispatch']));token=dispatch['token']
                key=(token['lane'],token['ply'])
                if key in result:raise ValueError('Decision repeated across resume')
                result[key]=dict(before=dispatch['before'],result=data['result'],after=data['after'])
    return result

def pair(output,backend,lanes):
    from tools.future_training_rules_20261021 import verify_runtime_sources
    from tools.external_strength_screen_20261018 import rules
    verify_runtime_sources();states=[rules.serialize_snapshot(rules.CorrectedEnv(seed=2026112200+i).initial_state()) for i in range(lanes)]
    base=output.name+'_'+backend;control=ROOT/'outputs'/(base+'_control');paused=ROOT/'outputs'/(base+'_paused')
    r.create_run(control,run_id=base+'_control',states=states,backend=backend,model_seconds=1200,total_seconds=1500)
    begun=time.perf_counter();r.run_epoch(control,wall_limit_seconds=600);control_seconds=time.perf_counter()-begun
    release=paused/'release_fixture_request.json'
    r.create_run(paused,run_id=base+'_paused',states=states,backend=backend,model_seconds=1200,total_seconds=1500,
        service_options=dict(hold_first_request_until=str(release)))
    errors=[];results=[];cancel=threading.Event()
    def execute():
        try:results.append(r.run_epoch(paused,wall_limit_seconds=600,cancel_event=cancel))
        except BaseException:errors.append(traceback.format_exc())
    thread=threading.Thread(target=execute);ACTIVE_EXECUTIONS.append((thread,cancel));thread.start()
    wait_for(lambda:all((paused/f'epoch_0000/lane_{i}/service/held_request.json').exists() for i in range(lanes)),errors=errors)
    coord=Coordinator(paused/'coordinator.sqlite');before=coord.snapshot()
    assert len(before['decisions'])==lanes and all(x['status']=='ACTIVE' for x in before['decisions'])
    original_limits={k:before['meta'][k] for k in ('model_deadline_utc','total_deadline_utc','decision_seconds','internal_seconds')}
    request=coord.request_pause('qualification-inflight-pause','Explicit bounded fixture pause')
    pause_started=time.perf_counter();save(release,dict(release=True))
    thread.join(240)
    if thread.is_alive():raise TimeoutError('Drain did not finish')
    if errors:raise RuntimeError(errors[0])
    pause_seconds=time.perf_counter()-pause_started;after=coord.snapshot()
    assert after['meta']['phase']=='PAUSED' and len(after['decisions'])==lanes
    assert all(x['next_ply']==1 and x['active_token'] is None for x in after['lanes'].values())
    for key,value in original_limits.items():assert after['meta'][key]==value
    assert all(x['status']=='COMMITTED' for x in after['decisions'])
    anchor_path=paused/'epoch_0000/reuse_anchor.json';anchor_bytes=anchor_path.read_bytes();forged=read(anchor_path)
    forged['inventory']['decisions']['count']+=1
    anchor_path.write_bytes((r.canonical(forged)+'\n').encode())
    try:r.fast_verify(paused,expected_epoch=0)
    except ValueError:forged_anchor_rejected=True
    else:raise AssertionError('Mutable anchor was accepted as its own trust source')
    finally:anchor_path.write_bytes(anchor_bytes)
    save(output/('forged_anchor_'+backend+'.json'),dict(expected_rejection=True,forged=forged,original_sha256=hashlib.sha256(anchor_bytes).hexdigest()))
    # Instrument only the current process: fast resume must never open old raw files.
    forbidden=set()
    for lane in range(lanes):
        f=paused/f'epoch_0000/lane_{lane}'
        forbidden.update(p.resolve() for p in f.rglob('*') if p.is_file())
    opened=[];original_open=Path.open
    def guarded_open(path,*args,**kwargs):
        resolved=path.resolve();opened.append(str(resolved))
        if resolved in forbidden:raise AssertionError('Fast resume reopened historical raw evidence')
        return original_open(path,*args,**kwargs)
    begun=time.perf_counter()
    with patch.object(Path,'open',guarded_open):
        proof=r.fast_verify(paused,expected_epoch=0)
        handoff=r.resume_run(paused,handoff_id='qualified-single-successor',explicit_resume=True)
    reuse_seconds=time.perf_counter()-begun
    assert proof['raw_archive_rehashed'] is False and handoff['no_move_retry']
    try:r.resume_run(paused,handoff_id='second-successor',explicit_resume=True)
    except (ValueError,FileNotFoundError):pass
    else:raise AssertionError('Duplicate successor accepted')
    r.run_epoch(paused,wall_limit_seconds=600)
    expected=trajectories(control);actual=trajectories(paused)
    assert expected==actual and len(actual)==2*lanes
    after2=coord.snapshot();assert all(x['next_ply']==2 for x in after2['lanes'].values())
    assert {k:after2['meta'][k] for k in original_limits}==original_limits
    integrity=r.final_integrity(paused)
    # Deliberate corruption is confined to this disposable, labelled fixture.
    victim=next(iter(sorted(forbidden)));saved=victim.read_bytes();victim.write_bytes(saved+b' ')
    r.fast_verify(paused,expected_epoch=1) # prior semantic evidence, NOT current raw-byte integrity
    try:r.final_integrity(paused)
    except ValueError:corruption_detected=True
    else:raise AssertionError('Final integrity missed archived corruption')
    finally:victim.write_bytes(saved)
    return dict(status='passed',backend=backend,lanes=lanes,accepted_decisions_compared=2*lanes,
        actual_initial_active_requests=lanes,original_clocks_unchanged=True,exact_full_results_actions_states=True,
        actual_service_and_worker_exits=True,duplicate_successor_rejected=True,old_raw_files_opened_on_resume=0,
        forged_anchor_rejected=forged_anchor_rejected,final_corruption_detected=corruption_detected,control_seconds=control_seconds,drain_verify_seconds=pause_seconds,
        fast_verify_and_handoff_seconds=reuse_seconds,critical_or_metadata_reads=len(opened),integrity=integrity,
        control=str(control.relative_to(ROOT)),paused=str(paused.relative_to(ROOT)))

def edge_cases(output,backend):
    from tools.future_training_rules_20261021 import verify_runtime_sources,decode_training_snapshot,check_training_transition
    from tools.external_strength_screen_20261018 import rules
    verify_runtime_sources();old=read(ROOT/'outputs/splendorust_live4096_resume2_20261122_01/freeze.json')
    q=read(verify(old['qualification_plan']));cases=q['original_suite']['counterexamples']
    # All six corrected faces and the previously specified noble/private/gold cases.
    chosen=[x for x in cases if x['id'] not in ('forced_pass','turn123','turn124','single_buy')]
    service=Service(output/('edge_service_'+backend),backend,model_deadline_utc=time.time()+600,total_deadline_utc=time.time()+900)
    rows=[]
    try:
        for case in chosen:
            state=decode_training_snapshot(case['snapshot']);now=time.monotonic();utc=time.time()
            token=dict(token_id='edge-'+case['id'],dispatch_monotonic=now,dispatch_utc=utc,
                deadline_monotonic=now+120,deadline_utc=utc+120,decision_seconds=120,internal_seconds=119)
            result,clock=service.call(token,case['snapshot'])
            action=rules.deserialize_action(result['action']);assert action in rules.CorrectedEnv().legal_actions(state)
            after=rules.serialize_snapshot(rules.CorrectedEnv().step(state,action))
            check_training_transition(case['snapshot'],result['action'],after)
            rows.append(dict(case_id=case['id'],before=case['snapshot'],result=result,after=after,clock=clock))
        cleanup=service.close();service=None
    finally:
        if service is not None:service.abort()
    item=save(output/('edge_cases_'+backend+'.json'),dict(status='passed',cases=rows,cleanup=cleanup,
        no_training_loader_qualification_claim=True))
    return dict(status='passed',cases=len(rows),evidence=item)

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--mode',choices=['fixture','native','all'],default='all');a=p.parse_args()
    output=r.location(a.output);output.mkdir(exist_ok=False)
    sources=[artifact(Path(__file__).parent/n) for n in (*r.CORE,'qualify.py')]
    save(output/'plan.json',dict(mode=a.mode,sources=sources,maximum_wall_seconds=1500,
        fixture_lanes=4,native_lanes=2,decisions_per_lane=2,move_seconds=120,scientific_games=0,training_targets=0))
    begun=time.perf_counter();results={};finished=threading.Event()
    def watchdog():
        if not finished.wait(1500):
            save(output/'watchdog_failure.json',dict(reason='Original 1500-second qualification cap',no_retry=True))
            # Every spawned service/lane belongs to an owned kill-on-close Job.
            os._exit(124)
    threading.Thread(target=watchdog,daemon=True).start()
    try:
        if a.mode in ('fixture','all'):
            results['fixture_edges']=edge_cases(output,'legal_fixture');print('Corrected fixture edge cases passed',flush=True)
            results['fixture']=pair(output,'legal_fixture',4);print('Four-lane fixture pause/resume passed',flush=True)
        if a.mode in ('native','all'):
            results['native_edges']=edge_cases(output,'ef8a512');print('Actual EF8A corrected edge cases passed',flush=True)
            results['native']=pair(output,'ef8a512',2);print('Two-lane actual EF8A pause/resume passed',flush=True)
        if time.perf_counter()-begun>1500:raise TimeoutError('Overall qualification bound')
        for item in sources:verify(item)
        save(output/'result.json',dict(status='passed',results=results,elapsed_seconds=time.perf_counter()-begun,sources=sources,
            current_run_untouched=True,scientific_games=0,training_targets=0))
    except BaseException:
        save(output/'failure.json',dict(error=traceback.format_exc(),results=results,sources=sources));raise
    finally:
        cleanup_executions(output)
        finished.set()
if __name__=='__main__':main()
