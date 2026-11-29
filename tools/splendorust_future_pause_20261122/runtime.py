"""Usable future decision runner: cooperative drain, durable state, fast resume.

This is a new infrastructure entry point, not authority to launch a scientific
study, migrate a dataset, skip scheduled model replays, or modify an old run.
All commands refuse existing experiment namespaces. Qualification positions
produce no game-strength estimate or training target.
"""
from pathlib import Path
import argparse,json,multiprocessing as mp,os,time,traceback,uuid
from .support import ROOT,canonical,digest,sha,save,read,artifact,verify
from .coordinator import Coordinator
from . import receipts,environment
from .service import Service,DeadlineExceeded,JobKernel,identity,absent

SCHEMA='future_cooperative_runner_v1'
CORE=('__init__.py','support.py','coordinator.py','receipts.py','service.py','runtime.py','verifier.py','environment.py')

def location(root):
    p=Path(root).resolve()
    if p.parent!=ROOT/'outputs' or not p.name.startswith('splendorust_future_pause_'):
        raise ValueError('Only separate future-run namespaces; old experiments are read-only')
    return p

def create_run(root,*,run_id,states,backend='legal_fixture',model_seconds=600,total_seconds=900,
               decision_seconds=120,internal_seconds=119,fixture_target_ply=2,service_options=None):
    """Prospective qualification run. A scientific caller must separately freeze its own study."""
    from tools.future_training_rules_20261021 import verify_runtime_sources,decode_training_snapshot
    source_guard=verify_runtime_sources();root=location(root);root.mkdir(exist_ok=False)
    if backend not in ('legal_fixture','ef8a512'):raise ValueError('Backend allowlist')
    if len(states) not in (1,2,4):raise ValueError('Fixed supported lane count')
    for state in states:decode_training_snapshot(state)
    now=time.time();science=dict(run_id=run_id,backend=backend,initials=states,
        decision_seconds=decision_seconds,internal_seconds=internal_seconds,
        model_deadline_utc=now+model_seconds,total_deadline_utc=now+total_seconds,
        fixture_target_ply=fixture_target_ply,service_options=service_options or {},
        qualification_only=True,scientific_games=0,training_targets=0)
    science_item=save(root/'science.json',science)
    core=[artifact(Path(__file__).parent/n) for n in CORE]
    rule_items=[artifact(ROOT/n) for n in source_guard]
    inherited_path=ROOT/'outputs/splendorust_live4096_resume2_20261122_01/freeze.json'
    inherited=read(inherited_path)['worker_inputs']
    authority=[artifact(inherited_path)]
    sources={i['path']:i for i in inherited+core}
    models=[science_item]
    if backend=='ef8a512':
        from tools.splendorust_teacher_variability_20261113.adapters import profile
        document=profile(512,3,'legacy');models=[save(root/'model_profile.json',document),*document['artifacts']]
        models=list({x['path']:x for x in models}.values())
        authority.append(artifact(root/'model_profile.json'))
    contained_sources,external_sources=environment.partition(list(sources.values()))
    models,external_models=environment.partition(models)
    external_by_path={}
    for item in external_sources+external_models:
        key=item['path'].casefold()
        if key in external_by_path and external_by_path[key]!=item:raise ValueError('Conflicting external source descriptor')
        external_by_path[key]=item
    expected_environment=environment.normalize_items(list(external_by_path.values()))
    environment_source=artifact(Path(__file__).parent/'environment.py')
    def initial_boundary():
        if time.time()>=science['model_deadline_utc']:raise TimeoutError('Original model cutoff during environment verification')
    environment_item=environment.write_manifest(ROOT,(root/'environment_manifest.json').relative_to(ROOT).as_posix(),
        expected_environment,authority=authority,checker_source=environment_source,boundary=initial_boundary)
    sources={i['path']:i for i in contained_sources+[environment_item]}
    scope=dict(run_id=run_id,science_sha256=digest(science),rules=rule_items,models=models,
        sources=sorted(sources.values(),key=lambda x:x['path']),schedule=[science_item],
        model_deadline_utc=science['model_deadline_utc'],total_deadline_utc=science['total_deadline_utc'])
    plan=dict(schema=SCHEMA,science=science,science_artifact=science_item,scope=scope,
        checker_sources=[artifact(Path(__file__).parent/'verifier.py'),artifact(__file__)],original_reference_unchanged=True,
        environment=dict(manifest=environment_item,expected_items=expected_environment,authority=authority,checker_source=environment_source))
    save(root/'plan.json',plan)
    lanes={i:dict(game_id=f'fixture_game_{i}',next_ply=0,state=s,lease=dict(run_id=run_id,lane=i,ordinal=i)) for i,s in enumerate(states)}
    Coordinator.create(root/'coordinator.sqlite',lanes=lanes,model_deadline_utc=scope['model_deadline_utc'],
        total_deadline_utc=scope['total_deadline_utc'],decision_seconds=decision_seconds,internal_seconds=internal_seconds,
        provenance=dict(scope_sha256=receipts.digest(scope),plan=artifact(root/'plan.json'),require_semantic_seal=True))
    return plan

def load_run(root,*,verify_bindings=True):
    root=location(root);plan=read(root/'plan.json')
    if plan['schema']!=SCHEMA or plan['science']!=read(verify(plan['science_artifact'])):raise ValueError('Exact future plan')
    coord=Coordinator(root/'coordinator.sqlite');meta=coord.meta_snapshot()
    if meta['provenance']!=dict(scope_sha256=receipts.digest(plan['scope']),plan=artifact(root/'plan.json'),require_semantic_seal=True):
        raise ValueError('Coordinator binds original immutable plan/scope')
    if verify_bindings:
        for group in ('rules','models','sources','schedule'):
            for item in plan['scope'][group]:receipts.verify_artifact(ROOT,item)
        binding=plan['environment']
        if binding['manifest'] not in plan['scope']['sources']:raise ValueError('Environment manifest not bound in scope')
        environment.verify_environment(ROOT,binding['manifest'],expected_items=binding['expected_items'],
            authority=binding['authority'],checker_source=binding['checker_source'],boundary=lambda:require_total_time(plan))
    return root,plan,coord

def lane_worker(root,epoch,lane,release):
    # Parent assigns this process to a kill-on-close Job before permitting children.
    if not release.wait(20):raise RuntimeError('No parent ownership release')
    from tools.future_training_rules_20261021 import verify_runtime_sources,decode_training_snapshot,check_training_transition
    from tools.external_strength_screen_20261018 import rules
    root,plan,coord=load_run(root);folder=root/f'epoch_{epoch:04d}'/f'lane_{lane}'
    sources=verify_runtime_sources();save(folder/'runtime_sources.json',dict(identity=identity(),sources=sources))
    start=coord.lane_snapshot(lane);save(folder/'start.json',start)
    service=None;token=None;records=[];retirement=None;target=plan['science']['fixture_target_ply']
    options=dict(plan['science']['service_options'])
    try:
        service=Service(folder/'service',plan['science']['backend'],options,
            model_deadline_utc=plan['scope']['model_deadline_utc'],total_deadline_utc=plan['scope']['total_deadline_utc'])
        while True:
            row=coord.lane_snapshot(lane);meta=coord.meta_snapshot()
            if meta['phase']=='DRAINING':break
            if meta['phase']!='RUNNING':raise RuntimeError('Blocked coordinator')
            if row['terminal'] or (target is not None and row['next_ply']>=target):
                if not (folder/'limit_ready.json').exists():save(folder/'limit_ready.json',dict(terminal=row['terminal'],next_ply=row['next_ply']))
                if time.time()>=plan['scope']['total_deadline_utc']:raise TimeoutError('Original total deadline')
                time.sleep(.02);continue
            token=coord.try_dispatch(lane,epoch=epoch,game_id=row['game_id'],ply=row['next_ply'],
                before_sha256=digest(row['state']),owner=identity())
            if not token['granted']:
                if token.get('phase')=='DRAINING':break
                raise RuntimeError('No new dispatch: '+canonical(token))
            dispatch_item=save(folder/'dispatches'/f"p{row['next_ply']:04d}.json",dict(token=token,before=row['state']))
            try:result,clock=service.call(token,row['state'],plan['science']['internal_seconds'])
            except DeadlineExceeded as error:
                outcome=dict(reason='timeout_forfeit',no_retry=True,losing_seat=row['state']['state']['current_player'])
                item=save(folder/'forfeits'/f"p{row['next_ply']:04d}.json",dict(kind='forfeit',token=token,
                    receipt=error.receipt,outcome=outcome,dispatch=dispatch_item))
                coord.record_forfeit(token['token_id'],receipt=error.receipt,outcome=outcome)
                records.append(item);retirement=error.cleanup;service=None;token=None;continue
            receipt=coord.record_response(token['token_id'],response_sha256=digest(result),receipt=clock)
            state=decode_training_snapshot(row['state']);action=rules.deserialize_action(result['action'])
            if action not in rules.CorrectedEnv().legal_actions(state):raise ValueError('Illegal accepted action')
            after=rules.serialize_snapshot(rules.CorrectedEnv().step(state,action))
            check_training_transition(row['state'],result['action'],after)
            transition=dict(token_id=token['token_id'],before_sha256=digest(row['state']),after_sha256=digest(after),
                response_sha256=digest(result),next_ply=row['next_ply']+1)
            item=save(folder/'transitions'/f"p{row['next_ply']:04d}.json",dict(transition=transition,after=after,result=result,clock=clock,dispatch=dispatch_item))
            coord.commit_transition(token['token_id'],receipt_sha256=receipt['sha256'],state=after,
                transition=dict(transition,source=item),terminal=after['state']['terminal'])
            records.append(item);token=None
        row=coord.lane_snapshot(lane)
        custody=save(folder/'custody.json',dict(identity=identity(),start=artifact(folder/'start.json'),records=records,head=row['head']))
        cp=coord.checkpoint_lane(lane,epoch=epoch,expected_head=row['head'],custody=custody)
        cleanup=retirement if retirement is not None else service.close();service=None
        save(folder/'result.json',dict(status='drained',identity=identity(),lane=lane,epoch=epoch,
            checkpoint=cp,cleanup=cleanup,records=records,custody=custody))
    except BaseException:
        failure=save(folder/'failure.json',dict(error=traceback.format_exc(),identity=identity(),token=token,no_retry=True))
        if token is not None:
            try:coord.mark_unknown(token['token_id'],dict(evidence=failure))
            except ValueError:pass
        raise
    finally:
        if service is not None:service.abort()

def run_epoch(root,*,wall_limit_seconds=600,cancel_event=None):
    """Runs until an explicit pause, or the prospectively declared fixture boundary."""
    from tools.local_player_qualification_128.clock import _WindowsJob
    root,plan,coord=load_run(root);meta=coord.meta_snapshot();epoch=meta['epoch']
    if meta['phase']!='RUNNING':raise ValueError('Run requires current single-use RUNNING epoch')
    if time.time()>=min(plan['scope']['model_deadline_utc'],plan['scope']['total_deadline_utc']):raise TimeoutError('Original deadline before spawn')
    folder=root/f'epoch_{epoch:04d}';folder.mkdir(exist_ok=False)
    save(folder/'owner.json',dict(identity=identity(),plan=artifact(root/'plan.json'),epoch=epoch))
    deadline=min(time.time()+wall_limit_seconds,plan['scope']['total_deadline_utc'])
    processes=[];jobs=[];identities=[];ctx=mp.get_context('spawn')
    try:
        for lane in range(len(plan['science']['initials'])):
            if cancel_event is not None and cancel_event.is_set():raise RuntimeError('Qualification cancelled before spawn')
            if time.time()>=plan['scope']['model_deadline_utc']:raise TimeoutError('Original model deadline before spawn')
            release=ctx.Event();p=ctx.Process(target=lane_worker,args=(str(root),epoch,lane,release));p.start();processes.append(p)
            ident=identity(p.pid);identities.append(ident);job=_WindowsJob(p.pid);jobs.append(job);release.set()
        while any(p.is_alive() for p in processes):
            if cancel_event is not None and cancel_event.is_set():raise RuntimeError('Qualification cancelled; no decision retry')
            if any(p.exitcode not in (None,0) for p in processes):raise RuntimeError('Failed lane, no retry')
            if time.time()>deadline:raise TimeoutError('Prospective epoch/total bound')
            if all((folder/f'lane_{i}/limit_ready.json').exists() for i in range(len(processes))):
                coord.request_pause(f'fixture-limit-{epoch}','Prospective qualification boundary; no scientific result')
            time.sleep(.02)
        for lane,p in enumerate(processes):
            p.join();assert p.exitcode==0 and absent(identities[lane])
            row=read(folder/f'lane_{lane}/result.json');cleanup=row['cleanup']
            if not all(absent(x) for x in cleanup['identities']):raise RuntimeError('Descendant survived')
            api=JobKernel();counts=api.accounting(jobs[lane].handle)
            if api.members(jobs[lane].handle) or counts['active'] or counts['total']!=len(cleanup['identities'])+1:
                raise RuntimeError('Outer lane Job has live or unaccounted descendants; no clean pause')
            proof=dict(cleanup,identities=[*cleanup['identities'],identities[lane]],exit_codes=[*cleanup['exit_codes'],p.exitcode],
                outer_job_empty_before_close=True,outer_job_accounting=counts,worker_identity=identities[lane])
            save(folder/f'lane_{lane}/outer_cleanup.json',proof)
            coord.acknowledge_cleanup(lane,epoch=epoch,checkpoint_sha256=row['checkpoint']['sha256'],cleanup_receipt=proof)
        require_total_time(plan)
        cp=coord.finalize_pause()
        if not cp['paused']:raise RuntimeError('Missing lane checkpoint')
        item=save(folder/'checkpoint.json',cp)
        result=dict(status='paused',checkpoint=item,epoch=epoch,all_actual_exits=True,original_deadlines_unchanged=True)
        save(folder/'execution.json',result)
        return seal_epoch(root,plan,coord,epoch,cp)
    except BaseException:
        save(folder/'failure.json',dict(error=traceback.format_exc(),no_retry=True))
        raise
    finally:
        for job in jobs:job.close()
        for p in processes:
            if p.is_alive():p.terminate()
            p.join(10)

def require_total_time(plan):
    if time.time() >= plan['scope']['total_deadline_utc']:
        raise TimeoutError('Original total deadline; no extension during verification')

def save_once(path,value):
    if Path(path).exists():
        if Path(path).read_bytes() != (canonical(value)+'\n').encode():raise ValueError('Existing publication differs')
        return artifact(path)
    return save(path,value)

def seal_epoch(root,plan,coord,epoch,cp):
    """Independently verify only the new tail; reuse prior sealed verification."""
    from .verifier import audit_epoch
    require_total_time(plan);folder=root/f'epoch_{epoch:04d}'
    previous=None;prior_ids=dict(games=[],decisions=[],replays=[]);previous_cp=None
    if epoch:
        sealed=coord.read_checkpoint_seal(epoch-1);previous=sealed['anchor']
        fast_verify(root,expected_epoch=epoch-1)
        prior_ids=read(verify(previous['semantic_receipt']))['evidence']['ordered_ids']
        previous_cp=coord.read_checkpoint(sealed['checkpoint_id'])
    checked=audit_epoch(root,plan,coord,epoch,prior_ids,previous_cp)
    require_total_time(plan)
    ids=checked['ordered_ids'];inventory=receipts.inventory_from_ids(**ids)
    manifest=save_once(folder/'archive_manifest.json',dict(artifacts=checked['archive'],
        previous=None if previous is None else previous['archive_manifest']))
    semantic=dict(schema=receipts.RECEIPT_SCHEMA,status='passed',complete=True,scope_sha256=receipts.digest(plan['scope']),
        inventory=inventory,checker_sources=plan['checker_sources'],checks={k:True for k in receipts.CHECKS},
        evidence=dict(ordered_ids=ids,archive_manifests=[manifest],lane_snapshots=checked['lane_snapshots'],
            checks_detail=dict(replay='No scientific full-game replay obligation in this infrastructure fixture; independent corrected transitions verified separately',
                qualification_only=True,scientific_acceptance=False)))
    semantic_item=save_once(folder/'semantic_receipt.json',semantic)
    sealed=receipts.build_checkpoint(ROOT,scope=plan['scope'],sequence=epoch,
        previous_sha256=None if previous is None else previous['tip_sha256'],coordinator_state=cp,
        inventory=inventory,verification_receipts=[semantic_item],checker_sources=plan['checker_sources'],new_tail=[])
    capsule_path=folder/'capsule.json'
    if capsule_path.exists():
        if read(capsule_path)!=sealed['capsule']:raise ValueError('Existing capsule differs')
        published=dict(artifact=artifact(capsule_path),digest=sealed['digest'])
    else:published=receipts.write_checkpoint(ROOT,capsule_path.relative_to(ROOT).as_posix(),sealed['capsule'])
    anchor=dict(epoch=epoch,checkpoint_id=cp['checkpoint_id'],checkpoint_sha256=cp['checkpoint_sha256'],
        capsule=published['artifact'],tip_sha256=published['digest'],
        previous_sha256=None if previous is None else previous['tip_sha256'],inventory=inventory,
        semantic_receipt=semantic_item,archive_manifest=manifest,checkpoint=artifact(folder/'checkpoint.json'))
    require_total_time(plan)
    coord.seal_checkpoint(cp['checkpoint_id'],cp['checkpoint_sha256'],anchor)
    save_once(folder/'reuse_anchor.json',anchor);return anchor

def fast_verify(root,*,expected_epoch):
    root,plan,coord=load_run(root);require_total_time(plan)
    folder=root/f'epoch_{expected_epoch:04d}';sealed=coord.read_checkpoint_seal(expected_epoch)
    if sealed is None:raise ValueError('No verified checkpoint seal for this epoch')
    anchor=sealed['anchor']
    # SQLite is the separate coordinator authority, never a self-supplied capsule tip.
    save_once(folder/'reuse_anchor.json',anchor)
    proof=receipts.verify_checkpoint(ROOT,anchor['capsule'],expected_scope=plan['scope'],expected_sequence=expected_epoch,
        expected_previous_sha256=anchor['previous_sha256'],trusted_tip_sha256=anchor['tip_sha256'],
        trusted_checker_sources=plan['checker_sources'],expected_inventory=anchor['inventory'])
    cp=coord.read_checkpoint(sealed['checkpoint_id']);capsule=read(verify(anchor['capsule']))
    if capsule['payload']['coordinator_state']!=cp or read(verify(anchor['checkpoint']))!=cp:
        raise ValueError('Authoritative coordinator checkpoint differs')
    require_total_time(plan);return proof

def resume_run(root,*,handoff_id,explicit_resume):
    if explicit_resume is not True:raise ValueError('Explicit resume required')
    root,plan,coord=load_run(root,verify_bindings=False);meta=coord.meta_snapshot()
    if meta['phase']!='PAUSED':raise ValueError('Resume requires PAUSED state; no duplicate successor')
    epoch=meta['epoch'];proof=fast_verify(root,expected_epoch=epoch)
    sealed=coord.read_checkpoint_seal(epoch);cp=coord.read_checkpoint(sealed['checkpoint_id'])
    result=coord.resume(checkpoint_id=cp['checkpoint_id'],checkpoint_sha256=cp['checkpoint_sha256'],handoff_id=handoff_id,
        requester=dict(explicit_resume=True,identity=identity()),seal_sha256=sealed['seal_sha256'])
    save(root/f'handoff_{result["epoch"]:04d}.json',dict(handoff=result,semantic_reuse=proof));return result

def final_integrity(root):
    """Mandatory before acceptance: full preserved raw chain, one integrity pass."""
    root,plan,coord=load_run(root,verify_bindings=False);epoch=coord.meta_snapshot()['epoch'];fast_verify(root,expected_epoch=epoch)
    anchor=coord.read_checkpoint_seal(epoch)['anchor'];item=anchor['archive_manifest'];count=0;seen=set()
    while item is not None:
        require_total_time(plan);manifest=read(verify(item))
        for raw in manifest['artifacts']:
            if raw['path'] in seen:raise ValueError('Duplicate archived artifact')
            verify(raw);seen.add(raw['path']);count+=1
        item=manifest['previous']
    require_total_time(plan)
    return dict(status='passed_final_archive_integrity',raw_artifacts=count,scientific_acceptance=False,
        remaining='A new scientific study must separately satisfy its frozen game, replay and stopping criteria')

def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['run','pause','resume','status','final-integrity']);p.add_argument('--root',required=True)
    a=p.parse_args();root=location(a.root)
    if a.command=='pause':result=Coordinator(root/'coordinator.sqlite').request_pause(uuid.uuid4().hex,'Explicit user pause')
    elif a.command=='resume':resume_run(root,handoff_id=uuid.uuid4().hex,explicit_resume=True);result=run_epoch(root)
    elif a.command=='run':result=run_epoch(root)
    elif a.command=='status':result=Coordinator(root/'coordinator.sqlite').snapshot()
    else:result=final_integrity(root)
    print(canonical(result))
if __name__=='__main__':main()
