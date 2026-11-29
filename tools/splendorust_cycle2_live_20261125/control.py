"""Four exact retained Windows Jobs; clean drain before any reusable checkpoint."""
from pathlib import Path
import multiprocessing as mp
import time
import traceback
import uuid
import psutil
from . import common as c,schedule,lane as collector
from tools.splendorust_future_pause_20261122.service import identity,absent,JobCustody
from tools.splendorust_sixworld512_20261114_v2.control import environment,observe_absence
from tools.local_player_qualification_128.clock import _WindowsJob
from tools.splendorust_future_pause_20261122.coordinator import Coordinator
from tools.splendorust_future_pause_20261122.coordinator import boot_id

def retirement_proof(custody,result,coord,lane,epoch):
    """A nonzero owned exit is admissible only for this epoch's terminal timeout."""
    failed=[]
    for item in result['services']:
        saved=c.read_bound(item)
        if saved['failed_clock'] is not None:failed.append((item,saved))
    if not failed:return custody.empty_proof(forced=False)
    c.require(len(failed)==1,'At most one deadline retirement before forced epoch drain')
    from . import verifier
    item,saved=failed[0];raw=verifier.read_decision_source(saved['failed_clock'])
    timeout_path=c.resolve(item).parent/'service/decision_timeout.json'
    failure=verifier.classify_deadline(raw,timeout_evidence=c.artifact(timeout_path) if timeout_path.exists() else None,
        source=saved['failed_clock'])
    token=raw['admission'];decision=coord.decision_snapshot(token['token_id']);row=coord.lane_snapshot(lane)
    c.require(decision['status']=='COMMITTED_FORFEIT' and decision['epoch']==epoch and decision['lane']==lane and
        row['terminal'] is True and row['game_id']==decision['game_id'] and row['next_ply']==decision['ply']+1 and
        decision['transition']['receipt']['source']==saved['failed_clock'] and
        decision['transition']['outcome']['classification']==failure,'Only the last already-proved original timeout can retire')
    proof=custody.empty_proof(forced=True)
    allowed={(x['pid'],x['created']) for x in [saved['identity'],*saved['owned_identities']]}
    c.require(all(code==0 or (ident['pid'],ident['created']) in allowed
        for ident,code in zip(proof['identities'],proof['exit_codes'],strict=True)),
        'Every unrelated lane/helper must actually exit0; no blanket nonzero exception')
    c.require(result['identity'] not in [saved['identity'],*saved['owned_identities']], 'The lane itself is not a timed-out model')
    proof.update(status='passed_expected_deadline_retirement',deadline_token_id=token['token_id'],
        deadline_receipt_sha256=c.digest(decision['transition']['receipt']),failed_service=item,
        classified_deadline=failure,clean_exit_claimed=False)
    return proof


def read_owned_rss(item,custody,*,process_factory=None):
    """An exited retained handle needs no RSS sample; every live error propagates."""
    process_factory=psutil.Process if process_factory is None else process_factory
    if not custody.api.alive(item['handle']):return 0
    try:
        process=process_factory(item['identity']['pid'])
        if process.create_time()!=item['identity']['created']:
            c.require(not custody.api.alive(item['handle']), 'RSS PID changed while original exact handle is live')
            return 0
        return process.memory_info().rss
    except psutil.NoSuchProcess:
        c.require(not custody.api.alive(item['handle']), 'Missing RSS process must have an exited retained exact handle')
        return 0


def create_cell(root,plan_item,release_item,cell,*,engineering=False):
    root=c.safe_path(root,output=True)
    c.require(not root.exists(), 'Unique new cell; no replacement or overwritten attempt')
    plan=c.validate_plan(c.read_bound(plan_item));release=c.read_bound(release_item)
    c.require(engineering is False, 'Live qualification uses exact reserved operational games, no alternate sample')
    expected=(dict(cell_id='operational',stage='operational',specifications=schedule.operational(plan['schedule']))
        if cell['stage']=='operational' else dict(cell_id=f"main_{cell['block']:02d}",stage='main',block=cell['block'],
            specifications=schedule.block(plan['schedule'],cell['block'])))
    c.require(cell==expected,'Exact prospective live block and reserved ordered pairs')
    c.boundary(plan,release,model=True)
    root.mkdir(parents=True,exist_ok=False)
    config=dict(plan=plan_item,release=release_item,cell_id=cell['cell_id'],specs=cell['specifications'],
        engineering=False,stage=cell['stage'],block=cell.get('block'),require_semantic_seal=True)
    c.save(root/'config.json',config)
    Coordinator.create(root/'coordinator.sqlite',lanes={i:dict(game_id=s['game_id'],state=schedule.initial(s),
        lease=dict(spec=s,plan=plan_item,cell_id=cell['cell_id'])) for i,s in enumerate(cell['specifications'][:4])},
        model_deadline_utc=release['model_unix_deadline'],total_deadline_utc=release['unix_deadline'],
        decision_seconds=120.,internal_seconds=119.,provenance=config)
    c.save(root/'ready.json',dict(status='ready',config=c.artifact(root/'config.json'),
        original_provenance_sha256=c.digest(config),coordinator_committed=True))
    return config

def run_epoch(root,boundary=lambda:None):
    root=c.safe_path(root);config,plan,release,coord=collector.load(root)
    meta=coord.meta_snapshot();epoch=meta['epoch']
    c.require(meta['phase']=='RUNNING', 'Only current unconsumed running epoch')
    c.require(meta['clock_domain']==boot_id(), 'Cross-boot continuation needs separately qualified root mapping')
    check=lambda:(boundary(),c.boundary(plan,release,model=True))
    check();folder=root/f'epoch_{epoch:04d}';folder.mkdir(exist_ok=False)
    c.save(folder/'owner.json',dict(identity=identity(),plan=config['plan'],release=config['release'],epoch=epoch))
    processes=[];jobs=[];custodies=[];ctx=mp.get_context('spawn');peak=0
    try:
        for lane in range(4):
            check();lane_dir=folder/f'lane_{lane}';lane_dir.mkdir()
            event=ctx.Event();process=ctx.Process(target=collector.lane_worker,args=(str(root),epoch,lane,event))
            from tools.splendorust_live4096_resume3_20261123.topology import service_launch_affinity
            with service_launch_affinity(plan['placement']['original_allowed'],psutil.Process().cpu_affinity(),plan['cpus']):
                process.start()
            processes.append(process)
            job=_WindowsJob(process.pid);jobs.append(job);custody=JobCustody(job);custodies.append(custody)
            c.save(lane_dir/'owner.json',dict(identity=identity(process.pid),parent=identity(),epoch=epoch,lane=lane,
                plan=config['plan'],windows_job_assigned=True))
            event.set()
        while any(p.is_alive() for p in processes):
            check();total=0
            for custody in custodies:
                custody.observe()
                for item in custody.retained.values():
                    rss=read_owned_rss(item,custody)
                    c.require(rss<=plan['limits']['process_rss'], 'Actual owned process RSS cap');total+=rss
            peak=max(peak,total);c.require(total<=plan['limits']['aggregate_rss'], 'Actual owned aggregate RSS cap')
            c.require(all(p.exitcode in (None,0) for p in processes), 'Lane failure is preserved; no retries')
            if all((folder/f'lane_{lane}/complete_ready.json').exists() for lane in range(4)):
                coord.request_pause(f'cell-complete-{epoch}', 'All scheduled endings; drain before exact whole-game replays')
            time.sleep(.05)
        for lane,process in enumerate(processes):
            process.join();c.require(type(process.exitcode) is int and process.exitcode==0, 'Actual lane exit0')
            result=c.read(folder/f'lane_{lane}/result.json')
            proof=retirement_proof(custodies[lane],result,coord,lane,epoch)
            proof.update(worker_identity=result['identity'],outer_job_empty_before_close=True)
            c.require(absent(result['identity']), 'Exact lane absent')
            c.save(folder/f'lane_{lane}/outer_cleanup.json',proof)
            coord.acknowledge_cleanup(lane,epoch=epoch,checkpoint_sha256=result['checkpoint']['sha256'],cleanup_receipt=proof)
        cp=coord.finalize_pause();c.require(cp['paused'] is True, 'All four exact lane checkpoints and proved exit dispositions')
        item=c.save(folder/'checkpoint.json',cp)
        all_complete=all(next(s for s in config['specs'][lane::4] if s['game_id']==coord.lane_snapshot(lane)['game_id'])==config['specs'][lane::4][-1]
            and coord.lane_snapshot(lane)['terminal'] for lane in range(4))
        if all_complete:
            for spec in config['specs']:collector.game_record(root,plan,spec)
        result=dict(status='paused',epoch=epoch,checkpoint=item,all_actual_exits=True,original_deadlines_unchanged=True,
            all_cell_games_completed=all_complete,cell_id=config['cell_id'],peak_owned_rss=peak,
            scientific_acceptance=False,next_required='selected_exact_replays_and_independent_cell_audit' if all_complete else 'independent_tail_audit_and_single_use_resume')
        c.save(folder/'execution.json',result);return result
    except BaseException:
        c.save(folder/'failure.json',dict(error=traceback.format_exc(),no_retry=True))
        raise
    finally:
        for custody in custodies:
            try:
                if custody.api.members(custody.job.handle):custody.terminate()
            finally:custody.close()
        for job in jobs:job.close()
        for process in processes:
            if process.is_alive():process.terminate()
            process.join(10)

def pause(root,request_id=None,reason='Explicit user pause'):
    return Coordinator(c.safe_path(root)/'coordinator.sqlite').request_pause(request_id or uuid.uuid4().hex,reason)

def qualification_pause_ready(root):
    """Engineering-only synchronization: four outstanding requests, no outcome inspection."""
    root=c.safe_path(root)
    if not (root/'ready.json').exists():return False
    ready=c.read(root/'ready.json');config=c.read_bound(ready['config'])
    c.require(ready==dict(status='ready',config=c.artifact(root/'config.json'),
        original_provenance_sha256=c.digest(config),coordinator_committed=True),'Committed initialization receipt before polling authority')
    c.require(config['stage']=='operational' and len(config['specs'])==8, 'Exact excluded eight-game operational pause fixture only')
    coord=Coordinator(root/'coordinator.sqlite');snapshot=coord.snapshot()
    return snapshot['meta']['phase']=='RUNNING' and all(
        lane['status']=='ACTIVE' and lane['active_token'] is not None for lane in snapshot['lanes'].values())

def seal_epoch(root,audit_item,execution_item,*,validate_actual_exit):
    """Parent supplies its qualified actual phase-exit validator, never a bool."""
    root=c.safe_path(root);config,plan,release,coord=collector.load(root)
    c.require(callable(validate_actual_exit), 'Independent exact phase-exit authority required')
    validate_actual_exit(execution_item,audit_item)
    audit=c.read_bound(audit_item);meta=coord.meta_snapshot();epoch=meta['epoch']
    c.require(meta['phase']=='PAUSED' and audit['status']=='passed_saved_epoch' and audit['epoch']==epoch,
        'Only independently checked current paused tail')
    cp=coord.read_checkpoint(meta['checkpoint_id'])
    c.require(audit['cell_id']==config['cell_id'] and audit['plan']==config['plan'], 'Exact prospective live cell audit')
    c.require(audit['checkpoint']==c.artifact(root/f'epoch_{epoch:04d}'/'checkpoint.json'), 'Exact audited checkpoint')
    previous=None if epoch==0 else coord.read_checkpoint_seal(epoch-1)['anchor']
    capsule=dict(schema='cycle2_live_move_boundary_capsule_v1',plan=config['plan'],release=config['release'],cell_id=config['cell_id'],
        epoch=epoch,checkpoint=cp,audit=audit_item,audit_actual_exit=execution_item,
        previous=None if previous is None else previous['capsule'],previous_sha256=None if previous is None else previous['tip_sha256'],
        checker_sources=plan['worker_inputs'],raw_integrity_required=True,scientific_acceptance=False)
    item=c.save(root/f'epoch_{epoch:04d}'/'capsule.json',capsule)
    anchor=dict(epoch=epoch,checkpoint_id=cp['checkpoint_id'],checkpoint_sha256=cp['checkpoint_sha256'],
        capsule=item,tip_sha256=c.digest(capsule),previous_sha256=capsule['previous_sha256'])
    return coord.seal_checkpoint(cp['checkpoint_id'],cp['checkpoint_sha256'],anchor)

def resume(root,*,handoff_id,explicit_resume,validate_actual_exit):
    root=c.safe_path(root);config,plan,release,coord=collector.load(root);meta=coord.meta_snapshot()
    c.require(explicit_resume is True and meta['phase']=='PAUSED', 'Explicit single-use clean resume')
    c.require(meta['clock_domain']==boot_id(), 'Cross-boot continuation needs separately qualified root mapping')
    c.boundary(plan,release,model=True);c.verify_worker_inputs(plan)
    sealed=coord.read_checkpoint_seal(meta['epoch']);c.require(sealed is not None, 'Saved independent tail seal required')
    anchor=sealed['anchor'];capsule=c.read_bound(anchor['capsule'])
    c.require(c.digest(capsule)==anchor['tip_sha256'] and capsule['plan']==config['plan'] and
        capsule['checker_sources']==plan['worker_inputs'] and capsule['release']==config['release'] and
        capsule['checkpoint']==coord.read_checkpoint(meta['checkpoint_id']), 'Exact authoritative unchanged boundary')
    validate_actual_exit(capsule['audit_actual_exit'],capsule['audit'])
    for lane in capsule['checkpoint']['body']['lanes']:
        c.require(all(absent(x) for x in lane['cleanup']['receipt']['identities']), 'Every previous exact identity remains absent')
    result=coord.resume(checkpoint_id=anchor['checkpoint_id'],checkpoint_sha256=anchor['checkpoint_sha256'],
        handoff_id=handoff_id,requester=dict(explicit_resume=True,identity=identity()),seal_sha256=sealed['seal_sha256'])
    c.save(root/f'handoff_{result["epoch"]:04d}.json',dict(handoff=result,seal=sealed,
        semantic_prefix_reused=True,historical_raw_rehashed=False,full_final_integrity_still_required=True))
    return result
