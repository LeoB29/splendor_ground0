"""Saved-only independent clock, native-work, target and dictionary-ledger checks."""
from copy import deepcopy
from pathlib import Path
import json
import os
from . import common as c
from tools.splendorust_search512_20261101 import scientific
from tools.splendorust_future_pause_20261122.service import absent
from tools.splendorust_collection4096_resume_20261118_v2.ownership import verify_observations

class SavedCoordinator:
    """Immutable authority snapshot consumed by a cacheable closed-epoch audit."""
    def __init__(self,item):
        self.item=item;self.value=c.read_artifact(item)
        c.require(self.value['schema']=='cycle2_closed_coordinator_v1', 'Closed coordinator snapshot schema')
    def meta_snapshot(self):return deepcopy(self.value['meta'])
    def snapshot(self):return dict(meta=self.meta_snapshot(),lanes=deepcopy(self.value['lanes']),
        decisions=[dict(token_id=d['token_id'],status=d['status']) for d in self.value['decisions']])
    def decision_snapshot(self,token_id):
        return deepcopy(next(d for d in self.value['decisions'] if d['token_id']==token_id))
    def lane_snapshot(self,lane):return deepcopy(self.value['lanes'][str(lane)])
    def read_checkpoint(self,key):return deepcopy(next(x for x in self.value['checkpoints'] if x['checkpoint_id']==key))
    def read_checkpoint_seal(self,epoch):return deepcopy(next((x for x in self.value['seals'] if x['epoch']==epoch),None))
    def verify_log(self):
        previous=None
        for index,entry in enumerate(self.value['events'],1):
            body=entry['body'];c.require(body['sequence']==index and body['previous_sha256']==previous and
                c.digest(body)==entry['sha256'], 'Complete saved coordinator event chain')
            previous=entry['sha256']
        return dict(events=len(self.value['events']),head=previous)

def closed_snapshot(cellroot):
    from tools.splendorust_future_pause_20261122.coordinator import Coordinator
    root=c.safe_path(cellroot);coord=Coordinator(root/'coordinator.sqlite')
    with coord._db() as db:
        meta=coord._meta(db);c.require(meta['phase']=='PAUSED', 'Only closed authority may be snapshotted')
        value=dict(schema='cycle2_closed_coordinator_v1',meta=meta,
            lanes={k:json.loads(v) for k,v in db.execute('SELECT lane,body FROM lanes ORDER BY lane')},
            decisions=[json.loads(v) for v, in db.execute('SELECT body FROM decisions ORDER BY rowid')],
            checkpoints=[json.loads(v) for v, in db.execute('SELECT body FROM checkpoints ORDER BY rowid')],
            seals=[json.loads(v) for v, in db.execute('SELECT body FROM semantic_seals ORDER BY epoch')],
            events=[dict(body=json.loads(v),sha256=h) for v,h in db.execute('SELECT body,sha256 FROM events ORDER BY seq')],
            leases=[dict(game_id=g,lane=l,epoch=e,body=json.loads(v)) for g,l,e,v in db.execute('SELECT game_id,lane,epoch,body FROM leases ORDER BY rowid')])
    path=root/f'epoch_{meta["epoch"]:04d}'/'coordinator_snapshot.json'
    if path.exists():
        saved=c.read(path)
        # A later semantic seal may legitimately extend only the seal/event suffix.
        for key in ('lanes','decisions','leases'):c.require(saved[key]==value[key], 'Closed epoch changed after snapshot')
        c.require(saved['meta']['epoch']==meta['epoch'] and saved['meta']['checkpoint_id']==meta['checkpoint_id'], 'Same paused checkpoint')
        return c.artifact(path)
    return c.save(path,value)

def input_closure(cellroot,plan,*,phase_inputs):
    """Complete frozen read set; root includes returned snapshot in audit inputs."""
    root=c.safe_path(cellroot);snapshot=closed_snapshot(root);state=SavedCoordinator(snapshot)
    epoch=state.meta_snapshot()['epoch'];artifacts={};path_sets=[];absences=[]
    def add(item):
        c.require(item['path'] not in artifacts or artifacts[item['path']]==item, 'Unambiguous closure descriptor')
        artifacts[item['path']]=item
    def folder(path):
        names=[]
        if not path.exists():
            absences.append(path.relative_to(c.ROOT).as_posix());return
        for parent,dirs,files in os.walk(path,followlinks=False):
            for name in sorted(dirs+files):c.safe_path(Path(parent)/name)
            for name in sorted(files):
                entry=Path(parent)/name
                c.require('.pending.' not in entry.name, 'Partial publication cannot enter a passed read set')
                relative=entry.relative_to(c.ROOT).as_posix()
                if relative not in artifacts:add(c.artifact(entry))
                names.append(entry.relative_to(path).as_posix())
        names.sort()
        path_sets.append(dict(root=path.relative_to(c.ROOT).as_posix(),paths=names))
    folder(root/'games')
    for index in range(epoch+1):
        base=root/f'epoch_{index:04d}'
        for lane in range(4):folder(base/f'lane_{lane}')
        for name in ('owner.json','execution.json','checkpoint.json','coordinator_snapshot.json'):
            add(c.artifact(base/name))
    add(c.artifact(root/'config.json'));add(c.artifact(root/'coordinator_ready.json'));add(phase_inputs['plan_item'])
    for item in plan['worker_inputs']+[plan['global_plan'],plan['schedule'],plan['qualification_cases']]:add(item)
    for value in plan['teacher'].values():
        if type(value) is dict and set(value)=={'path','bytes','sha256'}:add(value)
    config=c.read(root/'config.json');add(config['release'])
    for index in range(epoch):
        capsule_item=c.artifact(root/f'epoch_{index:04d}'/'capsule.json');add(capsule_item)
        add(c.artifact(root/f'handoff_{index+1:04d}.json'))
        capsule=c.read_artifact(capsule_item)
        add(capsule['audit']);add(capsule['audit_actual_exit'])
        prior=c.read_artifact(capsule['audit'])
        prior_tail=prior.get('epoch_audit',prior)
        for descriptor in prior_tail['archive']:add(descriptor)
        observed=c.read_artifact(capsule['audit_actual_exit'])
        add(observed['request']);add(observed['result'])
        request=c.read_artifact(observed['request']);add(request['stage'])
        stage=c.read_artifact(request['stage']);add(stage['independent_review'])
        for item in stage['sources']+stage.get('runtime_inputs',[]):add(item)
        folder(c.safe_path(observed['request']['path']).parent)
    # Explicit outer-exit projection files; never recursively expand old scientific archives.
    pending=[phase_inputs[key] for key in ('collect_execution','replay_execution') if phase_inputs.get(key) is not None]
    seen=set()
    while pending:
        item=pending.pop(0);c.require(item['path'] not in seen, 'No cyclic replay actual-exit chain');seen.add(item['path'])
        add(item);receipt=c.read_artifact(item)
        add(receipt['request']);add(receipt['result'])
        request=c.read_artifact(receipt['request']);stage=c.read_artifact(request['stage']);add(request['stage'])
        if request['inputs'].get('prior_replay_execution') is not None:pending.append(request['inputs']['prior_replay_execution'])
        for item in stage['sources']+stage.get('runtime_inputs',[]):add(item)
        add(stage['independent_review'])
        result=c.read_artifact(receipt['result'])['payload']['result'];add(result)
        folder(c.safe_path(receipt['request']['path']).parent)
    for lane in range(4):
        base=root/f'epoch_{epoch:04d}'/f'lane_{lane}'
        absences += [(base/x).relative_to(c.ROOT).as_posix() for x in ('failure.json','service/failure.json','service/original_cutoff.json','service/deadline.json','service/internal_deadline.json')]
    absences.append((root/f'epoch_{epoch:04d}'/'failure.json').relative_to(c.ROOT).as_posix())
    return dict(artifacts=sorted(artifacts.values(),key=lambda x:x['path']),path_sets=path_sets,absences=sorted(set(absences)),authority_snapshot=snapshot)

def reuse_guard(cellroot,snapshot_item):
    """Dynamic process/checkpoint guard additional to fresh-content cache validation."""
    from tools.splendorust_future_pause_20261122.coordinator import Coordinator
    root=c.safe_path(cellroot);saved=SavedCoordinator(snapshot_item);coord=Coordinator(root/'coordinator.sqlite')
    meta=saved.meta_snapshot();cp=saved.read_checkpoint(meta['checkpoint_id'])
    with coord._db() as db:
        current=coord._meta(db)
        lanes={k:json.loads(v) for k,v in db.execute('SELECT lane,body FROM lanes ORDER BY lane')}
        decisions=[json.loads(v) for v, in db.execute('SELECT body FROM decisions ORDER BY rowid')]
        leases=[dict(game_id=g,lane=l,epoch=e,body=json.loads(v)) for g,l,e,v in db.execute('SELECT game_id,lane,epoch,body FROM leases ORDER BY rowid')]
    c.require(current['phase']=='PAUSED' and current==meta and lanes==saved.value['lanes'] and
        decisions==saved.value['decisions'] and leases==saved.value['leases'],
        'Cache reuse requires this exact current closed authority; advanced or changed coordinator rejects')
    c.require(coord.read_checkpoint(meta['checkpoint_id'])==cp, 'Original checkpoint remains exact coordinator authority')
    for lane in cp['body']['lanes']:
        c.require(all(absent(item) for item in lane['cleanup']['receipt']['identities']), 'Exact cached source workers/services remain absent')
    return dict(status='passed',historical_raw_rehashed=False)

def verify_cell_partition(root,config,authority,epoch):
    """Every scientific move file is represented; coordination files are explicitly mutable."""
    allowed_files={'config.json','coordinator_ready.json','coordinator.sqlite','coordinator.sqlite-wal','coordinator.sqlite-shm'}
    allowed_files|={f'handoff_{i:04d}.json' for i in range(1,epoch+1)}
    allowed_dirs={'games',*(f'epoch_{i:04d}' for i in range(epoch+1))}
    for path in root.iterdir():
        c.safe_path(path)
        c.require(path.name in (allowed_dirs if path.is_dir() else allowed_files), 'Unclassified cell-root evidence: '+path.name)
    expected_moves={d['transition']['receipt']['source']['path'] for d in authority}
    actual_moves=set();spec_ids={s['game_id'] for s in config['specs']}
    games=root/'games'
    if games.exists():
        for game in games.iterdir():
            c.require(game.is_dir() and game.name in spec_ids, 'Only exact scheduled game folders')
            for child in game.iterdir():
                c.require(child.name in ('moves','game.json') and (child.is_dir() if child.name=='moves' else child.is_file()), 'Exact game source partition')
            if (game/'moves').exists():
                for move in (game/'moves').iterdir():
                    c.require(move.is_file(), 'Move directory contains only immutable files');c.safe_path(move)
                    actual_moves.add(move.relative_to(c.ROOT).as_posix())
    c.require(actual_moves==expected_moves, 'Exhaustive raw move files equal every authoritative accepted move')
    return dict(status='passed',move_files=len(actual_moves),mutable_coordination_files=sorted(x for x in allowed_files if x.startswith('coordinator.sqlite')))

def verify_move(row):
    token=row['dispatch'];clock=row['clock'];result=row['result']
    c.require(token['decision_seconds']==120. and token['internal_seconds']==119. and
        token['game_id']==row['game_id'] and token['ply']==row['ply'] and
        token['before_sha256']==c.digest(row['before']), 'Original exact dispatch and120s clock')
    c.require(clock['token_id']==token['token_id'] and clock['status']=='ok' and clock['accepted'] is True and
        token['dispatch_monotonic']<=clock['received_monotonic']<=token['deadline_monotonic'] and
        token['dispatch_utc']<=clock['received_utc']<=token['deadline_utc'] and
        token['deadline_monotonic']<=token['dispatch_monotonic']+120. and
        token['deadline_utc']<=min(token['dispatch_utc']+120.,token['model_deadline_utc']), 'Complete original response clock')
    c.require(clock['response_sha256']==c.digest(result) and row['action']==result['action'] and
        row['trace']==result['diagnostics'] and row['training_capture']==result['training_capture'] and
        row['teacher']==result['teacher'] and result['before_sha256']==c.digest(row['before']), 'Full accepted scientific response')
    response=c.read_artifact(clock['source'])
    c.require(response==dict(packet=dict(status='ok',token_id=token['token_id'],result=result),
        received_monotonic=clock['received_monotonic'],received_utc=clock['received_utc']), 'Durable transport packet equals clock/result')
    forensic=c.read_artifact(row['forensic'])
    request=forensic['request']
    c.require(forensic['event']=='complete_result_before_worker_send' and forensic['token_id']==token['token_id'] and
        forensic['result']==result and request['operation']=='decision' and request['token_id']==token['token_id'] and
        request['state']==row['before'] and request['deadline_monotonic']==token['deadline_monotonic'] and
        request['internal_deadline_monotonic']==min(token['deadline_monotonic'],token['dispatch_monotonic']+119.),
        'Complete original service forensic request/result')
    journal=c.read_artifact(row['inference_journal'])
    c.require(journal['token_id']==token['token_id'] and journal['request']==request and journal['all_callbacks_complete'] is True,
        'Independent actual callback journal binds complete original request')
    callbacks=[callback for phase in row['trace']['phases'] for callback in phase['inference']]
    c.require(len(journal['callbacks'])==len(callbacks)==row['trace']['inference_calls'], 'Every native callback attributed exactly once')
    previous=token['dispatch_monotonic']
    for index,(entry,callback) in enumerate(zip(journal['callbacks'],callbacks,strict=True)):
        c.require(entry['token_id']==token['token_id'] and type(entry['sequence']) is int and entry['sequence']==index and
            entry['batch']==callback['batch']==1 and entry['input_sha256']==callback['input_sha256'] and
            entry['output_sha256']==callback['output_sha256'] and entry['direct_same_process_cpu'] is True and
            entry['queue_seconds']==0. and previous<=entry['submitted_monotonic']==entry['dispatch_monotonic']<=entry['complete_monotonic']
            <entry['deadline_monotonic']==request['internal_deadline_monotonic'] and
            entry['complete_monotonic']<=clock['received_monotonic'], 'Exact serialized callback identity, output and original clock')
        previous=entry['complete_monotonic']
    from tools.external_strength_screen_20261018 import rules
    from tools.future_training_rules_20261021 import decode_training_snapshot
    state=decode_training_snapshot(row['before'])
    legal=rules.CorrectedEnv().legal_actions(state)
    c.require(result['legal_sha256']==c.digest([rules.serialize_action(a) for a in legal]), 'Exact corrected legal support')
    # This frozen checker independently replays the compound turn through its dictionary ledger.
    scientific.audit_decision(row['observer'],row['action'],row['trace'],'search',
        before=row['before'],after=row['after'],expected_quota=512)
    return dict(status='passed',token_id=token['token_id'],ply=row['ply'])

def verify_cleanup(proof):
    c.require(proof['status']=='passed' and proof['actual_exit_confirmed'] is True and proof['all_identities_absent'] is True
        and proof['cleanup_errors']==[] and proof['actual_job_empty'] is True, 'Complete clean actual closure')
    c.require(len(proof['identities'])==len(proof['exit_codes']) and proof['identities'] and
        all(type(code) is int and code==0 for code in proof['exit_codes']) and all(absent(x) for x in proof['identities']),
        'Every exact owned process actually exited0 and is absent')
    verify_observations(dict(proof,identity=proof['worker_identity']))
    return True

def selected_replays(game_document):
    selected={}
    for item in game_document['rows']:
        row=c.read_artifact(item);ply=row['ply']
        if row['training_capture']['eligible']:
            band=0 if ply<20 else 1 if ply<40 else 2
            if band not in selected:selected[band]=item
    return [selected[k] for k in sorted(selected)]

def verify_replay(original_item,replay_item):
    original=c.read_artifact(original_item);replay=c.read_artifact(replay_item)
    verify_move(replay)
    c.require(replay['replay_of']==original_item and replay['other_clients_inactive'] is True and
        replay['lane']==(original['lane']+1)%4, 'Exact prospective alternate-lane isolated replay')
    for key in ('before','observer','action','after','result','trace','training_capture','teacher','spec','ply','actor'):
        c.require(replay[key]==original[key], 'Exact captured replay '+key)
    return dict(status='passed',original=original_item,replay=replay_item)

def verify_replay_segments(result,plan,runtime_sources):
    checks=[]
    for segment in result['segments']:
        root=c.safe_path(segment['service_folder']);ready=c.read(root/'ready.json');cleanup=c.read(root/'actual_exit.json')
        c.require(ready['status']=='ready' and ready['backend']=='r0_capture' and len(ready['native'])==1 and
            c.read(root/'runtime_sources.json')==dict(identity=ready['identity'],sources=runtime_sources) and
            c.read(root/'teacher_identity.json')['teacher']==plan['teacher'] and
            c.read(root/'actual_runtime_qualification.json')['status']=='passed' and
            c.read(root/'runtime_final.json')==dict(status='passed',model_id=c.TEACHER,weights_sha256=c.WEIGHTS,
                all_modules_eval=True,optimizer_created=False,model_updates=0), 'Every replay service has exact admitted source/model readiness and final weights')
        c.require(cleanup==segment['cleanup'] and cleanup['status']=='passed' and cleanup['actual_exit_confirmed'] is True and
            cleanup['all_job_members_accounted'] is True and cleanup['actual_job_empty'] is True and cleanup['cleanup_errors']==[] and
            cleanup['job_accounting']['active']==0 and cleanup['job_accounting']['total']==len(cleanup['identities']) and
            len(cleanup['identities'])==len(cleanup['exit_codes']) and all(type(x) is int and x==0 for x in cleanup['exit_codes']) and
            all(absent(x) for x in cleanup['identities']), 'Every completed replay segment actually closed cleanly')
        verify_observations(dict(cleanup,identity=ready['identity']))
        for name,offset in (('responses',1),('forensic',0),('inference',0)):
            folder=root/name;actual=[] if not folder.exists() else sorted(x.name for x in folder.iterdir())
            c.require(actual==[f'{i+offset:08d}.json' for i in range(len(segment['checks']))], 'Complete replay '+name+' partition')
        for index,check in enumerate(segment['checks']):
            row=c.read_artifact(check['replay'])
            placement=c.read_artifact(row['forensic'])['placement']
            c.require(placement['service']==ready['identity'] and
                [x['identity'] for x in placement['native']]==ready['native'], 'Exact replay service/native identity')
            c.require(row['clock']['source']==c.artifact(root/'responses'/f'{index+1:08d}.json') and
                row['forensic']==c.artifact(root/'forensic'/f'{index:08d}.json') and
                row['inference_journal']==c.artifact(root/'inference'/f'{index:08d}.json'), 'Replay checks account for every service response in order')
        checks+=segment['checks']
    c.require(checks==result['checks'], 'All combined replay prefixes are exactly partitioned across clean actual services')
    return dict(status='passed',segments=len(result['segments']),replays=len(checks))

def audit_epoch(root,plan,coord,epoch,*,previous=None,boundary=lambda:None,runtime_sources=None):
    """Check the new durable tail; preserve unfinished whole-game/replay obligations."""
    from . import data
    c.require(runtime_sources is not None, 'Owning audit worker supplies its once-only corrected startup receipt')
    sources=runtime_sources
    config=c.read(root/'config.json');meta=coord.meta_snapshot()
    c.require(meta['provenance']==config and config['require_semantic_seal'] is True and
        meta['provenance_sha256']==c.digest(config), 'Immutable cell provenance and mandatory transactional semantic seal')
    if isinstance(coord,SavedCoordinator):authority=coord.value['decisions']
    else:
        with coord._db() as db:
            authority=[json.loads(body) for body, in db.execute('SELECT body FROM decisions ORDER BY rowid')]
    c.require(all(d['status']=='COMMITTED' for d in authority), 'No unknown, active or failed decision can enter a clean capsule')
    current=[d for d in authority if d['epoch']==epoch]
    partition=verify_cell_partition(root,config,authority,epoch)
    if isinstance(coord,SavedCoordinator):leases=coord.value['leases']
    else:
        with coord._db() as db:
            leases=[dict(game_id=g,lane=l,epoch=e,body=json.loads(body)) for g,l,e,body in db.execute('SELECT game_id,lane,epoch,body FROM leases')]
    expected_lease_ids={s['game_id'] for s in config['specs'][:4]}|{d['game_id'] for d in authority}|{coord.lane_snapshot(i)['game_id'] for i in range(4)}
    c.require({x['game_id'] for x in leases}==expected_lease_ids and len(leases)==len(expected_lease_ids), 'Every leased game has an exact accounted place')
    for lease in leases:
        expected=next((s for s in config['specs'] if s['game_id']==lease['game_id']),None)
        c.require(expected is not None and lease['body']==dict(spec=expected,plan=config['plan'],cell_id=config['cell_id']) and
            int(lease['lane'])==config['specs'].index(expected)%4 and type(lease['epoch']) is int and 0<=lease['epoch']<=epoch,
            'Exact frozen game/seat lease provenance')
    folder=root/f'epoch_{epoch:04d}';execution=c.read(folder/'execution.json')
    cp=coord.read_checkpoint(coord.meta_snapshot()['checkpoint_id'])
    c.require(cp['body']['lanes']==[coord.lane_snapshot(lane) for lane in range(4)], 'Current authority exactly equals paused checkpoint lanes')
    c.require(execution['status']=='paused' and execution['all_actual_exits'] is True and
        cp['body']['epoch']==epoch and c.read_artifact(execution['checkpoint'])==cp, 'Closed exact epoch before independent audit')
    moves=[];archive=[] if previous is None else list(previous['archive']);prior=[] if previous is None else previous['move_ids']
    c.require({x['token_id'] for x in prior}=={d['token_id'] for d in authority if d['epoch']<epoch},
        'Exact previously sealed decision inventory, no omitted predecessor')
    c.require(not (folder/'failure.json').exists(), 'Failed epoch cannot pass')
    for lane in range(4):
        boundary();lane_dir=folder/f'lane_{lane}';result=c.read(lane_dir/'result.json')
        c.require(result['status']=='drained' and result['epoch']==epoch and result['lane']==lane and absent(result['identity']), 'Exact exited lane')
        proof=c.read(lane_dir/'outer_cleanup.json');verify_cleanup(proof)
        service=lane_dir/'service';ready=c.read(service/'ready.json');service_cleanup=c.read(service/'actual_exit.json')
        c.require(result['cleanup']==service_cleanup and ready['backend']=='r0_capture' and ready['status']=='ready' and
            len(ready['native'])==1 and c.read(service/'runtime_sources.json')==dict(identity=ready['identity'],sources=sources) and
            c.read(lane_dir/'runtime_sources.json')==dict(identity=result['identity'],sources=sources), 'Actual corrected worker/service chain')
        verify_observations(dict(service_cleanup,identity=ready['identity']))
        c.require(set((x['pid'],x['created']) for x in [ready['identity'],*ready['native']]).issubset(
            {(x['pid'],x['created']) for x in service_cleanup['identities']}) and
            service_cleanup['all_job_members_accounted'] is True and service_cleanup['job_accounting']['active']==0 and
            service_cleanup['job_accounting']['total']==len(service_cleanup['identities']) and
            all(type(code) is int and code==0 for code in service_cleanup['exit_codes']) and
            all(absent(x) for x in service_cleanup['identities']), 'Exact native/service closure and kernel accounting')
        c.require(c.read(service/'teacher_identity.json')['teacher']==plan['teacher'] and
            c.read(service/'actual_runtime_qualification.json')['status']=='passed' and
            c.read(service/'runtime_final.json')==dict(status='passed',model_id=c.TEACHER,weights_sha256=c.WEIGHTS,
                all_modules_eval=True,optimizer_created=False,model_updates=0), 'Actual promoted model, runtime qualification and final unchanged weights')
        saved=next(x for x in cp['body']['lanes'] if x['lane']==lane)
        c.require(saved['checkpoint']==result['checkpoint'] and saved['cleanup']==dict(sha256=c.digest(proof),receipt=proof), 'Exact coordinator checkpoint/cleanup')
        start=c.read(lane_dir/'start.json');specs=config['specs'][lane::4];spec_index={s['game_id']:i for i,s in enumerate(specs)}
        if epoch==0:
            spec=specs[0]
            expected=dict(lane=lane,epoch=0,game_id=spec['game_id'],next_ply=0,state=data.initial_snapshot(spec),
                state_sha256=c.digest(data.initial_snapshot(spec)),lease=dict(spec=spec,plan=config['plan'],cell_id=config['cell_id']),
                terminal=False,status='READY',active_token=None,checkpoint=None,cleanup=None)
            expected['head']=c.digest(dict(initial=deepcopy(expected),provenance_sha256=meta['provenance_sha256']))
        else:
            prior_cp=coord.read_checkpoint(coord.read_checkpoint_seal(epoch-1)['checkpoint_id'])
            expected=deepcopy(next(x for x in prior_cp['body']['lanes'] if x['lane']==lane))
            expected.update(epoch=epoch,status='READY',checkpoint=None,cleanup=None)
        c.require(start==expected, 'Exact original/prior checkpoint starting cursor and state')
        ordered=[d for d in current if d['lane']==lane]
        c.require(result['records']==[d['transition']['receipt']['source'] for d in ordered],
            'Exhaustive ordered authoritative epoch decisions, not a self-selected records list')
        for name,offset in (('responses',1),('forensic',0),('inference',0)):
            directory=service/name
            actual=[] if not directory.exists() else sorted(p.name for p in directory.iterdir())
            c.require(actual==[f'{i+offset:08d}.json' for i in range(len(ordered))], 'Exact service '+name+' partition; no extra/omitted response')
        actual=[] if not (lane_dir/'dispatches').exists() else sorted(p.name for p in (lane_dir/'dispatches').iterdir())
        c.require(actual==sorted(d['token_id']+'.json' for d in ordered), 'Every dispatch has exactly one accepted disposition')
        def advance_game(game_id):
            nonlocal expected
            if game_id==expected['game_id']:return
            index=spec_index[expected['game_id']]+1
            c.require(expected['terminal'] is True and index<len(specs) and specs[index]['game_id']==game_id,
                'Only the next scheduled game may follow an official terminal')
            spec=specs[index];state=data.initial_snapshot(spec);lease=dict(spec=spec,plan=config['plan'],cell_id=config['cell_id'])
            head=c.digest(dict(previous=expected['head'],game_id=game_id,state_sha256=c.digest(state),lease=lease))
            expected.update(game_id=game_id,state=state,state_sha256=c.digest(state),next_ply=0,lease=lease,terminal=False,head=head)
        for d,item in zip(ordered,result['records'],strict=True):
            boundary();row=c.read_artifact(item,boundary);data.validate_row(row,row['spec'],row['before'],row['ply'])
            advance_game(d['game_id']);spec=specs[spec_index[d['game_id']]]
            c.require(row['spec']==spec and row['teacher']==plan['teacher'] and row['lane']==lane and
                row['before']==expected['state'] and row['ply']==expected['next_ply'] and expected['terminal'] is False,
                'Scheduled exact ordered state, teacher, lane and next ply')
            active=deepcopy(d);active.update(status='ACTIVE',response=None,transition=None)
            c.require(row['dispatch']==active, 'Every original dispatch field matches coordinator authority')
            c.require(c.read(lane_dir/'dispatches'/f'{d["token_id"]}.json')==dict(token=active,before=row['before']), 'Durable original dispatch publication')
            placement=c.read_artifact(row['forensic'])['placement']
            c.require(placement['service']==ready['identity'] and placement['service_cpus']==[plan['cpus'][lane]] and
                placement['native']==[dict(identity=item,cpus=[plan['cpus'][lane]]) for item in ready['native']],
                'Actual service/native remained on the frozen physical lane')
            c.require(d['status']=='COMMITTED' and d['response']['receipt']==row['clock'] and
                d['transition']['receipt']['source']==item and d['transition']['receipt']['after_sha256']==c.digest(row['after']), 'Saved move equals authoritative committed decision')
            transition=dict(token_id=d['token_id'],before_sha256=c.digest(row['before']),after_sha256=c.digest(row['after']),
                response_sha256=c.digest(row['result']),next_ply=row['ply']+1,source=item)
            c.require(d['response']==dict(sha256=c.digest(row['clock']),receipt=row['clock'],response_sha256=c.digest(row['result'])) and
                d['transition']==dict(sha256=c.digest(transition),receipt=transition,terminal=row['after']['state']['terminal']),
                'Exact independently reconstructed response/transition commitments')
            expected.update(state=row['after'],state_sha256=c.digest(row['after']),next_ply=row['ply']+1,
                terminal=row['after']['state']['terminal'],head=c.digest(dict(previous=expected['head'],token_id=d['token_id'],
                    response_sha256=c.digest(row['clock']),transition=d['transition'])))
            moves.append(dict(game_id=row['game_id'],ply=row['ply'],token_id=d['token_id'],source=item))
            archive.append(item)
        advance_game(saved['game_id'])
        for key in ('lane','epoch','game_id','next_ply','state','state_sha256','lease','terminal','head'):
            c.require(expected[key]==saved[key], 'Reconstructed final checkpoint '+key)
    c.require(len({(x['game_id'],x['ply']) for x in prior+moves})==len(prior+moves) and
        {x['token_id'] for x in moves}=={d['token_id'] for d in current}, 'No omitted or duplicated accepted move')
    coord.verify_log()
    # New epoch closure is exhaustive. Prior game moves remain bound by previous archive manifests.
    for path in sorted(folder.rglob('*')):
        boundary()
        if path.is_file():archive.append(c.artifact(path))
    archive.append(c.artifact(root/'config.json'))
    archive.append(c.artifact(root/'coordinator_ready.json'))
    prior_paths=set() if previous is None else {x['path'] for x in previous['archive']}
    for spec in config['specs']:
        path=root/'games'/spec['game_id']/'game.json'
        if path.exists():
            item=c.artifact(path);archive.append(item)
            if item['path'] not in prior_paths:data.load_game(item,spec,boundary=boundary)
    for index in range(epoch):
        capsule_item=c.artifact(root/f'epoch_{index:04d}'/'capsule.json');archive.append(capsule_item)
        capsule=c.read_artifact(capsule_item)
        archive += [capsule['audit'],capsule['audit_actual_exit'],c.artifact(root/f'handoff_{index+1:04d}.json')]
        observed=c.read_artifact(capsule['audit_actual_exit'])
        archive += [observed['request'],observed['result']]
    archive={item['path']:item for item in archive}
    return dict(status='passed_saved_epoch',epoch=epoch,move_ids=prior+moves,new_moves=moves,archive=list(archive.values()),
        corrected_sources=sources,checkpoint=c.artifact(folder/'checkpoint.json'),
        source_partition=partition,
        pending_obligations='Natural game endings and selected exact model replays remain mandatory before cell acceptance',
        scientific_acceptance=False)
