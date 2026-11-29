"""Saved-only authority, complete move coverage, service and native ownership audit."""
from copy import deepcopy
from pathlib import Path
import json,os
from . import common as c,schedule,verifier,service_audit
from tools.splendorust_future_pause_20261122.service import absent
from tools.splendorust_collection4096_resume_20261118_v2.ownership import verify_observations


def move_item(d):
    c.require(d['status'] in ('COMMITTED','COMMITTED_FORFEIT'),'Every decision has exactly one accepted disposition')
    return d['transition']['receipt']['source'] if d['status']=='COMMITTED' else d['transition']['outcome']['move']


def verify_cleanup(proof,result,coord,epoch,lane):
    c.require(proof['status'] in ('passed','passed_expected_deadline_retirement') and
        proof['actual_exit_confirmed'] is True and proof['all_identities_absent'] is True and
        proof['cleanup_errors']==[] and proof['actual_job_empty'] is True and proof['all_job_members_accounted'] is True,
        'Complete actual retained-Job closure')
    c.require(proof['worker_identity']==result['identity'] and len(proof['identities'])==len(proof['exit_codes']) and
        proof['identities'] and len(proof['identities'])==proof['job_accounting']['total'] and
        proof['job_accounting']['active']==0 and all(type(x) is int for x in proof['exit_codes']) and
        all(absent(x) for x in proof['identities']),'Every exact owned exit and complete accounting')
    verify_observations(dict(proof,identity=result['identity']))
    if proof['status']=='passed':
        c.require(all(x==0 for x in proof['exit_codes']) and proof['clean_exit_claimed'] is True,'All actual normal exits0')
        return
    from .control import retirement_proof
    class RecordedCustody:
        def empty_proof(self,*,forced):
            c.require(forced is True,'Expected terminal timeout only');return deepcopy(proof)
    expected=retirement_proof(RecordedCustody(),result,coord,lane,epoch)
    c.require(expected==proof,'Exact independent deadline retirement proof; unrelated nonzero is never accepted')


def audit_epoch(root,plan,coord,epoch,*,previous=None,boundary=lambda:None,runtime_sources=None):
    c.require(runtime_sources==plan['corrected_source_receipt'],'Actual once-only corrected auditor startup')
    config=c.read(root/'config.json');meta=coord.meta_snapshot()
    c.require(isinstance(coord,SavedCoordinator) and meta['phase']=='PAUSED' and meta['epoch']==epoch and
        meta['provenance']==config and meta['provenance_sha256']==c.digest(config) and config['require_semantic_seal'] is True,
        'Immutable independently owned closed authority snapshot')
    authority=coord.value['decisions'];partition=verify_cell_partition(root,config,authority,epoch)
    c.require(all(d['status'] in ('COMMITTED','COMMITTED_FORFEIT') for d in authority),'No active, unknown or failed decision in a passed audit')
    current=[d for d in authority if d['epoch']==epoch];prior=[] if previous is None else previous['move_ids']
    c.require({x['token_id'] for x in prior}=={d['token_id'] for d in authority if d['epoch']<epoch},'Every prior decision must be independently sealed')
    folder=root/f'epoch_{epoch:04d}';execution=c.read(folder/'execution.json');cp=coord.read_checkpoint(meta['checkpoint_id'])
    c.require(cp['body']['lanes']==[coord.lane_snapshot(i) for i in range(4)] and
        execution['status']=='paused' and execution['all_actual_exits'] is True and cp==c.read_bound(execution['checkpoint']),
        'Actual closed epoch and exact current checkpoint')
    expected_lease_ids={s['game_id'] for s in config['specs'][:4]}|{d['game_id'] for d in authority}|{coord.lane_snapshot(i)['game_id'] for i in range(4)}
    leases=coord.value['leases']
    c.require({x['game_id'] for x in leases}==expected_lease_ids and len(leases)==len(expected_lease_ids),'All game leases accounted exactly once')
    for lease in leases:
        spec=next((s for s in config['specs'] if s['game_id']==lease['game_id']),None)
        c.require(spec is not None and lease['body']==dict(spec=spec,plan=config['plan'],cell_id=config['cell_id']) and
            int(lease['lane'])==config['specs'].index(spec)%4 and type(lease['epoch']) is int and 0<=lease['epoch']<=epoch,
            'Exact frozen game/seat lease provenance')
    moves=[];services=[]
    c.require(not (folder/'failure.json').exists(),'Failed epoch preserved, never admitted')
    for lane in range(4):
        boundary();base=folder/f'lane_{lane}';result=c.read(base/'result.json');saved=coord.lane_snapshot(lane)
        c.require(result['status']=='drained' and result['epoch']==epoch and result['lane']==lane and absent(result['identity']) and
            c.read(base/'runtime_sources.json')==dict(identity=result['identity'],sources=runtime_sources),'Actual corrected exited lane')
        proof=c.read(base/'outer_cleanup.json');verify_cleanup(proof,result,coord,epoch,lane)
        c.require(saved['checkpoint']==result['checkpoint'] and saved['cleanup']==dict(sha256=c.digest(proof),receipt=proof),
            'Exact authority checkpoint and actual-exit binding')
        services+=service_audit.verify_services(result['services'],plan,boundary)
        own={(x['pid'],x['created']) for x in proof['identities']}
        service_sources=[]
        for ordinal,service_item in enumerate(result['services']):
            c.require(c.resolve(service_item)==base/'live/services'/f'life_{ordinal:04d}'/'actual_exit.json',
                'Exact ordered service lifetime path belongs to this lane and epoch')
            service=c.read_bound(service_item,boundary)
            c.require({(x['pid'],x['created']) for x in [service['identity'],*service['owned_identities']]}.issubset(own),
                'Every scientific service/native belongs to the retained lane Job')
            c.require(service['model_affinity']==[plan['cpus'][lane]],'Frozen physical model core')
            for link_item in service['requests'][1:]:service_sources.append(c.read_bound(link_item,boundary)['source'])
        start=c.read(base/'start.json');specs=config['specs'][lane::4];indices={s['game_id']:i for i,s in enumerate(specs)}
        if epoch==0:
            spec=specs[0];initial=schedule.initial(spec)
            expected=dict(lane=lane,epoch=0,game_id=spec['game_id'],next_ply=0,state=initial,state_sha256=c.digest(initial),
                lease=dict(spec=spec,plan=config['plan'],cell_id=config['cell_id']),terminal=False,status='READY',active_token=None,checkpoint=None,cleanup=None)
            expected['head']=c.digest(dict(initial=deepcopy(expected),provenance_sha256=meta['provenance_sha256']))
        else:
            prior_cp=coord.read_checkpoint(coord.read_checkpoint_seal(epoch-1)['checkpoint_id'])
            expected=deepcopy(next(x for x in prior_cp['body']['lanes'] if x['lane']==lane));expected.update(epoch=epoch,status='READY',checkpoint=None,cleanup=None)
        c.require(start==expected,'Exact prior independently sealed cursor or original initial cursor')
        ordered=[d for d in current if d['lane']==lane]
        c.require(result['records']==[move_item(d) for d in ordered],'Every authoritative epoch decision, without selection')
        dispatches=base/'dispatches';names=[] if not dispatches.exists() else sorted(p.name for p in dispatches.iterdir())
        c.require(names==sorted(d['token_id']+'.json' for d in ordered),'Every dispatch has one saved disposition')
        consumed=[]
        def advance(game_id):
            nonlocal expected
            if game_id==expected['game_id']:return
            index=indices[expected['game_id']]+1
            c.require(expected['terminal'] is True and index<len(specs) and specs[index]['game_id']==game_id,'Only next frozen game follows terminal')
            spec=specs[index];state=schedule.initial(spec);lease=dict(spec=spec,plan=config['plan'],cell_id=config['cell_id'])
            head=c.digest(dict(previous=expected['head'],game_id=game_id,state_sha256=c.digest(state),lease=lease))
            expected.update(game_id=game_id,state=state,state_sha256=c.digest(state),next_ply=0,lease=lease,terminal=False,head=head)
        for d,item in zip(ordered,result['records'],strict=True):
            boundary();advance(d['game_id']);spec=specs[indices[d['game_id']]]
            c.require(expected['terminal'] is False,'No subsequent move in finished game')
            checked=verifier.verify_move(item,plan,spec,expected['state'],expected['next_ply'],boundary);row=c.read_bound(item,boundary)
            active=deepcopy(d);active.update(status='ACTIVE',response=None,transition=None)
            c.require(row['dispatch']==active and c.read(base/'dispatches'/f'{d["token_id"]}.json')==dict(token=active,before=row['before']),
                'Every original dispatch field binds actual authority and durable original publication')
            clock=verifier.read_decision_source(row['source']);consumed.append(row['source'])
            if d['status']=='COMMITTED':
                c.require(checked['status']=='accepted','Accepted authority requires timely actual action')
                response=dict(token_id=d['token_id'],status='ok',accepted=True,source=row['source'],response_sha256=c.digest(clock['result']),
                    received_monotonic=clock['received_perf_counter_ns']/1e9,received_utc=clock['received_utc'])
                transition=dict(token_id=d['token_id'],before_sha256=c.digest(row['before']),after_sha256=c.digest(row['after']),
                    response_sha256=c.digest(clock['result']),next_ply=row['ply']+1,source=item)
                c.require(d['response']==dict(sha256=c.digest(response),receipt=response,response_sha256=c.digest(clock['result'])) and
                    d['transition']==dict(sha256=c.digest(transition),receipt=transition,terminal=row['after']['state']['terminal']),
                    'Independently reconstructed exact response and transition commitments')
                expected.update(state=row['after'],state_sha256=c.digest(row['after']),next_ply=row['ply']+1,terminal=row['after']['state']['terminal'],
                    head=c.digest(dict(previous=expected['head'],token_id=d['token_id'],response_sha256=c.digest(response),transition=d['transition'])))
            else:
                c.require(checked['status']=='forfeit' and d['response'] is None,'Only proved real deadline loss')
                receipt=d['transition']['receipt'];outcome=d['transition']['outcome']
                allowance=119. if row['failure']=='internal_119_second_guard' else 120.
                c.require(receipt['source']==row['source'] and receipt['token_id']==d['token_id'] and receipt['accepted'] is False and
                    receipt['status']=='timeout' and receipt['deadline_proved'] is True and
                    receipt['kind']==('internal_deadline' if allowance==119. else 'external_deadline') and
                    d['dispatch_utc']+allowance<=receipt['observed_utc']<cp['body']['paused_clock']['utc'] and
                    d['dispatch_monotonic']+allowance<=receipt['observed_monotonic']<cp['body']['paused_clock']['monotonic'] and
                    outcome==dict(reason='timeout_forfeit',no_retry=True,winner=1-row['actor'],move=item,classification=row['failure']) and
                    d['transition']['sha256']==c.digest(dict(receipt=receipt,outcome=outcome)),
                    'Original full deadline and exact terminal forfeit, never a retry or technical error')
                expected.update(next_ply=row['ply']+1,terminal=True,head=c.digest(dict(previous=expected['head'],token_id=d['token_id'],forfeit=d['transition'])))
            moves.append(dict(game_id=row['spec']['game_id'],ply=row['ply'],token_id=d['token_id'],source=item))
        c.require(consumed==service_sources,'Every actual service decision consumed once, no extra or omitted model call')
        advance(saved['game_id'])
        for key in ('lane','epoch','game_id','next_ply','state','state_sha256','lease','terminal','head'):
            c.require(expected[key]==saved[key],'Independently reconstructed final checkpoint '+key)
    c.require(len({(x['game_id'],x['ply']) for x in prior+moves})==len(prior+moves) and
        {x['token_id'] for x in moves}=={d['token_id'] for d in current},'Every original move accounted once')
    coord.verify_log()
    archive=[] if previous is None else list(previous['archive'])
    for path in sorted(folder.rglob('*')):
        boundary()
        if path.is_file():c.safe_path(path);archive.append(c.artifact(path))
    archive += [m['source'] for m in moves]+[c.artifact(root/'config.json')]
    for spec in config['specs']:
        ending=root/'games'/spec['game_id']/'game.json'
        if ending.exists():verifier.verify_game(c.artifact(ending),plan,boundary);archive.append(c.artifact(ending))
    archive={x['path']:x for x in archive}
    return dict(status='passed_saved_epoch',cell_id=config['cell_id'],plan=config['plan'],epoch=epoch,move_ids=prior+moves,
        new_moves=moves,archive=list(archive.values()),checkpoint=c.artifact(folder/'checkpoint.json'),corrected_sources=runtime_sources,
        service_proofs=services,source_partition=partition,scientific_acceptance=False,
        pending_obligations='Exact selected whole-game replays and block/global statistical acceptance remain mandatory')
class SavedCoordinator:
    """Immutable authority snapshot consumed by a cacheable closed-epoch audit."""
    def __init__(self,item):
        self.item=item;self.value=c.read_bound(item)
        c.require(self.value['schema']=='cycle2_live_closed_coordinator_v1', 'Closed coordinator snapshot schema')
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
        value=dict(schema='cycle2_live_closed_coordinator_v1',meta=meta,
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
    allowed_files={'config.json','ready.json','coordinator.sqlite','coordinator.sqlite-wal','coordinator.sqlite-shm'}
    allowed_files|={f'handoff_{i:04d}.json' for i in range(1,epoch+1)}
    allowed_dirs={'games',*(f'epoch_{i:04d}' for i in range(epoch+1))}
    for path in root.iterdir():
        c.safe_path(path)
        c.require(path.name in (allowed_dirs if path.is_dir() else allowed_files), 'Unclassified cell-root evidence: '+path.name)
    expected_moves={move_item(d)['path'] for d in authority}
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
