"""Independent new-epoch custody/transition audit for the future runner only.

Reuses only caller-authenticated prior inventories/checkpoints. It neither
replays a failed decision nor establishes scientific model-replay correctness.
Every new epoch artifact is archived once after the services have exited.
"""
from copy import deepcopy
from pathlib import Path
import time
from . import receipts as r
from .support import ROOT, digest
from .service import absent
from tools.splendorust_collection4096_resume_20261118_v2 import ownership


def need(value, message):
    if not value: raise ValueError('EPOCH_AUDIT: '+message)


def _initial_lane(plan, meta, lane):
    state=plan['science']['initials'][lane]
    row=dict(lane=lane,epoch=0,game_id=f'fixture_game_{lane}',next_ply=0,
        state=state,state_sha256=digest(state),lease=dict(run_id=plan['scope']['run_id'],lane=lane,ordinal=lane),
        terminal=False,status='READY',active_token=None,checkpoint=None,cleanup=None)
    row['head']=digest(dict(initial=row,provenance_sha256=meta['provenance_sha256']))
    return row


def _active_form(decision):
    result=deepcopy(decision);result.update(status='ACTIVE',response=None,transition=None)
    return result


def audit_epoch(root,plan,coord,epoch,previous_ids,previous_checkpoint=None):
    from tools.future_training_rules_20261021 import verify_runtime_sources,decode_training_snapshot,check_training_transition
    from tools.external_strength_screen_20261018 import rules
    guard=verify_runtime_sources()  # Required at each independent auditor entry.
    root=Path(root).absolute();folder=root/f'epoch_{epoch:04d}'
    need(root.is_relative_to(ROOT.absolute()),'Separate run remains inside artifact root')
    need(plan['science']['qualification_only'] is True and plan['science']['scientific_games']==0 and
         plan['science']['training_targets']==0,'This audit qualifies infrastructure only')
    need(set(previous_ids)=={'games','decisions','replays'},'Exact prior ID inventories')
    r.inventory_from_ids(**previous_ids)
    snap=coord.snapshot();meta=snap['meta'];log=coord.verify_log()
    need(meta['phase']=='PAUSED' and meta['epoch']==epoch,'Fully drained current epoch only')
    need(meta['model_deadline_utc']==plan['scope']['model_deadline_utc'] and
         meta['total_deadline_utc']==plan['scope']['total_deadline_utc'],'Original global cutoffs')
    def boundary():need(time.time()<meta['total_deadline_utc'],'Original total verification deadline')
    boundary()
    need(not (folder/'failure.json').exists(),'An epoch failure cannot become successful sealing')
    cp=coord.read_checkpoint(meta['checkpoint_id'])
    need(cp['checkpoint_sha256']==digest(cp['body']) and cp['body']['epoch']==epoch and
         cp['body']['lanes']==[snap['lanes'][k] for k in sorted(snap['lanes'])],
         'Authoritative paused checkpoint equals current lanes')
    if epoch==0:
        need(previous_checkpoint is None and all(not v for v in previous_ids.values()),'Genesis has no prior evidence')
    else:
        need(previous_checkpoint is not None and previous_checkpoint['body']['epoch']==epoch-1 and
             coord.read_checkpoint(previous_checkpoint['checkpoint_id'])==previous_checkpoint,
             'Prior checkpoint is the exact retained coordinator checkpoint')
    opened={};new_decisions=[];new_replays=[];new_games=[];lane_snapshots={};forfeits=[]
    def rel(path):
        value=Path(path).absolute();need(value.is_relative_to(root),'New evidence remains in this run')
        return value.relative_to(ROOT).as_posix()
    def item(path):
        boundary()
        value=r.artifact(ROOT,rel(path))
        boundary()
        if Path(path).absolute().is_relative_to(folder):opened[value['path']]=value
        return value
    def read_item(descriptor):
        boundary()
        need((ROOT/descriptor['path']).absolute().is_relative_to(root),'No foreign run artifact')
        r.verify_artifact(ROOT,descriptor)
        if (ROOT/descriptor['path']).absolute().is_relative_to(folder):opened[descriptor['path']]=descriptor
        value=r._read(ROOT,descriptor);boundary();return value
    def read_path(path):return read_item(item(path))
    need(read_path(folder/'checkpoint.json')==cp,'Published checkpoint equals coordinator authority')
    owner=read_path(folder/'owner.json')
    need(owner['epoch']==epoch and read_item(owner['plan'])==plan,'Exact epoch owner plan')
    execution=read_path(folder/'execution.json')
    need(execution['status']=='paused' and execution['epoch']==epoch and execution['all_actual_exits'] is True and
         execution['original_deadlines_unchanged'] is True and execution['checkpoint']==item(folder/'checkpoint.json'),
         'Actual completed epoch lifecycle receipt')
    for lane in range(len(plan['science']['initials'])):
        lane_dir=folder/f'lane_{lane}';service=lane_dir/'service'
        need(not (lane_dir/'failure.json').exists(),'A lane failure cannot become successful sealing')
        result=read_path(lane_dir/'result.json');start=read_path(lane_dir/'start.json')
        need(result['status']=='drained' and result['lane']==lane and result['epoch']==epoch and absent(result['identity']),
             'Exact drained lane identity actually absent')
        if epoch==0:expected_start=_initial_lane(plan,meta,lane)
        else:
            expected_start=deepcopy(next(v for v in previous_checkpoint['body']['lanes'] if v['lane']==lane))
            expected_start.update(epoch=epoch,status='READY',checkpoint=None,cleanup=None)
        need(start==expected_start,'Starting state, cursor, lease and hash head bind original/prior checkpoint')
        runtime=read_path(lane_dir/'runtime_sources.json')
        ready=read_path(service/'ready.json');service_sources=read_path(service/'runtime_sources.json')
        need(runtime==dict(identity=result['identity'],sources=guard),'Corrected lane runtime source guard')
        need(ready['status']=='ready' and ready['backend']==plan['science']['backend'] and
             service_sources==dict(identity=ready['identity'],sources=guard),'Exact service readiness and corrected sources')
        need(len(ready['native'])==(1 if ready['backend']=='ef8a512' else 0),'Exact native process count for declared backend')
        need(not (service/'original_cutoff.json').exists(),'A study cutoff is not a completed move allowance')
        if ready['backend']=='ef8a512':
            profile=[x for x in plan['scope']['models'] if x['path'].endswith('/model_profile.json')]
            need(len(profile)==1 and read_path(service/'profile.json')==read_item(profile[0]),'Exact declared EF8A profile')
        cleanup=read_path(service/'actual_exit.json')
        need(cleanup==result['cleanup'],'Lane result binds actual service exit receipt')
        expected_owned=[ready['identity'],*ready['native']]
        observed=cleanup['identities']
        ownership.verify_observations(dict(cleanup,identity=ready['identity']))
        need({(x['pid'],x['created']) for x in expected_owned}.issubset({(x['pid'],x['created']) for x in observed}) and
             cleanup['observed_owned_identities']==observed and cleanup['actual_job_empty'] is True and
             cleanup['all_job_members_accounted'] is True and cleanup['job_accounting']['active']==0 and
             cleanup['job_accounting']['total']==len(observed) and cleanup['actual_exit_confirmed'] is True and
             cleanup['all_identities_absent'] is True and cleanup['cleanup_errors']==[] and
             len(cleanup['exit_codes'])==len(observed) and all(type(x) is int for x in cleanup['exit_codes']) and
             all(absent(x) for x in observed), 'Every retained Job member has an authenticated actual exit')
        lane_end=snap['lanes'][str(lane)]
        outer=read_path(lane_dir/'outer_cleanup.json');accounting=outer['outer_job_accounting']
        need(outer['outer_job_empty_before_close'] is True and outer['worker_identity']==result['identity'] and
             set(accounting)=={'total','active','terminated'} and accounting['active']==0 and accounting['total']==len(observed)+1 and
             all(type(value) is int and value>=0 for value in accounting.values()) and accounting['terminated']<=accounting['total'],
             'Outer lane Job is empty with exactly the worker and complete service membership')
        expected_cleanup=dict(cleanup,identities=[*observed,result['identity']],exit_codes=[*cleanup['exit_codes'],0],
            outer_job_empty_before_close=True,outer_job_accounting=accounting,worker_identity=result['identity'])
        need(outer==expected_cleanup,'Saved outer cleanup is the exact aggregate lifecycle proof')
        need(lane_end['cleanup']==dict(sha256=digest(expected_cleanup),receipt=expected_cleanup),
             'Authoritative coordinator binds observed worker/service cleanup')
        need(result['checkpoint']==lane_end['checkpoint'] and
             result['checkpoint']['sha256']==digest(result['checkpoint']['body']) and
             result['checkpoint']['body']['custody']==result['custody'],'Exact authoritative lane checkpoint/custody')
        custody=read_item(result['custody'])
        need(custody==dict(identity=result['identity'],start=item(lane_dir/'start.json'),records=result['records'],head=lane_end['head']),
             'Durable lane custody binds complete ordered records')
        state=start['state'];ply=start['next_ply'];head=start['head'];terminal=start['terminal']
        paths={k:[] for k in ('transitions','dispatches','responses','forfeits')};lane_forfeits=[]
        need(len({x['path'] for x in result['records']})==len(result['records']),'No duplicate recorded decision artifact')
        for ordinal,record in enumerate(result['records'],1):
            need(not terminal,'No dispatch after terminal state or deadline forfeit')
            data=read_item(record);dispatch=read_item(data['dispatch']);token=dispatch['token']
            authoritative=coord.decision_snapshot(token['token_id'])
            need(authoritative['status'] in ('COMMITTED','COMMITTED_FORFEIT') and _active_form(authoritative)==token,
                 'Saved dispatch is exactly the original coordinator-issued token')
            need(dispatch==dict(token=token,before=state) and token['lane']==lane and token['epoch']==epoch and
                 token['game_id']==start['game_id'] and token['ply']==ply and token['owner']==result['identity'] and
                 token['before_sha256']==digest(state) and token['provenance_sha256']==meta['provenance_sha256'] and
                 token['model_deadline_utc']==meta['model_deadline_utc'] and token['total_deadline_utc']==meta['total_deadline_utc'] and
                 token['decision_seconds']==meta['decision_seconds'] and token['internal_seconds']==meta['internal_seconds'],
                 'Exact owner, state, lease, player route and original time limits')
            need(data['dispatch']==item(lane_dir/'dispatches'/f'p{ply:04d}.json'),'Canonical dispatch pathname')
            paths['dispatches'].append(data['dispatch']['path'])
            if data.get('kind')=='forfeit':
                need(authoritative['status']=='COMMITTED_FORFEIT' and data['token']==token and
                     authoritative['response'] is None,'A forfeited move is never accepted or replayed')
                receipt=data['receipt'];outcome=data['outcome'];deadline=read_item(receipt['source'])
                need(authoritative['transition']==dict(receipt=receipt,outcome=outcome,sha256=digest(dict(receipt=receipt,outcome=outcome))),
                     'Exact durable coordinator forfeit disposition')
                kind=receipt['kind'];need(kind in ('external_deadline','internal_deadline'),'Only classified original deadlines')
                seconds=token['decision_seconds'] if kind=='external_deadline' else token['internal_seconds']
                need(receipt['status']=='timeout' and receipt['accepted'] is False and
                     receipt['deadline_proved'] is True and receipt['token_id']==token['token_id'] and
                     deadline['token']==token and deadline['kind']==kind and deadline['no_retry'] is True and
                     receipt['observed_utc']==deadline['observed_utc'] and receipt['observed_monotonic']==deadline['observed_monotonic'] and
                     token['deadline_utc']>=token['dispatch_utc']+seconds and token['deadline_monotonic']>=token['dispatch_monotonic']+seconds and
                     receipt['observed_utc']>=token['dispatch_utc']+seconds and receipt['observed_monotonic']>=token['dispatch_monotonic']+seconds,
                     'Actual expired original clock, not a technical error or renewed allowance')
                deadline_name='deadline.json' if kind=='external_deadline' else 'internal_deadline.json'
                other_deadline='internal_deadline.json' if kind=='external_deadline' else 'deadline.json'
                need(not (service/other_deadline).exists(),'Only the one actual classified deadline is recorded')
                need(record==item(lane_dir/'forfeits'/f'p{ply:04d}.json') and receipt['source']==item(service/deadline_name),
                     'Canonical forfeit and preserved deadline evidence')
                paths['forfeits'].append(record['path'])
                if deadline.get('late_packet') is not None:
                    late=deadline.get('late_source');need(late is not None,'Late complete response retained separately')
                    packet=read_item(late)
                    need(late==item(service/'responses'/f'{ordinal:08d}.json') and packet['packet']==deadline['late_packet'] and
                         packet['packet']['token_id']==token['token_id'],'Unaccepted complete packet is preserved')
                    if kind=='external_deadline':
                        need(packet['received_monotonic']>token['deadline_monotonic'] or packet['received_utc']>token['deadline_utc'],
                             'External late packet exceeded at least one unchanged receipt clock')
                    else:
                        marker=packet['packet']
                        need(ready['backend']=='ef8a512' and marker.get('status')=='internal_deadline' and
                             marker.get('marker')=='VARIABILITY_INTERNAL_DEADLINE' and
                             isinstance(marker.get('detail'),str) and marker['detail'].startswith('VARIABILITY_INTERNAL_DEADLINE:') and
                             token['dispatch_monotonic']+seconds<=marker['observed_monotonic']<=packet['received_monotonic']<=deadline['observed_monotonic'] and
                             token['dispatch_utc']+seconds<=marker['observed_utc']<=packet['received_utc']<=deadline['observed_utc'],
                             'Exact native internal marker proves full original allowance, never generic EOF/error')
                    paths['responses'].append(late['path'])
                else:need(kind=='external_deadline' and deadline.get('late_source') is None,'Internal timeout requires its exact complete marker')
                need(outcome['reason']=='timeout_forfeit' and outcome['no_retry'] is True and
                     outcome['losing_seat']==state['state']['current_player'],'Durable timeout outcome charges the acting seat')
                head=digest(dict(previous=head,token_id=token['token_id'],forfeit=authoritative['transition']))
                terminal=True;lane_forfeits.append(token['token_id']);forfeits.append(token['token_id'])
            else:
                need(authoritative['status']=='COMMITTED','Accepted transition has committed disposition')
                clock=data['clock'];response=data['result'];packet=read_item(clock['source'])
                need(authoritative['response']==dict(sha256=digest(clock),receipt=clock,response_sha256=digest(response)),
                     'Exact coordinator accepted clock and complete-response digest')
                need(authoritative['transition']==dict(sha256=digest(dict(data['transition'],source=record)),
                     receipt=dict(data['transition'],source=record),terminal=data['after']['state']['terminal']),
                     'Exact coordinator committed transition and source')
                need(clock['status']=='ok' and clock['accepted'] is True and clock['token_id']==token['token_id'] and
                     token['dispatch_utc']<=clock['received_utc']<=token['deadline_utc'] and
                     token['dispatch_monotonic']<=clock['received_monotonic']<=token['deadline_monotonic'],
                     'Trusted complete response meets both original clocks')
                need(packet==dict(packet=dict(status='ok',token_id=token['token_id'],result=response),
                     received_monotonic=clock['received_monotonic'],received_utc=clock['received_utc']),
                     'Saved complete raw response exactly matches accepted bytes and receipt clock')
                need(record==item(lane_dir/'transitions'/f'p{ply:04d}.json') and
                     clock['source']==item(service/'responses'/f'{ordinal:08d}.json'),'Canonical transition/response paths')
                legal=rules.CorrectedEnv().legal_actions(decode_training_snapshot(state))
                need(response['before_sha256']==digest(state) and response['legal_sha256']==digest([rules.serialize_action(a) for a in legal]),
                     'Response belongs to exact before-state and corrected legal actions')
                check_training_transition(state,response['action'],data['after'])
                expected_transition=dict(token_id=token['token_id'],before_sha256=digest(state),after_sha256=digest(data['after']),
                    response_sha256=digest(response),next_ply=ply+1)
                need(data['transition']==expected_transition,'Independently reconstructed transition fields')
                state=data['after'];terminal=state['state']['terminal']
                head=digest(dict(previous=head,token_id=token['token_id'],response_sha256=digest(clock),transition=authoritative['transition']))
                paths['transitions'].append(record['path']);paths['responses'].append(clock['source']['path'])
                new_replays.append(token['token_id'])  # Transition checks, never model/game replay IDs.
            new_decisions.append(token['token_id']);ply+=1
        for key,expected in paths.items():
            directory=service/'responses' if key=='responses' else lane_dir/key
            actual=[]
            if directory.exists():
                for path in directory.iterdir():
                    need(path.is_file() and path.suffix=='.json','Only canonical complete decision records in '+key)
                    actual.append(rel(path));r.safe_path(ROOT,rel(path))
            need(len(expected)==len(set(expected)) and set(actual)==set(expected),'Every and only new '+key+' record is accounted for')
        if lane_forfeits:
            need(len(lane_forfeits)==1 and cleanup['status']=='passed_expected_deadline_retirement' and
                 cleanup['deadline_token_id']==lane_forfeits[0] and cleanup['clean_exit_claimed'] is False and
                 cleanup['forced_retirement'] is True,
                 'Explicit deadline retirement, never a claimed clean service exit')
            need(cleanup['deadline_receipt_sha256']==digest(coord.decision_snapshot(lane_forfeits[0])['transition']['receipt']),
                 'Exact original deadline evidence binds forced retirement')
        else:
            need(cleanup['status']=='passed' and cleanup['forced_retirement'] is False and cleanup['clean_exit_claimed'] is True and
                 all(type(code) is int and code==0 for code in cleanup['exit_codes']) and
                 not (service/'deadline.json').exists() and not (service/'internal_deadline.json').exists() and not (service/'failure.json').exists(),
                 'Clean zero-exit service without hidden timeout or technical failure')
        need(lane_end['state']==state and lane_end['state_sha256']==digest(state) and lane_end['next_ply']==ply and
             lane_end['head']==head and lane_end['terminal']==terminal and lane_end['active_token'] is None,
             'Complete independent state/head reconstruction equals paused coordinator')
        if terminal and not start['terminal']:new_games.append(start['game_id'])
        lane_snapshots[str(lane)]=dict(state_sha256=digest(state),next_ply=ply,head=head,terminal=terminal)
        for path in sorted(lane_dir.rglob('*')):
            r._not_link(path)
            if path.is_file():item(path)
    all_ids={key:previous_ids[key]+values for key,values in
             [('games',new_games),('decisions',new_decisions),('replays',[])]}
    r.inventory_from_ids(**all_ids)
    need(set(all_ids['decisions'])=={x['token_id'] for x in snap['decisions']} and
         all(x['status'] in ('COMMITTED','COMMITTED_FORFEIT') for x in snap['decisions']),
         'Every coordinator decision appears once in passed cumulative custody')
    need(coord.verify_log()==log and coord.snapshot()==snap,'Coordinator cannot change during saved audit')
    boundary()
    return dict(status='passed_qualification_epoch_audit',ordered_ids=all_ids,
        archive=[opened[k] for k in sorted(opened)],lane_snapshots=lane_snapshots,
        coordinator_log=log,forfeited_decisions=forfeits,forfeits_replayed=False,
        independently_checked_transitions=len(new_replays),scientific_replays_performed=0,
        corrected_runtime_sources=guard,scientific_acceptance=False,
        replay_scope='Independent corrected-rule transitions only; not scientific network/search replay')
