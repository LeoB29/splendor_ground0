"""Qualified checkpoint reuse and separately checked reboot tail; no startup archive replay."""
from . import common as c, continuity, checkpoint_reuse
_CACHE={}
LOOK_SHA='2817ed8cc35e4c3f83ed864dc5262b73e0f050b91c90fb354cd96f2c2c2cd963'

def bound(item,boundary=lambda:None):
    c.verify([item],boundary);return c.read(c.resolve(item))

def validate_partition(records,prefix_paths,completed_paths,inherited_paths):
    mapping={r['source']['path']:r for r in records}
    c.require(len(records)==len(mapping)==19110,'Exactly19110 exclusive newly audited service decisions')
    c.require(len(prefix_paths)==len(set(prefix_paths))==104 and len(completed_paths)==len(set(completed_paths))==19006,'Exact104 prefix and19006 completed decisions')
    c.require(not set(prefix_paths).intersection(completed_paths) and set(prefix_paths)|set(completed_paths)==set(mapping),'Exclusive complete tail source partition')
    c.require(len(inherited_paths)==len(set(inherited_paths)) and not set(inherited_paths).intersection(mapping),'Prior1200 sources remain disjoint')
    return mapping

def validate_gap(gaps,proposal,authorization):
    c.require(authorization['qualified_raw_tail_exception']==proposal['raw_tail_exception'],'Explicit approved narrow logging exception')
    c.require(len(gaps)==1,'Only one disclosed redundant-copy gap');gap=gaps[0]
    c.require((gap['lane'],gap['game_index'],gap['ply'],gap['request_id'])==(0,1542,45,'request-00004703'),'Exact qualified accepted-move exception')
    for key in ('full_original_packet_clock_valid','received_before_original_deadline','independent_ledger_valid','complete_result_valid','exact_full_prevalidation_forensic_valid'):
        c.require(gap[key] is True,'Logging exception retains independent evidence: '+key)
    c.require(gap['missing']==['transport/stdout.log final response line','transport/events.jsonl final clock line'] and gap['replacement_bytes_created'] is False and gap['scientific_response_recomputed'] is False and gap['clean_exit_claimed'] is False and 0<=gap['original_receipt_elapsed_seconds']<=120,'No manufactured bytes, recomputed model, late move or clean exit')
    return gap

def verify_original_evidence(plan,boundary=lambda:None,*,full_services=False):
    """Fast semantic reuse. Independent final acceptance performs full raw integrity once.

    Legacy full_services argument never repeats packet/forensic verification or
    changes the mandatory final physical integrity obligation.
    """
    predecessor,claim,proposal,authorization=continuity.validate_contract(plan)
    recovery=plan['recovery'];key=c.digest(recovery)
    if key in _CACHE:return _CACHE[key]
    inherited=checkpoint_reuse.load_verified(recovery['checkpoint_reuse'],boundary)
    receipt=bound(recovery['checkpoint_reuse'],boundary)
    c.require(receipt['original_plan']==recovery['original_plan'] and inherited['inherited_looks'][-1]['sha256']==LOOK_SHA and c.resolve(inherited['inherited_looks'][-1])==c.ORIGINAL_OUT/'looks/look0600.json','Exact externally observed verified1200 checkpoint')
    raw=bound(recovery['raw_audit'],boundary)
    c.require(raw['freeze']==recovery['original_plan'] and raw['completed_games']==1542 and raw['accepted_pending_prefix_plies']==104,'Exact admitted reboot boundary')
    tail=bound(recovery['tail_audit'],boundary)
    from .saved_job_exit import verify as verify_saved_exits
    exits=verify_saved_exits(recovery,tail,boundary)
    c.require(tail['status']=='passed_with_disclosed_redundant_transport_gap' and tail['freeze']==recovery['original_plan'] and tail['games_verified']==342 and tail['decisions_verified']==19006 and tail['completed_prefix_decisions']==104 and tail['accepted_decisions']==19110 and tail['completed_game_indices']==list(range(1200,1542)) and tail['recorded_failed_decisions']==0 and tail['models_run']==tail['new_games_run']==0 and tail['original_evidence_untouched'] is True and tail['no_clean_original_exit_claimed'] is True and tail['prior1200_verification_repeated'] is False and tail['forensic_stream_passes']==4,'Passed independent saved-only tail audit')
    gap=validate_gap(tail['redundant_transport_gaps'],proposal,authorization)
    c.require(len(tail['lane_proofs'])==len(tail['service_proofs'])==len(tail['prefix_proofs'])==4 and len(tail['game_proofs'])==342,'Exact four-lane audit inventory')
    for lane,item in enumerate(tail['lane_proofs']):
        proof=bound(item,boundary)
        c.require(proof['lane']==lane and proof['freeze']==recovery['original_plan'] and proof['raw_audit']==recovery['raw_audit'] and proof['source']==c.artifact(c.ROOT/c.PACKAGE.replace('.','/')/'tail_audit.py') and proof['frozen_worker_inputs_sha256']==c.digest(predecessor['worker_inputs']) and not c.exact_alive(proof['identity']),'Exact source-bound tail worker finished')
    for lane,item in enumerate(tail['service_proofs']):
        service=bound(item,boundary)
        c.require(service['lane']==lane and service['old_clean_exit_claimed'] is False and service['original_pending_clock_accepted'] is False and service['pending_result_salvaged'] is False,'Old interrupted lifecycle is never relabelled successful')
        for identity in service['exact_identities_absent']:
            boundary();c.require(not c.exact_alive(identity),'All exact old service identities remain absent')
    records=bound(tail['accepted_records'],boundary);prefixes={};prefix_paths=[]
    for lane,(case,item) in enumerate(zip(proposal['pending_cases'],tail['prefix_proofs'],strict=True)):
        proof=bound(item,boundary)
        c.require(proof['lane']==case['lane']==lane and proof['game_index']==case['game_index'] and proof['pending_ply']==proof['accepted_decisions']==case['ply'] and proof['journal']==case['journal'] and proof['pending_dispatch_sha256']==case['dispatch_sha256'] and proof['reconstructed_before_sha256']==case['before_sha256']==c.digest(proof['before']) and proof['observer_sha256']==case['observer_sha256'],'Exact independently reconstructed approved prefix')
        prefix_paths.extend(x['path'] for x in proof['decision_sources'])
        prefixes[case['game_index']]=dict(proof=proof,case=case,before=proof['before'])
    proofs=sorted([bound(item,boundary) for item in tail['game_proofs']],key=lambda p:p['game_index'])
    preserved=[];paths=[];timings=[]
    for index,proof in zip(range(1200,1542),proofs,strict=True):
        c.require(proof['game_index']==index and proof['failed_decisions']==0,'Exact342 preserved game proofs')
        ending=bound(proof['game'],boundary)
        c.require(ending['complete'] is True and ending['spec']==proof['spec'] and ending['spec']['game_index']==index and ending['journal']==proof['journal'] and ending['plies']==proof['plies']==len(proof['decision_sources'])==len(proof['timings']),'Saved ending bound to fully checked trajectory')
        preserved.append(dict(spec=ending['spec'],game=proof['game']));paths.extend(proof['decision_sources']);timings.extend(proof['timings'])
    mapping=validate_partition(records,prefix_paths,paths,inherited['inherited_decision_sources'])
    c.require(c.digest(sorted(mapping))==tail['decision_sources_sha256'] and timings==[mapping[p]['receipt_elapsed_seconds'] for p in paths],'Actual saved timing population')
    preservation=bound(recovery['preservation'],boundary)
    c.require(preservation['status']=='passed_semantic_preservation_manifest' and preservation['original_freeze_sha256']==recovery['original_plan']['sha256'] and preservation['raw_archive_rehashed'] is False and preservation['final_integrity_required'] is True,'Exhaustive manifest retained; final full raw audit required')
    c.verify([preservation['inventory']],boundary)
    games=inherited['original_games']+preserved
    c.require([x['spec']['game_index'] for x in games]==list(range(1542)),'All1542 completed games in exact order')
    timing_map=dict(zip(inherited['inherited_decision_sources'],inherited['inherited_timings'],strict=True));timing_map.update({p:r['receipt_elapsed_seconds'] for p,r in mapping.items()})
    all_paths=sorted(inherited['inherited_decision_sources']+paths)
    result={k:v for k,v in inherited.items() if k!='records'}
    result.update(status='passed',original_games=games,preserved_block_games=preserved,preserved_block_decision_sources=sorted(paths),preserved_block_timings=[timing_map[p] for p in sorted(paths)],completed_decision_sources=all_paths,completed_timings=[timing_map[p] for p in all_paths],prefixstates=prefixes,prefix_decision_sources=sorted(prefix_paths),prefix_timings=[timing_map[p] for p in sorted(prefix_paths)],failed_decisions=0,service_audit=recovery['tail_audit'],completed_audit=recovery['tail_audit'],prefix_audit=recovery['tail_audit'],tail_audit=recovery['tail_audit'],preservation=recovery['preservation'],inherited_audit=recovery['checkpoint_reuse'],full_old_service_exit_claimed=False,all_prior_attempts_remain_incomplete=True,prior_disclosed_retries=8,new_disclosed_retries=4,qualified_logging_exception=gap,raw_archive_rehashed=False,final_integrity_required=True)
    result['logging_exception']=gap
    result['saved_audit_exits']=exits
    _CACHE[key]=result;return result
