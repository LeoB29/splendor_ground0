"""Strict chain-aware reuse gate for the twice-amended live comparison."""
from . import common as c, continuity, recovery_evidence as e
from .inherited_checkpoints import validate_reuse_scope

_CACHE={}


def validate_headers(completed,prefix,services,inherited,recovery):
    c.require(completed['status']=='passed' and completed['freeze']==recovery['original_plan'] and
        completed['games_verified']==144 and completed['decisions_verified']==8000 and
        completed['completed_game_indices']==list(range(800,944)) and len(completed['game_proofs'])==144,
        'Exact independently verified144 predecessor block2 games')
    c.require(prefix['status']=='passed' and prefix['freeze']==recovery['original_plan'] and prefix['raw_audit']==recovery['raw_audit'] and
        prefix['completed_prefix_decisions']==92 and prefix['unfinished_games']==4 and len(prefix['prefix_proofs'])==4 and
        prefix['completed_games_crosschecked']==144 and prefix['completed_sources_count']==8000,'Four exact independently reconstructed prefixes')
    c.require(services['status']=='passed' and services['original_plan']==recovery['original_plan'] and
        services['raw_audit']==recovery['raw_audit'] and services['preservation']==recovery['preservation'] and
        len(services['service_proofs'])==4 and services['accepted_decisions']==8092 and services['interrupted_requests']==4 and
        services['clean_old_service_exits_claimed'] is False and services['models_run']==services['games_run']==0,
        'Full8092-decision interrupted service audit with honest lifecycle')
    c.require(completed['models_run']==completed['new_games_run']==prefix['models_run']==prefix['new_games_run']==0 and
        completed['original_evidence_untouched'] is True and prefix['original_evidence_untouched'] is True,'Saved-only verification')
    validate_reuse_scope(inherited)
    c.require(inherited['original_plan']==recovery['original_plan'] and inherited['preservation']==recovery['preservation'],
        'Reused checkpoints bind same predecessor and physical preservation')


def validate_partition(records,prefix_paths,completed_paths,inherited_paths):
    mapping={r['source']['path']:r for r in records}
    c.require(len(records)==len(mapping)==8092,'Each interrupted service ordinary source appears once')
    c.require(len(prefix_paths)==len(set(prefix_paths))==92 and len(completed_paths)==len(set(completed_paths))==8000,
        'Exactly92 prefix and8000 completed block2 sources')
    c.require(not set(prefix_paths).intersection(completed_paths) and set(prefix_paths)|set(completed_paths)==set(mapping),
        'All interrupted service records partition into completed games and prefixes')
    c.require(len(inherited_paths)==len(set(inherited_paths)) and not set(inherited_paths).intersection(mapping),
        'Earlier800-game sources remain separate from current block2')
    return mapping


def verify_original_evidence(plan,boundary=lambda:None,*,full_services=False):
    predecessor,claim,proposal,authorization=continuity.validate_contract(plan)
    recovery=plan['recovery'];key=c.digest(recovery)
    completed=e.read_bound(recovery['completed_audit'],boundary);prefix=e.read_bound(recovery['prefix_audit'],boundary)
    services=e.read_bound(recovery['service_audit'],boundary);inherited=e.read_bound(recovery['inherited_audit'],boundary)
    raw=e.read_bound(recovery['raw_audit'],boundary)
    validate_headers(completed,prefix,services,inherited,recovery)
    c.verify([completed['source'],prefix['source'],services['source'],inherited['source']],boundary)
    c.require(raw['freeze']==recovery['original_plan'] and raw['completed_games']==944 and raw['accepted_pending_prefix_plies']==92,
        'Exact admitted boundary with all prior completed games')
    c.require(inherited['inherited_archive']==predecessor['recovery'],'Earlier recovery provenance and prior four exceptions remain unchanged')
    retirement=e.read_bound(recovery['retirement'],boundary)
    c.require(retirement['status']=='forced_retirement_passed' and retirement['processes']==93 and retirement['no_unsuspend'] is True and retirement['no_retry'] is True and retirement['no_clock_reset'] is True and retirement['exact_owned_absence'] is True and retirement['clean_exit_claimed'] is False and retirement['original_total_utc_deadline']==1795909601.973923,'Exact suspended predecessor retirement must pass')
    c.require(retirement['bindings']['full_preservation']==recovery['preservation'] and retirement['preservation_before']==retirement['preservation_after'],
        'Retirement preserves the exact full predecessor inventory and paused boundaries')
    c.verify(retirement['sources'],boundary);c.verify([retirement['bindings']['independent_review']],boundary)
    if key in _CACHE and not full_services:return _CACHE[key]
    _,inventory=e.inventory_rows(recovery['preservation'],boundary,verify_bytes=True)
    from tools.splendorust_live4096_resume_20261121.recovery_evidence import inventory_rows as first_inventory
    first_inventory(predecessor['recovery']['preservation'],boundary,verify_bytes=True)
    # Native pause inventory is independently hash-bound; neither an old clean
    # owner exit nor a successful pending service exit is fabricated.
    pause=e.read_bound(raw['pause_receipts'][-1],boundary)
    identities=[]
    def gather(value):
        if isinstance(value,dict):
            if 'pid' in value and 'created' in value and type(value['pid']) is int:
                identities.append(dict(pid=value['pid'],created=value['created']))
            for child in value.values():gather(child)
        elif isinstance(value,list):
            for child in value:gather(child)
    gather(pause);unique={(x['pid'],x['created']):x for x in identities}
    c.require(len(unique)==93 and {(x['pid'],x['created']) for x in retirement['identities']}==set(unique),
        'Exact93 preserved suspended process identities equal the retired identities')
    for identity in unique.values():boundary();c.require(not c.exact_alive(identity),'Every exact suspended predecessor process is absent')
    inherited_data=e.read_bound(inherited['proof_data'],boundary)
    c.require(inherited_data['status']=='passed' and len(inherited_data['original_games'])==800 and
        [r['spec']['game_index'] for r in inherited_data['original_games']]==list(range(800)),
        'Eight hundred inherited games remain in exact frozen order')
    c.require([x['receipt'] for x in inherited_data['stage_proofs']]==inherited['stage_proofs'] and
        [x['receipt'] for x in inherited_data['replay_proofs']]==inherited['replay_proofs'],
        'Qualified reuse data binds both complete inherited barriers')
    for index,(stage_item,replay_item,look_item) in enumerate(zip(inherited['stage_proofs'],inherited['replay_proofs'],inherited['looks'],strict=True)):
        for item in (stage_item,replay_item,look_item):e.bind_inventory(item,inventory)
        look=e.read_bound(look_item,boundary)
        c.require(look['status']=='passed' and look['look_pairs']==(index+1)*200 and look['preceding_stage']==stage_item and
            look['preceding_serial_replays']==replay_item and look['analysis']['decision']['stop'] is False,
            'No prior stopping decision is bypassed by recovery')
    inherited_paths=inherited_data['decision_sources']
    c.require(c.digest(inherited_paths)==inherited['decision_sources_sha256'] and len(inherited_paths)==inherited['accepted_decisions'],
        'All inherited scientific decision sources retained')
    accepted=e.read_bound(services['accepted_records'],boundary)
    c.require(accepted['status']=='passed','Complete original raw/clock/forensic source map')
    records=accepted['records'];full_service_paths=[]
    for expected,item in zip(e.EXPECTED,services['service_proofs'],strict=True):
        lane,index,ply,pending=expected;proof=e.read_bound(item,boundary)
        c.require(proof['status']=='passed_interrupted_service_evidence' and proof['lane']==lane and proof['accepted_decisions']==pending-2
            and proof['old_clean_exit_claimed'] is False and proof['old_end_ownership_snapshot_available'] is False,
            'Exact interrupted service count and lifecycle limitation')
        c.require(len(proof['links'])==pending-1,'One graph admission plus all accepted ordinary responses')
        for link_item in proof['links'][1:]:
            e.bind_inventory(link_item,inventory);link=e.read_bound(link_item,boundary);full_service_paths.append(link['source']['path'])
        for identity in proof['exact_identities_absent']:c.require(not c.exact_alive(identity),'Interrupted service identities remain absent')
    c.require(len(full_service_paths)==len(set(full_service_paths))==8092 and sorted(full_service_paths)==sorted(r['source']['path'] for r in records),
        'Service proofs cover every original accepted response')
    for record in records:e.bind_inventory(record['source'],inventory)
    prefixes={};prefix_paths=[]
    for expected,case,item in zip(e.EXPECTED,raw['cases'],prefix['prefix_proofs'],strict=True):
        lane,index,ply,pending=expected;proof=e.read_bound(item,boundary)
        c.require((case['lane'],case['game_index'],case['ply'],case['request_id'])==(lane,index,ply,f'request-{pending:08d}'),
            'Four exact newly interrupted moves only')
        c.require(proof['lane']==lane and proof['game_index']==index and proof['pending_ply']==proof['accepted_decisions']==ply
            and proof['journal']==case['journal'] and proof['pending_dispatch_sha256']==case['dispatch_sha256']
            and proof['reconstructed_before_sha256']==case['before_sha256'] and proof['observer_sha256']==case['observer_sha256'],
            'Exact independently reconstructed accepted prefix and unanswered input')
        for source in proof['decision_sources']:e.bind_inventory(source,inventory);prefix_paths.append(source['path'])
        from tools.splendorust_live4096_resume_20261121.live.verifier import journal_rows
        events=list(journal_rows(proof['journal']));before=events[-1]['data']['before']
        c.require(c.digest(before)==case['before_sha256'],'Returned prefix state is exact')
        prefixes[index]=dict(proof=proof,case=case,before=before)
    preserved=[];completed_paths=[];completed_timings=[];failed=0
    for index,item in zip(range(800,944),completed['game_proofs'],strict=True):
        proof=e.read_bound(item,boundary);c.require(proof['game_index']==index,'All144 completed predecessor games remain ordered')
        e.bind_inventory(proof['game'],inventory);e.bind_inventory(proof['journal'],inventory)
        ending=e.read_bound(proof['game'],boundary)
        c.require(ending['complete'] is True and ending['spec']['game_index']==index and ending['journal']==proof['journal']
            and ending['plies']==proof['plies']==len(proof['decision_sources'])==len(proof['timings']),
            'Qualified current-block game proof binds exact complete ending')
        preserved.append(dict(spec=ending['spec'],game=proof['game']));completed_paths.extend(proof['decision_sources']);completed_timings.extend(proof['timings']);failed+=proof['failed_decisions']
    mapping=validate_partition(records,prefix_paths,completed_paths,inherited_paths)
    c.require(c.digest(sorted(completed_paths))==completed['decision_sources_sha256']==prefix['completed_sources_sha256']
        and c.digest(sorted(prefix_paths))==prefix['prefix_sources_sha256'],'Exact completed/prefix source partition digests')
    c.require(completed_timings==[mapping[p]['receipt_elapsed_seconds'] for p in completed_paths],'Actual original completed clocks, no reconstructed timing')
    inherited_map={r['source']['path']:r for r in inherited_data['records']}
    c.require(len(inherited_map)==len(inherited_paths) and set(inherited_map)==set(inherited_paths),'Exact inherited timing population')
    original_games=inherited_data['original_games']+preserved
    c.require([x['spec']['game_index'] for x in original_games]==list(range(944)),'All944 original completed games preserved')
    all_completed=sorted(inherited_paths+completed_paths);all_timing={**{p:r['receipt_elapsed_seconds'] for p,r in inherited_map.items()},**{p:r['receipt_elapsed_seconds'] for p,r in mapping.items()}}
    result=dict(status='passed',original_games=original_games,preserved_block_games=preserved,
        preserved_block_decision_sources=sorted(completed_paths),preserved_block_timings=[mapping[p]['receipt_elapsed_seconds'] for p in sorted(completed_paths)],
        completed_decision_sources=all_completed,completed_timings=[all_timing[p] for p in all_completed],
        prefixstates=prefixes,prefix_decision_sources=sorted(prefix_paths),prefix_timings=[mapping[p]['receipt_elapsed_seconds'] for p in sorted(prefix_paths)],
        inherited_stages=inherited['stage_proofs'],inherited_replays=inherited['replay_proofs'],inherited_looks=inherited['looks'],
        inherited_stage_proofs=inherited_data['stage_proofs'],inherited_replay_proofs=inherited_data['replay_proofs'],inherited_executions=inherited_data['executions'],
        inherited_decision_sources=inherited_paths,inherited_timings=[inherited_map[p]['receipt_elapsed_seconds'] for p in inherited_paths],
        failed_decisions=failed,service_audit=recovery['service_audit'],preservation=recovery['preservation'],completed_audit=recovery['completed_audit'],
        prefix_audit=recovery['prefix_audit'],inherited_audit=recovery['inherited_audit'],retirement=recovery['retirement'],
        full_old_service_exit_claimed=False,both_prior_attempts_remain_incomplete=True,prior_disclosed_retries=4,new_disclosed_retries=4)
    if full_services:
        for expected,case in zip(e.EXPECTED,raw['cases'],strict=True):e._service_audit(expected[0],expected[3],predecessor,case,inventory,boundary)
    _CACHE[key]=result;return result
