"""Strict receipt reuse around the immutable original-service audit implementation."""
from . import common as c, continuity
from . import recovery_evidence as evidence
from tools.splendorust_live4096_20261120_v2.live import verifier as original_verifier

_CACHE={}
read_bound=evidence.read_bound


def validate_completed_header(completed,original_item,prefix_item):
    c.require(completed['status']=='passed_recovered_saved_verification' and completed['freeze']==original_item,
        'Separately completed saved verification, never relabel the interrupted audit')
    c.require(completed['games_reused']==208 and completed['games_newly_audited']==21 and
        len(completed['game_proofs'])==229 and completed['accepted_decisions']==12726 and
        completed['original_inputs_verified_once']==2217 and completed['exact_old_identities_absent']==87,
        'Exact original229-game recovered verification scope')
    c.require(completed['prefix_audit']==prefix_item and len(completed['preserved_budget_failure'])==1,
        'Independent prefixes and original audit-budget failure remain bound')
    c.require(completed['models_run']==completed['new_games_run']==0 and completed['original_evidence_untouched'] is True,
        'Saved-only original verification cannot consume new decisions')


def validate_service_header(services,recovery):
    c.require(services['status']=='passed' and services['original_plan']==recovery['original_plan'] and
        services['raw_audit']==recovery['raw_audit'] and services['preservation']==recovery['preservation'],
        'Qualified service audit binds the same original plan, raw evidence and preservation')
    c.require(len(services['service_proofs'])==4 and services['accepted_decisions']==12831 and
        services['interrupted_requests']==4 and services['clean_old_service_exits_claimed'] is False and
        services['models_run']==services['games_run']==0,'Exactly four preserved interrupted services, no invented clean exit')


def validate_source_partition(records,prefix_paths,completed,prefix):
    mapping={r['source']['path']:r for r in records}
    c.require(len(records)==len(mapping)==12831,'All original accepted service sources occur exactly once')
    c.require(len(prefix_paths)==len(set(prefix_paths))==105 and set(prefix_paths)<=set(mapping),
        'Every one of105 original prefix moves belongs to an audited service')
    complete_paths=sorted(set(mapping)-set(prefix_paths))
    c.require(len(complete_paths)==12726 and c.digest(complete_paths)==completed['decision_sources_sha256']==prefix['completed_sources_sha256'],
        'Exactly229 completed games plus105 prefixes cover all original accepted service requests')
    c.require(c.digest(sorted(prefix_paths))==prefix['prefix_sources_sha256'],'Exact independently audited prefix source inventory')
    return mapping,complete_paths


def verify_original_evidence(plan,boundary=lambda:None,*,full_services=False):
    original,claim,proposal,authorization=continuity.validate_contract(plan)
    recovery=plan['recovery'];key=c.digest(recovery)
    # Recheck receipt/source bindings on every call; current original byte checks
    # and full forensic reuse are cached only inside this immutable audit process.
    completed=read_bound(recovery['completed_audit'],boundary);prefix=read_bound(recovery['prefix_audit'],boundary)
    raw=read_bound(recovery['raw_audit'],boundary);services=read_bound(recovery['service_audit'],boundary)
    validate_completed_header(completed,recovery['original_plan'],recovery['prefix_audit'])
    validate_service_header(services,recovery)
    c.verify([completed['source'],prefix['source'],services['source']],boundary)
    qualification=read_bound(recovery['remainder_qualification'],boundary)
    c.require(qualification['status']=='passed' and qualification['tests']==15 and len(qualification['cases'])==15 and
        qualification['source']==completed['source'] and qualification['models_run']==qualification['new_games_run']==0,
        'Saved-evidence reuse qualified on its exact source and fifteen counterexamples')
    c.verify([qualification['saved_case']],boundary)
    c.require(prefix['status']=='passed' and prefix['freeze']==recovery['original_plan'] and prefix['raw_audit']==recovery['raw_audit'] and
        prefix['completed_prefix_decisions']==105 and prefix['unfinished_games']==4 and prefix['completed_games_crosschecked']==229,
        'Exact original four independently reconstructed prefixes')
    c.require(raw['status']=='passed' and raw['original_freeze']==recovery['original_plan'] and len(raw['cases'])==4,
        'Exact original raw interruption audit')
    if key in _CACHE and not full_services:return _CACHE[key]
    _,inventory=evidence.inventory_rows(recovery['preservation'],boundary,verify_bytes=True)
    admission=read_bound(completed['predecessor_admission'],boundary)
    c.require(admission['status']=='passed' and admission['freeze']==recovery['original_plan'] and
        admission['inputs_verified']==2217 and len(admission['exact_identities'])==87,
        'Original runtime/input admission and complete old process inventory')
    for identity in admission['exact_identities']:boundary();c.require(not c.exact_alive(identity),'Every exact original identity is absent')
    for item in completed['preserved_budget_failure']:
        failed=read_bound(item,boundary);c.require(failed['status']=='failed' and failed['models_run']==failed['new_games_run']==0,
            'Original bounded-audit failure remains preserved and disclosed')
    accepted=read_bound(services['accepted_records'],boundary)
    c.require(accepted['status']=='passed','Full raw/clock/forensic record map qualified')
    records=accepted['records'];service_sources=[]
    for spec,item in zip(evidence.EXPECTED,services['service_proofs'],strict=True):
        lane,game,ply,pending=spec;proof=read_bound(item,boundary)
        c.require(proof['status']=='passed_interrupted_service_evidence' and proof['lane']==lane and
            proof['accepted_decisions']==pending-2 and proof['old_clean_exit_claimed'] is False and
            proof['old_end_ownership_snapshot_available'] is False,
            'Exact old interrupted service with its honest lifecycle limitation')
        c.require(len(proof['links'])==pending-1,'Every original response link included once')
        for link in proof['links'][1:]:
            evidence.bind_inventory(link,inventory);data=read_bound(link,boundary);service_sources.append(data['source']['path'])
        for identity in proof['exact_identities_absent']:boundary();c.require(not c.exact_alive(identity),'Old service exact identities remain absent')
    c.require(len(service_sources)==len(set(service_sources))==12831 and
        sorted(service_sources)==sorted(r['source']['path'] for r in records),'Qualified clock map covers every original service request')
    for record in records:evidence.bind_inventory(record['source'],inventory)
    prefixes={};prefix_paths=[]
    for expected,case,item in zip(evidence.EXPECTED,raw['cases'],prefix['prefix_proofs'],strict=True):
        lane,game,ply,request=expected;proof=read_bound(item,boundary)
        c.require((case['lane'],case['game'],case['zero_based_ply'],case['request_id'])==
            (lane,f'g{game:04d}',ply,f'request-{request:08d}'),'Exact four old boundaries')
        c.require(proof['lane']==lane and proof['game_index']==game and proof['pending_ply']==ply and
            proof['accepted_decisions']==ply and proof['journal']==case['journal'] and
            proof['pending_dispatch_sha256']==c.digest(case['durable_dispatch']) and
            proof['reconstructed_before_sha256']==c.digest(case['durable_dispatch']['data']['before']) and
            proof['observer_sha256']==c.digest(case['durable_dispatch']['data']['observer']),
            'Reconstructed state, observation and pending dispatch are exact')
        for source in proof['decision_sources']:evidence.bind_inventory(source,inventory);prefix_paths.append(source['path'])
        prefixes[game]=dict(proof=proof,case=case,before=case['durable_dispatch']['data']['before'])
    record_map,complete_paths=validate_source_partition(records,prefix_paths,completed,prefix)
    original_games=[];used=set();reused=0
    for index,item in enumerate(completed['game_proofs']):
        row=read_bound(item,boundary);c.require(row['game_index']==index,'Complete original schedule prefix, no game substitution')
        if row['reused_predecessor'] is not None:
            old=read_bound(row['reused_predecessor'],boundary)
            c.require(old=={k:v for k,v in row.items() if k!='reused_predecessor'},'Reused proof byte-content equality, no invented passes');reused+=1
        evidence.bind_inventory(row['game'],inventory);evidence.bind_inventory(row['journal'],inventory)
        ending=read_bound(row['game'],boundary)
        c.require(ending['complete'] is True and ending['spec']['game_index']==index and ending['journal']==row['journal'] and
            ending['plies']==row['plies'],'Exact original ending and journal')
        # Fast saved-journal inventory authentication; no repeated game/model
        # evaluation. Full transitions were checked in the bound qualified audit.
        paths=[event['data']['source']['path'] for event in original_verifier.journal_rows(row['journal']) if event['kind']=='response']
        c.require(len(paths)==row['decision_sources_count'] and c.digest(sorted(paths))==row['decision_sources_sha256'] and
            not used.intersection(paths),'Each qualified original game binds its exact non-reused response inventory')
        used.update(paths);original_games.append(dict(spec=ending['spec'],game=row['game']))
    c.require(reused==208 and sorted(used)==complete_paths,'All208 reused and21 new saved proofs cover exactly the completed229 games')
    result=dict(status='passed',original_games=original_games,prefixstates=prefixes,
        decision_sources=sorted(record_map),completed_decision_sources=complete_paths,prefix_decision_sources=sorted(prefix_paths),
        timings=[record_map[p]['receipt_elapsed_seconds'] for p in complete_paths],
        completed_timings=[record_map[p]['receipt_elapsed_seconds'] for p in complete_paths],
        prefix_timings=[record_map[p]['receipt_elapsed_seconds'] for p in sorted(prefix_paths)],
        failed_decisions=completed['recorded_failed_decisions'],service_audit=recovery['service_audit'],
        preservation=recovery['preservation'],completed_audit=recovery['completed_audit'],prefix_audit=recovery['prefix_audit'],
        full_old_service_exit_claimed=False)
    if full_services:
        for spec,case in zip(evidence.EXPECTED,raw['cases'],strict=True):evidence._service_audit(spec[0],spec[3],original,case,inventory,boundary)
    _CACHE[key]=result;return result
