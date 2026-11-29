"""Exact preserved prefixes and four nonrenewable, disclosed retry tokens.

Original journals remain untouched, including the unanswered dispatch. New
suffix journals retain global ply numbers and mark only their first move as
attempt 2. No model executes while reading or verifying a saved prefix.
"""
from pathlib import Path
import time
from . import common as c, schedule
from tools.splendorust_live4096_resume_20261121.live import verifier as old_verifier
from tools.splendorust_live4096_resume_20261121.live.qualification import validate_live_result
from tools.external_strength_screen_20261018 import rules, audit as ledger
from tools.future_training_rules_20261021 import decode_training_snapshot
from tools.splendorust_live4096_pause_resume_20261122 import admission

SCHEMA='live4096_preserved_prefix_second_amendment_v1'
TOKEN_SCHEMA='live4096_second_disclosed_retry_consumption_v1'


def documents(plan):
    recovery=plan['recovery']
    wanted=[recovery[key] for key in ('original_plan','proposal','authorization','raw_audit')]
    c.verify(wanted)
    old,proposal,authorization,audit=[c.read(c.resolve(item)) for item in wanted]
    c.require(recovery['original_plan']['sha256']==admission.FREEZE_SHA and
              proposal['freeze']==recovery['original_plan']==audit['freeze'],
              'Only the paused predecessor freeze')
    c.require(proposal==admission.make_proposal(audit) and proposal['amendment_number']==2,
              'Exact separately disclosed second amendment')
    c.require(authorization==dict(schema='explicit_second_retry_authorization_v1',author='user',
        explicit_four_new_clock_resets=True,proposal_sha256=c.digest(proposal),
        exact_cases=proposal['pending_cases'],fresh_allowance_seconds=120,maximum_new_retries=4),
        'Explicit authorization of these four new clock resets only')
    c.require(tuple((x['lane'],x['game_index'],x['ply'],x['request_id']) for x in proposal['pending_cases'])==
              admission.EXPECTED,'Exact four prospectively specified second continuations')
    for key in admission.SCIENCE:
        c.require(c.canonical(plan[key])==c.canonical(old[key]),'Unchanged scientific '+key)
    c.require(c.digest({key:old[key] for key in admission.SCIENCE})==proposal['scientific_commitment'],
              'Original scientific commitment')
    c.require(plan['limits']==old['limits'],'No reset of resource limits')
    c.require(proposal['original_model_utc_deadline']==admission.MODEL_DEADLINE and
              proposal['original_total_utc_deadline']==admission.TOTAL_DEADLINE and
              proposal['completed_games_preserved']==944 and proposal['accepted_pending_prefix_plies']==92,
              'Original absolute deadlines and preserved game/prefix inventory')
    c.require(proposal['prior_retry_authorization']==old['recovery']['authorization'],
              'First four consumed exceptions retained, never renewed')
    c.verify(proposal['prior_four_consumed_retry_tokens'])
    return old,proposal,authorization


def case_for_spec(plan,spec):
    schedule.validate_spec(spec)
    if spec['stage']!='main' or spec['game_index'] not in (944,945,946,947):return None
    _,proposal,_=documents(plan)
    matches=[row for row in proposal['pending_cases'] if row['game_index']==spec['game_index']]
    c.require(len(matches)==1,'Exactly one prospectively authorized second recovery boundary')
    return matches[0]


def load_prefix(plan,spec,case,*,boundary=lambda:None,initials=None):
    """Independently replay all accepted old transitions, then prove pending input."""
    old,proposal,_=documents(plan);expected=case_for_spec(plan,spec)
    c.require(expected is not None and case==expected,'Exact authorized interrupted game')
    lane=case['lane'];game=f"g{case['game_index']:04d}";ply=case['ply']
    folder=c.ORIGINAL_OUT/f'blocks/b02/lane_{lane}/worker/arena/games/{game}'
    c.require(c.resolve(case['journal'])==folder/'events.jsonl.gz' and
              not (folder/'result.json').exists(),'Original interrupted journal, never a completed game')
    c.verify([case['journal'],case['input']],boundary)
    controller_path=folder.parent.parent/'controller.json';controller=c.read(controller_path)
    c.require(controller['plan_sha256']==c.digest(old),'Original prefix controller and exact old freeze')
    current,initial_item=old_verifier.initial_for(spec,old,initials)
    events=list(old_verifier.journal_rows(case['journal']))
    c.require(len(events)==ply*3+1,'All accepted original triplets and one unanswered dispatch')
    seen=set();timings=[];candidates=[];last_action=None
    for index in range(ply+1):
        boundary();dispatch=events[index*3];d=dispatch['data']
        c.require(not current['state']['terminal'],'No original decision after terminal')
        seat=current['state']['current_player'];model=spec['candidate'] if seat==spec['candidate_seat'] else 'parent'
        c.require(dispatch['kind']=='dispatch' and d['spec']==spec and type(d['ply']) is int and
                  d['ply']==index and d['seat']==seat and d['pool']==3 and d['model_id']==model and
                  d['before']==current and d['deadline_seconds']==120 and d['attempt']==1 and
                  d['identity']==controller['identity'] and type(d['dispatched_monotonic_ns']) is int and
                  d['dispatched_monotonic_ns']>0,'Exact original prefix dispatch and owner')
        ledger.check_observer(current,d['observer'])
        if index==ply:
            c.require(c.digest(dispatch)==case['dispatch_sha256'],'Original unanswered dispatch preserved')
            c.require(c.digest(current)==case['before_sha256'] and c.digest(d['observer'])==case['observer_sha256'] and
                      model==case['model_id'],'Exact saved pending state, observer and player')
            pending=dispatch;break
        response,transition=events[index*3+1:index*3+3];r=response['data'];t=transition['data']
        c.require(response['kind']=='response' and r['ply']==index and
                  r['dispatch_sha256']==c.digest(dispatch) and transition['kind']=='transition' and
                  t['ply']==index and t['source']==r['source'],'Exact original response/transition custody')
        source=r['source'];c.require(source['path'] not in seen,'No original source reused')
        c.require(c.resolve(source).is_relative_to(c.ORIGINAL_OUT.resolve()),'Original source remains original')
        seen.add(source['path']);clock=old_verifier.read_decision_source(source)
        c.require(clock['status']=='ok','An original failed decision cannot enter recovered accepted prefix')
        validate_live_result(clock['result'],d['observer'],3,old,model_id=model)
        action=clock['result']['action'];after=ledger.transition(current,action)
        c.require(t['completed'] is True and t['action']==action and t['failure'] is None and
                  t['after']==after,'Independent original transition agrees exactly')
        decode_training_snapshot(after)
        c.require(after['state']['terminal'] or (after!=current and not
                  (action['action_type']=='PASS' and last_action=='PASS')),'No original deadlock or invented step')
        current=after;last_action=action['action_type'];timings.append(clock['receipt_elapsed_seconds'])
        candidates.append(dict(spec=spec,ply=index,pool=3,model_id=model,source=source,
                               observer=d['observer'],result_sha256=c.digest(clock['result'])))
    inp=c.read(c.resolve(case['input']));d=pending['data']
    expected_payload=dict(model_id=d['model_id'],player='search',observer=d['observer'],quota=512,pool=3,
                          mode='legacy',world_seed_label='A',encoding_seed_label='A',telemetry=True)
    service=c.resolve(case['input']).parent.parent
    c.require(inp['payload']==expected_payload and inp['request_id']==case['request_id'] and
              inp['freeze_sha256']==admission.FREEZE_SHA,'Exact original outstanding model input')
    c.require(inp['identity']==c.read(service/'transport/initialization.json')['result']['identity'],
              'Original pending input belongs to admitted service')
    for name in (f"transport/{case['request_id']}.json",f"transport/{case['request_id']}.json.gz",
                 f"links/{case['request_id']}.json"):
        c.require(not (service/name).exists(),'A saved original response requires separate salvage, never retry')
    proof=dict(schema=SCHEMA,case=case,original_plan=plan['recovery']['original_plan'],
               original_controller=c.artifact(controller_path),original_journal=case['journal'],
               original_input=case['input'],original_dispatch_sha256=c.digest(pending),
               accepted_prefix_plies=ply,before_sha256=c.digest(current),original_attempt_stays_incomplete=True,amendment_number=2,both_previous_attempts_stay_incomplete=True)
    return dict(proof=proof,before=current,initial=initial_item,plies=ply,last_action=last_action,
                pending_dispatch=pending,decision_sources=sorted(seen),timings=timings,replay_candidates=candidates)


def token_path(case):
    return c.OUT/'retry_tokens'/f"g{case['game_index']:04d}_p{case['ply']:04d}.json"


def _token_expected(folder,plan,spec,prefix):
    c.require(plan['phase']=='main','Only the main recovered study can consume its four retries')
    case=case_for_spec(plan,spec);folder=Path(folder).resolve();worker=folder.parents[2]
    c.require(folder==c.OUT/f"blocks/b02/lane_{case['lane']}/worker/arena/games/g{case['game_index']:04d}",
              'Only exact recovery lane and original game may consume retry')
    c.require(prefix['proof']['case']==case and prefix['before']==prefix['pending_dispatch']['data']['before'],
              'Retry starts at the exact preserved beforestate')
    owner_path=worker.parent/'owner.json';controller_path=folder.parent.parent/'controller.json'
    owner=c.read(owner_path);controller=c.read(controller_path);claim_item=c.artifact(c.OUT/'claim.json')
    plan_item=c.artifact(c.PLAN)
    c.require(c.read(c.PLAN)==plan and owner['plan']==plan_item and owner['claim']==claim_item and
              owner['identity']==controller['identity'] and owner['request']['lane']==case['lane'] and
              owner['request']['kind']==owner['request']['mode']=='recovered_lane' and
              controller['plan_sha256']==c.digest(plan) and owner['windows_job_assigned'] is True,
              'New exact owner, controller, plan and lane custody')
    from . import recovery_queue
    queue_item=owner['request']['queue'];recovery_queue.load(queue_item)
    lease_path=c.resolve(queue_item).parent/'leases'/f"g{case['game_index']:04d}.json"
    lease=c.read(lease_path)
    c.require(lease['queue']==queue_item and lease['spec']==spec and lease['lane']==case['lane'] and
              lease['identity']==owner['identity'] and lease['kind']=='continued' and
              lease_path.with_suffix('.claim').exists(),'Retry belongs to the exact once-only pinned game lease')
    claim=c.read(c.OUT/'claim.json')
    c.require(claim['unix_origin']==admission.ORIGIN and owner['unix_origin']==admission.ORIGIN and
              owner['unix_deadline']==admission.ORIGIN+144*3600 and
              owner['monotonic_origin']==claim['monotonic_origin'] and
              owner['monotonic_deadline']==claim['monotonic_origin']+144*3600,
              'Retry keeps original global deadlines with mapped reboot clock')
    return dict(schema=TOKEN_SCHEMA,case=case,original_dispatch_sha256=prefix['proof']['original_dispatch_sha256'],
                before_sha256=c.digest(prefix['before']),proposal=plan['recovery']['proposal'],
                authorization=plan['recovery']['authorization'],original_plan=plan['recovery']['original_plan'],
                recovery_plan=plan_item,recovery_claim=claim_item,worker_owner=c.artifact(owner_path),
                recovery_game_lease=c.artifact(lease_path),
                controller=c.artifact(controller_path),identity=controller['identity'],
                consumed_before_dispatch=True,reusable_after_failure=False,authorized_retry_number=1,
                fresh_external_seconds=120,internal_seconds=119,original_attempt_stays_incomplete=True,
                amendment_number=2,both_previous_attempts_stay_incomplete=True,
                expected_source_stem=(worker/'live/services/life_0000/transport/request-00000002').relative_to(c.ROOT).as_posix()),owner


def consume_retry(folder,plan,spec,prefix):
    """Exclusive fsynced token is spent even if the following dispatch fails."""
    expected,owner=_token_expected(folder,plan,spec,prefix)
    c.require(expected['identity']==c.identity(),'Only exact admitted worker consumes retry')
    c.check_deadlines(owner);c.require(c.exact_alive(c.read(c.OUT/'claim.json')['identity']), 'Recovery owner alive')
    value=dict(expected,monotonic=time.monotonic(),unix_time=time.time(),perf_counter_ns=time.perf_counter_ns())
    validate_token_value(value,expected,owner)
    return c.save(token_path(expected['case']),value)


def validate_token_value(value,expected,owner):
    c.require(set(value)==set(expected)|{'monotonic','unix_time','perf_counter_ns'} and
              all(value[k]==v for k,v in expected.items()),'Exact immutable single-use retry consumption')
    c.require(type(value['perf_counter_ns']) is int and value['perf_counter_ns']>0,'Original retry ordering clock')
    for prefix,key in [('monotonic','monotonic'),('unix','unix_time')]:
        t=value[key];c.require(type(t) in (int,float) and owner[prefix+'_origin']<=t<owner[prefix+'_deadline'],
                              'Retry consumption occurs within original remaining clocks')
    return True


def verify_retry(folder,plan,spec,prefix,item,dispatch,source=None):
    expected,owner=_token_expected(folder,plan,spec,prefix)
    c.require(c.resolve(item)==token_path(expected['case']),'Canonical global retry token')
    value=old_verifier.read_bound(item);validate_token_value(value,expected,owner)
    d=dispatch['data'];c.require(d['attempt']==2 and d['ply']==prefix['plies'] and
        d['retry_token']==item and d['original_dispatch_sha256']==prefix['proof']['original_dispatch_sha256'] and
        d['identity']==value['identity'] and d['dispatched_monotonic_ns']>=value['perf_counter_ns'],
        'Attempt2 follows its consumed token and exact interrupted dispatch')
    if source is not None:
        c.require(source['path'] in (expected['expected_source_stem']+'.json',expected['expected_source_stem']+'.json.gz'),
                  'Authorized retry is first ordinary request of the new lane service')
    return value
