"""Exact preserved prefixes and four nonrenewable, disclosed retry tokens.

Original journals remain untouched, including the unanswered dispatch. New
suffix journals retain global ply numbers and mark only their first move as
attempt 2. No model executes while reading or verifying a saved prefix.
"""
from pathlib import Path
import time
from . import common as c, schedule
from tools.splendorust_live4096_20261120_v2.live import verifier as old_verifier
from tools.splendorust_live4096_20261120_v2.live.qualification import validate_live_result
from tools.external_strength_screen_20261018 import rules, audit as ledger
from tools.future_training_rules_20261021 import decode_training_snapshot
from tools.splendorust_live4096_recovery_20261121 import admission

SCHEMA='live4096_preserved_prefix_v1'
TOKEN_SCHEMA='live4096_disclosed_retry_consumption_v1'


def documents(plan):
    recovery=plan['recovery']
    wanted=[recovery[key] for key in ('original_plan','proposal','authorization')]
    c.verify(wanted)
    old,proposal,authorization=[c.read(c.resolve(item)) for item in wanted]
    c.require(recovery['original_plan']['sha256']==admission.FREEZE_SHA,
              'Only the originally interrupted freeze')
    c.require(proposal['original_freeze']==recovery['original_plan'], 'Proposal binds exact original plan')
    admission.validate_retry_authorization(proposal,authorization,[])
    for key in admission.SCIENTIFIC_KEYS:
        c.require(c.canonical(plan[key])==c.canonical(old[key])==
                  c.canonical(proposal['original_scientific_bindings'][key]),'Unchanged scientific '+key)
    c.require(plan['limits']==old['limits']==proposal['original_limits'],'No reset of resource limits')
    c.require(proposal['original_utc_origin']==admission.ORIGIN and
              proposal['original_model_utc_deadline']==admission.ORIGIN+144*3600 and
              proposal['original_total_utc_deadline']==admission.ORIGIN+192*3600,
              'Original absolute study deadlines')
    return old,proposal,authorization


def case_for_spec(plan,spec):
    schedule.validate_spec(spec)
    if spec['stage']!='main' or spec['game_index'] not in (229,230,231,232):return None
    _,proposal,_=documents(plan)
    matches=[row for row in proposal['eligible_retries'] if row['game']==f"g{spec['game_index']:04d}"]
    c.require(len(matches)==1,'Exactly one prospectively authorized recovery boundary')
    return matches[0]


def load_prefix(plan,spec,case,*,boundary=lambda:None,initials=None):
    """Independently replay all accepted old transitions, then prove pending input."""
    old,proposal,_=documents(plan);expected=case_for_spec(plan,spec)
    c.require(expected is not None and case==expected,'Exact authorized interrupted game')
    lane=case['lane'];game=case['game'];ply=case['zero_based_ply']
    folder=c.ORIGINAL_OUT/f'blocks/b00/lane_{lane}/worker/arena/games/{game}'
    c.require(c.resolve(case['original_journal'])==folder/'events.jsonl.gz' and
              not (folder/'result.json').exists(),'Original interrupted journal, never a completed game')
    c.verify([case['original_journal'],case['original_input']],boundary)
    controller_path=folder.parent.parent/'controller.json';controller=c.read(controller_path)
    c.require(controller['plan_sha256']==c.digest(old),'Original prefix controller and exact old freeze')
    current,initial_item=old_verifier.initial_for(spec,old,initials)
    events=list(old_verifier.journal_rows(case['original_journal']))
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
            c.require(c.digest(dispatch)==case['original_dispatch_sha256'],'Original unanswered dispatch preserved')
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
    inp=c.read(c.resolve(case['original_input']));d=pending['data']
    expected_payload=dict(model_id=d['model_id'],player='search',observer=d['observer'],quota=512,pool=3,
                          mode='legacy',world_seed_label='A',encoding_seed_label='A',telemetry=True)
    service=c.resolve(case['original_input']).parent.parent
    c.require(inp['payload']==expected_payload and inp['request_id']==case['original_request_id'] and
              inp['freeze_sha256']==admission.FREEZE_SHA,'Exact original outstanding model input')
    c.require(inp['identity']==c.read(service/'transport/initialization.json')['result']['identity'],
              'Original pending input belongs to admitted service')
    for name in (f"transport/{case['original_request_id']}.json",f"transport/{case['original_request_id']}.json.gz",
                 f"links/{case['original_request_id']}.json"):
        c.require(not (service/name).exists(),'A saved original response requires separate salvage, never retry')
    proof=dict(schema=SCHEMA,case=case,original_plan=plan['recovery']['original_plan'],
               original_controller=c.artifact(controller_path),original_journal=case['original_journal'],
               original_input=case['original_input'],original_dispatch_sha256=c.digest(pending),
               accepted_prefix_plies=ply,before_sha256=c.digest(current),original_attempt_stays_incomplete=True)
    return dict(proof=proof,before=current,initial=initial_item,plies=ply,last_action=last_action,
                pending_dispatch=pending,decision_sources=sorted(seen),timings=timings,replay_candidates=candidates)


def token_path(case):
    return c.OUT/'retry_tokens'/f"{case['game']}_p{case['zero_based_ply']:04d}.json"


def _token_expected(folder,plan,spec,prefix):
    c.require(plan['phase']=='main','Only the main recovered study can consume its four retries')
    case=case_for_spec(plan,spec);folder=Path(folder).resolve();worker=folder.parents[2]
    c.require(folder==c.OUT/f"blocks/b00/lane_{case['lane']}/worker/arena/games/{case['game']}",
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
    lease_path=c.resolve(queue_item).parent/'leases'/f"{case['game']}.json"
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
