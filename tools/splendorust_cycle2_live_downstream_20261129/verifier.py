"""Prospective saved game checks and unchanged genuine-deadline classification."""
from copy import deepcopy
from . import common as c, schedule
from tools.splendorust_decision_quality_20261027_v2.audit import check_clock
from tools.external_strength_screen_20261018 import audit as ledger
from tools.future_training_rules_20261021 import decode_training_snapshot

def read_bound(item):
    c.verify([item])
    return c.read(c.resolve(item))

def read_decision_source(item):
    from .adapters import unpack_result
    path=c.resolve(item)
    c.require(c.allowed_output(path),'Response source is new evidence or an explicitly preserved predecessor')
    raw=read_bound(item)
    c.require(type(raw) is dict and 'result' in raw,'Original trusted transport clock')
    decoded=deepcopy(raw)
    if raw['result'] is not None:decoded['result']=unpack_result(raw['result'])
    check_clock(decoded,limit=120.)
    return decoded

def classify_deadline(clock,*,timeout_evidence=None,source=None):
    from .adapters import INTERNAL_DEADLINE_MARKER
    check_clock(clock,limit=120.)
    c.require(clock['status']!='ok' and clock['result'] is None,'A rejected model response is not a timeout loss')
    if clock['status']=='timeout':
        c.require(clock['elapsed_seconds']>=120 and not clock['received_before_deadline'] and
                  (clock['receipt_elapsed_seconds'] is None or clock['receipt_elapsed_seconds']>120),
                  'Genuine full external research-clock timeout')
        return 'external_120_second_guard'
    if clock['status']=='worker_exit' and timeout_evidence is not None:
        c.require(source is not None and clock['elapsed_seconds']>=120,'Watchdog exit must consume the real allowance')
        proof=read_bound(timeout_evidence)
        initialization=c.read(c.resolve(source).parent/'initialization.json')['result']
        c.require(proof['request_id']==clock['request_id'] and proof['identity']==initialization['identity'] and
                  proof['freeze_sha256']==initialization['freeze_sha256'] and
                  proof['reason'] in ('sixworld512_decision_watchdog_120s','live4096_decision_watchdog_120s') and proof['deadline_seconds']==120 and
                  type(proof['elapsed_seconds']) in (int,float) and proof['elapsed_seconds']>=120,
                  'Exact service/request/freeze and elapsed durable watchdog evidence')
        return 'service_120_second_watchdog'
    detail=str(clock.get('detail',''))
    c.require(clock['status']=='worker_error' and INTERNAL_DEADLINE_MARKER in detail and clock['elapsed_seconds']>=119 and
              not any(x in detail.lower() for x in ('source changed','ruleset','catalogue','resource','prerequisite')),
              'Only an explicit internal119 deadline is a loss; other failures stop incomplete')
    return 'internal_119_second_guard'


def verify_move(item,plan,spec,before,ply,boundary=lambda:None):
    from .qualification import validate_live_result
    boundary();row=c.read_bound(item,boundary);schedule.validate_spec(spec)
    c.require(row['schema']=='cycle2_live_move_v1' and row['spec']==spec and row['ply']==ply
        and row['before']==before,'Exact contiguous prospective move')
    state=decode_training_snapshot(before);actor=state.current_player
    model_id=spec['candidate'] if actor==spec['candidate_seat'] else 'larger_r0'
    token=row['dispatch'];clock=read_decision_source(row['source'])
    c.require(row['actor']==actor and row['model_id']==model_id and token['game_id']==spec['game_id']
        and token['ply']==ply and token['before_sha256']==c.digest(before) and token['granted'] is True
        and token['status']=='ACTIVE' and token['decision_seconds']==120. and token['internal_seconds']==119.
        and clock['admission']==token,'Exact once-only original admission and model selection')
    ledger.check_observer(before,row['observer'])
    if clock['status']=='ok':
        validate_live_result(clock['result'],row['observer'],3,plan,model_id=model_id)
        c.require(row['action']==clock['result']['action'] and row['failure'] is None
            and clock['received_perf_counter_ns']/1e9<=token['deadline_monotonic']
            and clock['received_utc']<=token['deadline_utc'],'Timely exact completed action')
        after=ledger.transition(before,row['action']);decode_training_snapshot(after)
        c.require(after==row['after'] and (after['state']['terminal'] or after!=before),'Independent dictionary successor, no deadlock')
        return dict(status='accepted',after=after,action=row['action'],source=row['source'],
            timing=clock['receipt_elapsed_seconds'],model_id=model_id,observer=row['observer'],ply=ply)
    failure=classify_deadline(clock,timeout_evidence=row.get('timeout_evidence'),source=row['source'])
    c.require(row['failure']==failure and row['action'] is None and row['after'] is None,
        'Only a proved full deadline is a loss; no fabricated action or state')
    return dict(status='forfeit',failure=failure,source=row['source'],actor=actor,model_id=model_id,ply=ply)


def verify_game(item,plan,boundary=lambda:None):
    ending=c.read_bound(item,boundary);spec=ending['spec'];schedule.validate_spec(spec)
    c.require(ending['schema']=='cycle2_live_game_v1' and ending['complete'] is True
        and 0<len(ending['moves'])<=2000 and ending['initial']==schedule.initial(spec),
        'Complete exact scheduled game and corrected setup')
    before=ending['initial'];previous=None;sources=[];replays=[];timings=[];failure=None
    for ply,move in enumerate(ending['moves']):
        boundary();c.require(failure is None and not before['state']['terminal'],'No play after terminal outcome')
        row=verify_move(move,plan,spec,before,ply,boundary)
        c.require(row['source']['path'] not in sources,'One saved model response cannot be played twice');sources.append(row['source']['path'])
        if row['status']=='accepted':
            c.require(not(previous=='PASS' and row['action']['action_type']=='PASS'),'No invented deadlock outcome')
            before=row['after'];previous=row['action']['action_type'];timings.append(row['timing']);replays.append(dict(row,move=move))
        else:failure=dict(kind=row['failure'],seat=row['actor'],model_id=row['model_id'],source=row['source'])
    winner=before['state']['winner'] if failure is None else 1-failure['seat']
    reason='natural' if failure is None else 'forfeit'
    c.require(ending['final']==before and ending['reason']==reason and ending['winner']==winner and ending['failure']==failure
        and (type(winner) is int and winner in (0,1) or winner is None)
        and (before['state']['terminal'] if failure is None else not before['state']['terminal']),
        'Only official natural outcome or genuine deadline forfeit')
    points=1 if winner is None else 2 if winner==spec['candidate_seat'] else 0
    c.require(type(ending['candidate_points2']) is int and ending['candidate_points2']==points,
        'Exact candidate score credit')
    return dict(status='passed',game=item,spec=spec,plies=len(ending['moves']),decision_sources=sources,
        candidate_points2=points,reason=reason,failed_decisions=int(failure is not None),timings=timings,
        replay_candidates=replays,independent_transition_oracle='corrected dictionary ledger; no env.step in verifier')
