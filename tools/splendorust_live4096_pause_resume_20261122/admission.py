"""Saved-only second-amendment proposal; no execution or process-control path.

Passing admission authorizes only consideration of the exact proposal. A new
qualified execution implementation, independent review and freeze remain needed.
"""
from copy import deepcopy
from datetime import datetime, timezone
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/splendorust_live4096_resume_20261121_01'
ORIGINAL = ROOT / 'outputs/splendorust_live4096_20261120_02'
PAUSE = ROOT / 'outputs/splendorust_live4096_user_pause_20261122_125744'
PREP = ROOT / 'outputs/splendorust_live4096_pause_resume_preparation_20261122_01'
FREEZE_SHA = '3f92822b88dae527fd08ff10626a4b0d276509c1c0136819774d12fee2863d66'
ORIGIN = 1795218401.973923
MODEL_DEADLINE = ORIGIN + 144*3600
TOTAL_DEADLINE = ORIGIN + 192*3600
EXPECTED = ((0, 947, 13, 'request-00001953'), (1, 944, 30, 'request-00002050'),
            (2, 945, 26, 'request-00002072'), (3, 946, 23, 'request-00002025'))
SCIENCE = ('design', 'outcome_rule', 'designated_candidate', 'models_run', 'model_manifests',
           'checkpoint_bindings', 'control_profiles', 'research_profiles', 'initials',
           'pair_schedule', 'schedules', 'reservation', 'ruleset_id', 'catalogue_sha256',
           'turn_contract', 'statistical_qualification', 'placement', 'topology')


def require(value, message):
    if not value:
        raise ValueError('Pause recovery admission: ' + message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def read(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, 'Duplicate JSON field')
            result[key] = value
        return result
    path = Path(path)
    raw = gzip.open(path, 'rb').read() if path.suffix == '.gz' else path.read_bytes()
    return json.loads(raw, object_pairs_hook=unique,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))


def artifact(path):
    path = Path(path).resolve()
    require(path.is_relative_to(ROOT), 'Evidence remains inside the workspace')
    with path.open('rb') as stream:
        sha = hashlib.file_digest(stream, 'sha256').hexdigest()
    return dict(path=path.relative_to(ROOT).as_posix(), bytes=path.stat().st_size, sha256=sha)


def verify(item):
    require(set(item) == {'path', 'bytes', 'sha256'}, 'Exact artifact descriptor')
    require(artifact(ROOT/item['path']) == item, 'Saved artifact changed: '+item['path'])


def tail(path):
    """Observe <=1MiB; do not hash or scan multi-hundred-MB live wire streams."""
    with path.open('rb') as stream:
        stream.seek(0, 2); size = stream.tell()
        stream.seek(max(0, size-1024*1024)); raw = stream.read()
    require(raw.endswith(b'\n'), 'No unterminated current wire/event tail')
    last = raw.splitlines()[-1]
    row = json.loads(last)
    return dict(path=path.relative_to(ROOT).as_posix(), bytes=size,
                final_line_sha256=hashlib.sha256(last).hexdigest(),
                last_request_id=row.get('request_id'))


def inspect():
    freeze = artifact(OUT/'freeze.json'); require(freeze['sha256'] == FREEZE_SHA, 'Pinned current freeze')
    plan = read(OUT/'freeze.json'); claim = read(OUT/'claim.json')
    require(claim['plan'] == freeze and claim['unix_origin'] == ORIGIN, 'Original clock and current plan')
    require(claim['clock_mapping']['model_utc_deadline'] == MODEL_DEADLINE and
            claim['clock_mapping']['total_utc_deadline'] == TOTAL_DEADLINE, 'Original absolute cutoffs')
    require(plan['limits']['model_seconds'] == 144*3600 and
            plan['limits']['total_seconds'] == 192*3600, 'No wider stage allowances')
    pause = read(PAUSE/'pause.json'); native = read(PAUSE/'native_verification.json')
    require(pause['original_deadlines_unchanged'] and pause['no_move_clock_reset'], 'Pause changed no clock')
    require(native['status'] == 'paused_verified' and not native['errors'], 'Native pause verification')
    completed = []
    for root in (ORIGINAL, OUT):
        for path in sorted((root/'blocks').glob('b*/lane_*/worker/arena/games/g*/result.json')):
            ending = read(path); index = ending['spec']['game_index']
            if root == ORIGINAL and index >= 229:
                continue
            require(ending['complete'] is True, 'Recorded completed ending')
            completed.append(dict(game_index=index, result=artifact(path)))
    completed.sort(key=lambda value: value['game_index'])
    require([value['game_index'] for value in completed] == list(range(944)), 'Exact 944 preserved completed games')
    cases = []; utc_now = time.time(); qpc = time.perf_counter_ns()
    for lane, game, ply, request in EXPECTED:
        worker = OUT/f'blocks/b02/lane_{lane}/worker'
        journal = worker/f'arena/games/g{game:04d}/events.jsonl.gz'
        rows = [json.loads(line) for line in gzip.open(journal, 'rb')]
        previous = None
        for sequence, row in enumerate(rows):
            require(row['sequence'] == sequence and row['previous_sha256'] == previous, 'Journal chain')
            previous = digest(row)
        dispatch = rows[-1]; d = dispatch['data']
        require(dispatch['kind'] == 'dispatch' and len(rows) == 3*ply+1 and
                d['ply'] == ply and d['spec']['game_index'] == game and d['spec']['block'] == 2 and
                d['attempt'] == 1 and d['deadline_seconds'] == 120, 'Exact unanswered original dispatch')
        require(all(rows[3*i]['kind'] == 'dispatch' and rows[3*i+1]['kind'] == 'response' and
                    rows[3*i+2]['kind'] == 'transition' and rows[3*i+2]['data']['completed'] is True
                    for i in range(ply)), 'Saved accepted-prefix shape; full scientific audit still required')
        life = worker/'live/services/life_0000'; input_path = life/f'inputs/{request}.json.gz'
        packet = read(input_path)
        require(packet['request_id'] == request and packet['freeze_sha256'] == FREEZE_SHA and
                packet['payload']['observer'] == d['observer'] and packet['payload']['model_id'] == d['model_id'] and
                packet['payload']['quota'] == 512 and packet['payload']['pool'] == 3, 'Exact pending model input')
        absent = [life/f'transport/{request}.json', life/f'transport/{request}.json.gz',
                  life/f'links/{request}.json', life/'service/decision_timeout.json',
                  journal.parent/'result.json', journal.parent/'failure.json', journal.parent/'deadline_failure.json']
        require(all(not path.exists() for path in absent), 'No completed response or classified failure')
        wire = tail(life/'transport/stdout.log'); events = tail(life/'transport/events.jsonl')
        prior = f'request-{int(request.split("-")[1])-1:08d}'
        require(wire['last_request_id'] == events['last_request_id'] == prior, 'Wire/events end at preceding request')
        elapsed = (qpc-d['dispatched_monotonic_ns'])/1e9
        require(elapsed > 120, 'Original dispatched clock expired')
        cases.append(dict(lane=lane, game_index=game, ply=ply, request_id=request, model_id=d['model_id'],
            spec=d['spec'], dispatch_sha256=digest(dispatch), before_sha256=digest(d['before']),
            observer_sha256=digest(d['observer']), dispatch_utc=d['time'],
            dispatched_perf_counter_ns=d['dispatched_monotonic_ns'], elapsed_at_observation_seconds=elapsed,
            worker_identity=d['identity'], service_identity=packet['identity'], journal=artifact(journal),
            input=artifact(input_path), pending_dispatch_attempt=1, accepted_prefix_plies=ply,
            original_allowance_seconds=120, no_durable_timely_response=True,
            absent_paths=[path.relative_to(ROOT).as_posix() for path in absent], wire_tail=wire, event_tail=events))
    tokens = [artifact(path) for path in sorted((OUT/'retry_tokens').glob('*.json'))]
    require(len(tokens) == 4, 'Preserve exactly four earlier consumed retry tokens')
    return dict(schema='live4096_pause_boundary_audit_v1', status='original_clock_continuation_blocked',
        observed_utc=datetime.fromtimestamp(utc_now, timezone.utc).isoformat(), observed_unix=utc_now,
        observed_perf_counter_ns=qpc, freeze=freeze, claim=artifact(OUT/'claim.json'),
        pause_receipts=[artifact(PAUSE/name) for name in ('before.json','pause.json','verification.json','native_verification.json')],
        pause_unix=pause['time_unix'], original_model_utc_deadline=MODEL_DEADLINE,
        original_total_utc_deadline=TOTAL_DEADLINE, scientific_commitment=digest({key:plan[key] for key in SCIENCE}),
        completed_games=944, completed_inventory=completed, accepted_pending_prefix_plies=sum(x[2] for x in EXPECTED),
        cases=cases, prior_retry_authorization=plan['recovery']['authorization'], prior_consumed_retry_tokens=tokens,
        prior_original_freeze=plan['recovery']['original_plan'], checked_without_models=True,
        no_original_timeout_classification=True, no_new_game_or_model_or_process_action=True,
        limitation='No durable timely response is saved; an in-memory timely stamp before durable logging cannot be ruled out. '
                   'This boundary inspection is not a complete prefix, source, service, or scientific acceptance audit.')


def make_proposal(audit):
    return dict(schema='live4096_second_amendment_proposal_v1', status='user_decision_pending',
        boundary_audit_sha256=digest(audit), freeze=audit['freeze'], scientific_commitment=audit['scientific_commitment'],
        amendment_number=2, eventual_label='twice_amended_recovered_benchmark',
        original_model_utc_deadline=MODEL_DEADLINE, original_total_utc_deadline=TOTAL_DEADLINE,
        pending_cases=[{key:row[key] for key in ('lane','game_index','ply','request_id','model_id','dispatch_sha256',
                       'before_sha256','observer_sha256','journal','input')} for row in audit['cases']],
        retries_per_exact_pending_move=1, fresh_allowance_seconds=120, new_attempt_number=2,
        maximum_new_retries=4, completed_games_preserved=944, accepted_pending_prefix_plies=92,
        original_maximum_games=3600, scheduled_game_barrier=400,
        prior_retry_authorization=audit['prior_retry_authorization'],
        prior_four_consumed_retry_tokens=audit['prior_consumed_retry_tokens'],
        preserve_both_previous_attempts=True, both_previous_attempts_remain_incomplete=True,
        preserve_old_dispatches_and_input_bytes=True, preserve_completed_games_and_prefixes=True,
        no_game_discard_or_replacement=True, no_player_rule_schedule_threshold_or_deadline_changes=True,
        no_additional_retry=True, no_pause_time_subtraction=True, no_fabricated_timeout_losses=True,
        resume_request_is_not_retry_authorization=True, full_execution_qualified=False, launch_authorized=False,
        required_before_execution=['explicit user authorization of these four new clock resets',
            'separate complete recovery implementation with single-use tokens',
            'full saved completed/prefix/source/service evidence audit and preservation',
            'correctness tests and actual qualification without spending these retries',
            'independent review and separate recovery freeze within original global deadlines'])


def admit(proposal, audit, authorization=None, *, now=None):
    """Admit a proposal only; never assert that execution is qualified or launched."""
    require(proposal == make_proposal(audit), 'Proposal differs from exact saved boundary and unchanged policy')
    require(authorization is not None and authorization == dict(schema='explicit_second_retry_authorization_v1',
        author='user', explicit_four_new_clock_resets=True, proposal_sha256=digest(proposal),
        exact_cases=proposal['pending_cases'], fresh_allowance_seconds=120, maximum_new_retries=4),
        'Explicit exact four-move exception is required; resume alone is insufficient')
    require((time.time() if now is None else now) < MODEL_DEADLINE, 'Original model deadline expired')
    require(audit['no_original_timeout_classification'] and audit['completed_games'] == 944 and
            audit['accepted_pending_prefix_plies'] == 92, 'Preserved boundary without invented timeout')
    require(tuple((x['lane'],x['game_index'],x['ply'],x['request_id']) for x in audit['cases']) == EXPECTED,
            'Only the four exact interrupted moves')
    require(all(row['elapsed_at_observation_seconds'] > 120 and row['no_durable_timely_response'] and
                row['original_allowance_seconds'] == 120 for row in audit['cases']), 'Original expired unchanged clocks')
    for item in [audit['freeze'],audit['claim'],audit['prior_original_freeze'],audit['prior_retry_authorization'],
                 *audit['pause_receipts'],*audit['prior_consumed_retry_tokens'],
                 *[row[key] for row in audit['cases'] for key in ('journal','input')]]:
        verify(item)
    for row in audit['cases']:
        require(all(not (ROOT/name).exists() for name in row['absent_paths']), 'Pending boundary changed')
        for key in ('wire_tail','event_tail'):
            require(tail(ROOT/row[key]['path']) == row[key], 'Pending wire/event boundary changed')
    return dict(status='exact_proposal_only_admitted', proposal_sha256=digest(proposal),
                full_execution_qualified=False, launch_authorized=False, models_called=0)


def save(path, value):
    path = Path(path).resolve(); require(path.is_relative_to(PREP), 'Only separate preparation receipts may be written')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+'\n')
    return artifact(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--folder', default='admission01'); args = parser.parse_args()
    audit = inspect(); proposal = make_proposal(audit)
    print(canonical(dict(boundary=save(PREP/args.folder/'boundary_audit.json', audit),
                         proposal=save(PREP/args.folder/'amendment_proposal.json', proposal))))
