"""Import the passed 1,200-game boundary without repeating its packet audits.

The frozen predecessor actually passed its ledger, wire, forensic and replay
audits. This importer verifies their bound receipts, completed population,
source partition, clocks, worker exits and all three scheduled looks. It does
not claim a fresh integrity check of the historical raw packets. The eventual
acceptance worker must check the complete retained raw archive separately.
Neither importing nor loading this receipt authorizes an interrupted retry.
"""
from pathlib import Path
import argparse
import gzip
import hashlib
import json
import os
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / 'outputs/splendorust_live4096_resume2_20261122_01'
PREP = ROOT / 'outputs/splendorust_live4096_reboot_recovery_20261123_01'
FREEZE = '5bca0e8a48c26ab6cd0389bcfe6e0b207a0260bc7b3c532c2a7c6e69830ac785'
ORIGIN = 1795218401.973923
MODEL_DEADLINE = ORIGIN + 144 * 3600
TOTAL_DEADLINE = ORIGIN + 192 * 3600
SCHEMA = 'live4096_verified1200_semantic_reuse_v1'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def unique(pairs):
    value = {}
    for key, child in pairs:
        require(key not in value, 'Duplicate JSON key')
        value[key] = child
    return value


def path_for(relative):
    from tools.splendorust_future_pause_20261122.receipts import safe_path
    return safe_path(ROOT, relative)


def artifact(path):
    path = Path(path).absolute()
    relative = path.relative_to(ROOT).as_posix()
    from tools.splendorust_future_pause_20261122.receipts import artifact as checked
    return checked(ROOT, relative)


def read_bound(item, boundary=lambda: None):
    boundary()
    from tools.splendorust_future_pause_20261122.receipts import verify_artifact
    verify_artifact(ROOT, item)
    path = path_for(item['path'])
    raw = gzip.decompress(path.read_bytes()) if path.suffix == '.gz' else path.read_bytes()
    return json.loads(raw, object_pairs_hook=unique,
                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError('Nonfinite JSON field')))


def save_once(path, value):
    path = Path(path)
    require(path.absolute().is_relative_to(PREP), 'Separate recovery preparation output only')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(canonical(value) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    return artifact(path)


def validate_checkpoint(stage_item, replay_item, look_item, stage, replay, look, block):
    require(type(block) is int and block in (0, 1, 2), 'Exactly three completed checkpoint blocks')
    require(stage['status'] == 'passed' and stage['stage'] == 'main' and stage['block'] == block,
            'Passed main stage at the exact boundary')
    indices = [row['spec']['game_index'] for row in stage['ordered_games']]
    require(indices == list(range(400 * block, 400 * (block + 1))), 'Complete ordered 400-game prefix')
    require(replay['status'] == 'passed' and replay['request']['kind'] == replay['request']['mode'] == 'replay',
            'Passed mandatory replay role')
    expected = [row['game'] for row in stage['ordered_games']
                if row['spec']['pair_index'] in (block * 200, block * 200 + 1)]
    require(len(expected) == 4 and replay['request']['games'] == expected, 'Exact four prospective full-game replays')
    require(look['status'] == 'passed' and look['look_pairs'] == (block + 1) * 200 and
            look['preceding_stage'] == stage_item and look['preceding_serial_replays'] == replay_item and
            look['analysis']['decision']['stop'] is False, 'Reuse cannot bypass a stopping decision or checkpoint binding')
    require(look['independent_arithmetic_check']['status'] == 'passed', 'Prior independent arithmetic passed')
    return True


def validate_result(result):
    require(result['schema'] == SCHEMA and result['status'] == 'passed_qualified_checkpoint_reuse',
            'Only a qualified verified1200 import')
    require(result['original_plan']['path'] == (OLD / 'freeze.json').relative_to(ROOT).as_posix() and
            result['original_plan']['sha256'] == FREEZE, 'Exact frozen predecessor')
    require(result['blocks'] == [0, 1, 2] and result['games_reused'] == 1200 and
            result['whole_game_replays_reused'] == 12 and
            len(result['stage_proofs']) == len(result['replay_proofs']) == len(result['looks']) == 3,
            'Complete three-stage, twelve-replay checkpoint inventory')
    require(result['prior_root_clean_exit_claimed'] is False and result['models_run'] == result['new_games_run'] == 0 and
            result['new_retry_authorizations'] == 0 and result['prior_consumed_retry_exceptions'] == 8,
            'Honest interruption, no new decisions or retry authorization')
    require(result['previously_verified_evidence_reused'] is True and result['raw_archive_rehashed'] is False and
            result['final_integrity_required'] is True and result['scientific_acceptance_granted'] is False,
            'Semantic reuse must retain final raw-integrity and scientific obligations')
    require(result['original_model_utc_deadline'] == MODEL_DEADLINE and
            result['original_total_utc_deadline'] == TOTAL_DEADLINE, 'Original absolute deadlines')
    require(type(result['accepted_decisions']) is int and result['accepted_decisions'] > 1200,
            'Exact nonempty accepted decision inventory')
    return True


def validate_data(result, data):
    require(data['status'] == 'passed' and len(data['original_games']) == 1200 and
            [g['spec']['game_index'] for g in data['original_games']] == list(range(1200)),
            'All and only 1,200 original endings, in schedule order')
    require([p['receipt'] for p in data['stage_proofs']] == result['stage_proofs'] and
            [p['receipt'] for p in data['replay_proofs']] == result['replay_proofs'], 'Exact reused proof chain')
    sources = data['decision_sources']
    require(len(sources) == len(set(sources)) == result['accepted_decisions'] and
            sources == sorted(sources) and digest(sources) == result['decision_sources_sha256'],
            'Complete exclusive accepted source inventory')
    records = data['records']
    require([r['source']['path'] for r in records] == sources and
            digest(records) == result['accepted_records_sha256'], 'Exact original clock/source map')
    require(all(type(r['receipt_elapsed_seconds']) in (int, float) and
                0 <= r['receipt_elapsed_seconds'] <= 120 for r in records), 'No rewritten or extended accepted clocks')
    require(sum(g['plies'] for s in data['stage_proofs'] for g in s['games']) == len(sources),
            'Every retained playing decision belongs to exactly one ending')
    return True


def load_verified(item, boundary=lambda: None):
    """Fast startup; ``item`` must be externally bound by the new frozen plan.

    Returns the inherited portion of the old recovery-gate interface. A separate
    audit must add the 342 completed block3 games and the four unfinished states.
    """
    result = read_bound(item, boundary)
    validate_result(result)
    require(result['source'] == artifact(__file__), 'Qualified importer source unchanged')
    plan = read_bound(result['original_plan'], boundary)
    require(plan['limits']['model_seconds'] == 144 * 3600 and plan['limits']['total_seconds'] == 192 * 3600,
            'Original unextended study resource limits')
    # Recheck compact anchor records, never recurse through the old archive gate.
    for binding in result['anchors']:
        read_bound(binding, boundary)
    data = read_bound(result['proof_data'], boundary)
    validate_data(result, data)
    paths = data['decision_sources']
    timings = [row['receipt_elapsed_seconds'] for row in data['records']]
    return dict(status='passed', original_games=data['original_games'],
                inherited_stages=result['stage_proofs'], inherited_replays=result['replay_proofs'],
                inherited_looks=result['looks'], inherited_stage_proofs=data['stage_proofs'],
                inherited_replay_proofs=data['replay_proofs'], inherited_executions=data['executions'],
                inherited_decision_sources=paths, inherited_timings=timings,
                completed_decision_sources=paths, completed_timings=timings,
                records=data['records'], checkpoint_reuse=item,
                previously_verified_evidence_reused=True, raw_archive_rehashed=False,
                final_integrity_required=True, scientific_acceptance_granted=False,
                prior_disclosed_retries=8, new_disclosed_retries=0,
                prior_root_clean_exit_claimed=False, archive_obligations=result['archive_obligations'])


def audit(output=None, *, seconds=1800):
    """Bounded, saved-only importer. No models, launch, raw packet audits or retry."""
    from tools.future_training_rules_20261021 import verify_runtime_sources
    runtime_sources = verify_runtime_sources()  # Once at this evaluator's startup.
    from tools.splendorust_live4096_resume2_20261122 import acceptance as pa, common as pc, schedule, sequential
    from tools.splendorust_live4096_resume2_20261122.live import verifier
    from tools.splendorust_search_scale_20261024.audit import check_clock
    start = time.monotonic()
    output = Path(output or PREP / 'checkpoints' / 'import01').absolute()
    require(output.is_relative_to(PREP) and not output.exists(), 'Fresh separate import output')
    output.mkdir(parents=True, exist_ok=False)
    anchors = {}
    final_obligations = {}
    def boundary():
        require(time.monotonic() - start < seconds and time.time() < TOTAL_DEADLINE,
                'Bounded checkpoint import inside original total deadline')
    def bound(item, *, anchor=False):
        value = read_bound(item, boundary)
        final_obligations[item['path']] = item
        if anchor:
            anchors[item['path']] = item
        return value
    def remember(item):
        previous = final_obligations.get(item['path'])
        require(previous is None or previous == item, 'Conflicting retained artifact descriptor')
        final_obligations[item['path']] = item
    try:
        plan_item = artifact(OLD / 'freeze.json')
        require(plan_item['sha256'] == FREEZE, 'Exact already qualified predecessor freeze')
        plan = bound(plan_item, anchor=True)
        require(runtime_sources == plan['corrected_source_receipt'], 'Exact corrected rules runtime')
        # Executable/model inputs are cheap, immutable bindings; raw archives are
        # excluded from this source verification and covered at final integrity.
        pc.verify(plan['worker_inputs'], boundary)
        inherited = bound(plan['recovery']['inherited_audit'], anchor=True)
        require(inherited['status'] == 'passed_qualified_checkpoint_reuse' and inherited['blocks'] == [0, 1] and
                inherited['games_reused'] == 800 and inherited['whole_game_replays_reused'] == 8 and
                inherited['prior_root_clean_exit_claimed'] is False, 'Passed inherited800 checkpoint receipt')
        inherited_data = bound(inherited['proof_data'])
        require(inherited_data['status'] == 'passed' and len(inherited_data['original_games']) == 800 and
                [r['spec']['game_index'] for r in inherited_data['original_games']] == list(range(800)) and
                inherited_data['decision_sources'] == sorted(inherited_data['decision_sources']) and
                digest(inherited_data['decision_sources']) == inherited['decision_sources_sha256'],
                'Exact prior800 population and source seal')
        stages = list(inherited_data['stage_proofs'])
        replays = list(inherited_data['replay_proofs'])
        looks = list(inherited['looks'])
        executions = list(inherited_data['executions'])
        games = list(inherited_data['original_games'])
        records = {r['source']['path']: r for r in inherited_data['records']}
        require(len(records) == len(inherited_data['records']) == inherited['accepted_decisions'] and
                sorted(records) == inherited_data['decision_sources'], 'Prior800 exact unique accepted records')
        services_old = bound(plan['recovery']['service_audit'], anchor=True)
        accepted = bound(services_old['accepted_records'])
        old_records = {r['source']['path']: r for r in accepted['records']}
        require(accepted['status'] == 'passed' and len(old_records) == len(accepted['records']) == 8092 and
                not set(old_records).intersection(records), 'Exact separate earlier block2 service inventory')
        completed = bound(plan['recovery']['completed_audit'], anchor=True)
        prefix = bound(plan['recovery']['prefix_audit'], anchor=True)
        require(completed['status'] == prefix['status'] == 'passed' and completed['games_verified'] == 144 and
                completed['decisions_verified'] == 8000 and prefix['completed_prefix_decisions'] == 92,
                'Passed144-ending and92-prefix evidence')
        old_completed = []
        for expected_index, item in zip(range(800, 944), completed['game_proofs'], strict=True):
            proof = bound(item)
            require(proof['game_index'] == expected_index, 'Ordered preserved144 proof')
            old_completed.extend(proof['decision_sources'])
        prefix_by_index = {}
        for item in prefix['prefix_proofs']:
            proof = bound(item)
            prefix_by_index[proof['game_index']] = [r['path'] for r in proof['decision_sources']]
        old_prefix = [p for paths in prefix_by_index.values() for p in paths]
        require(len(old_completed) == len(set(old_completed)) == 8000 and len(old_prefix) == len(set(old_prefix)) == 92 and
                not set(old_completed).intersection(old_prefix) and set(old_completed + old_prefix) == set(old_records),
                'Complete exclusive144-ending / four-prefix partition')
        records.update(old_records)
        stage_item = artifact(OLD / 'blocks/b02/stage_receipt.json')
        replay_item = artifact(OLD / 'replays/b02/serial_stage_receipt.json')
        look_item = artifact(OLD / 'looks/look0600.json')
        stage = bound(stage_item, anchor=True)
        replay = bound(replay_item, anchor=True)
        look = bound(look_item, anchor=True)
        validate_checkpoint(stage_item, replay_item, look_item, stage, replay, look, 2)
        require(stage['schema'] == 'recovered_live4096_stage_v2' and len(stage['original_games']) == 144 and
                len(stage['new_games']) == 256 and [x['lane'] for x in stage['executions']] == [0, 1, 2, 3],
                'Exact qualified second-recovery stage')

        def closed_services(payload, role):
            audits = bound(payload['service_audit'])
            require(len(audits) == len(payload['services']), 'One bound audit per service')
            local = {}
            for exit_item, proof in zip(payload['services'], audits, strict=True):
                ending = bound(exit_item)
                require(proof['status'] == 'passed' and proof['actual_exit'] == exit_item and
                        ending['status'] == 'passed' and ending['exit_code'] == 0 and ending['error'] is None and
                        ending['failed_clock'] is None and ending['exact_owned_absence'] is True and
                        ending['role'] == role and ending['plan'] == plan_item and ending['freeze_sha256'] == FREEZE,
                        'Previously verified successful service lifetime and exact freeze')
                for identity in [ending['identity'], *ending['owned_identities']]:
                    require(not pc.exact_alive(identity), 'Successful predecessor service identity remains absent')
                for descriptor in proof['evidence']:
                    remember(descriptor)
                shared = bound(ending['shared_records'])
                require(shared['proof']['both_original_gzip_byte_streams_exact'] is True and
                        shared['links'] == ending['requests'] and shared['requests'] == proof['requests'] and
                        proof['forensics']['status'] == 'passed' and proof['forensics']['gzip_complete'] is True and
                        not proof['forensics']['failed_tail_events'], 'Passed complete prior wire/forensic audit retained')
                event_path = path_for(exit_item['path']).parent / 'transport/events.jsonl'
                event_item = artifact(event_path)
                remember(event_item)
                with event_path.open(encoding='utf-8') as stream:
                    events = [json.loads(line, object_pairs_hook=unique) for line in stream]
                require(len(events) == len(ending['requests']), 'Exact contiguous original clock log')
                for ordinal, (link_item, event) in enumerate(zip(ending['requests'], events, strict=True), 1):
                    link = bound(link_item)
                    request_id = f'request-{ordinal:08d}'
                    require(link['request_id'] == event['request_id'] == request_id, 'Ordered bound request identity')
                    # This legacy checkpoint did not seal events.jsonl itself.
                    # Authenticate each bound compressed clock once at import;
                    # startup subsequently reuses the sealed timing map.
                    raw_clock = bound(link['source'])
                    require(event == {k: v for k, v in raw_clock.items() if k != 'result'},
                            'Compact clock log exactly equals the authenticated original source')
                    check_clock(event, limit=300 if ordinal == 1 else 120)
                    require(event['status'] == 'ok' and event['deadline_seconds'] == (300 if ordinal == 1 else 120),
                            'Exact original successful complete-response clock')
                    remember(link['source']); remember(link['input'])
                    if ordinal == 1:
                        continue
                    path = link['source']['path']
                    require(path not in local, 'Service source used exactly once')
                    local[path] = dict(source=link['source'], request_id=request_id,
                                       receipt_elapsed_seconds=event['receipt_elapsed_seconds'],
                                       result_sha256=link['result_sha256'])
            return local

        lane_proofs = []
        lane_executions = []
        stage_sources = list(old_completed)
        for row, published in zip(stage['executions'], stage['lanes'], strict=True):
            checked = pa.verify_execution(row['execution'], plan, expected_request=row['request'],
                                          expected_module=pc.PACKAGE + '.live.worker', boundary=boundary)
            payload = checked['payload']
            require(payload == published and payload['lane'] == row['lane'] and payload['recovery_lane'] is True and
                    bound(payload['receipt']) == {k: v for k, v in payload.items() if k != 'receipt'},
                    'Exact prior actual lane and saved receipt')
            local_records = closed_services(payload, 'main')
            require(not set(local_records).intersection(records), 'No source reused across generations/lanes')
            records.update(local_records)
            paths = []
            for game in payload['games']:
                ending = bound(game['game'])
                require(ending['complete'] is True and ending['spec'] == game['spec'] and ending['failure'] is None,
                        'Exact completed original game, no lost failed decision')
                remember(ending['journal']); remember(ending['initial'])
                moves = [e['data']['source']['path'] for e in verifier.journal_rows(ending['journal']) if e['kind'] == 'response']
                old_paths = prefix_by_index.get(ending['spec']['game_index'], [])
                require(bool(old_paths) == ('recovery_prefix' in ending), 'Exactly four inherited92 prefixes')
                joined = old_paths + moves
                require(len(joined) == len(set(joined)) == ending['plies'] and all(p in records for p in joined),
                        'Every completed game move has its original accepted clock')
                paths.extend(joined)
            require(len(paths) == len(set(paths)) and set(paths) - set(old_prefix) == set(local_records),
                    'Every and only actual lane response belongs to one played decision')
            require(not set(stage_sources).intersection(paths), 'Exclusive complete block2 playing sources')
            stage_sources.extend(paths)
            lane_proofs.append(dict(status='passed', games=len(payload['games']), decisions=len(paths),
                timings=[records[p]['receipt_elapsed_seconds'] for p in paths], failed_decisions=0,
                decision_sources=sorted(paths), new_decision_sources=sorted(local_records),
                game_artifacts=[r['game'] for r in payload['games']], audit_reused=True))
            lane_executions.append(checked['execution']); executions.append(row['execution'])
        stage_games = []
        for row in stage['ordered_games']:
            ending = bound(row['game'])
            require(ending['complete'] is True and ending['spec'] == row['spec'] and ending['failure'] is None,
                    'Exact unchanged ordered complete game')
            stage_games.append(dict(spec=ending['spec'], game=row['game'], candidate_points2=ending['candidate_points2'],
                                    plies=ending['plies'], reason=ending['reason']))
        require(len(stage_sources) == sum(g['plies'] for g in stage_games), 'All400-game decisions included exactly once')
        stages.append(dict(stage='main', block=2, games=stage_games, receipt=stage_item,
            executions=[r['execution'] for r in stage['executions']],
            monotonic_start=min(e['monotonic_start'] for e in lane_executions),
            monotonic_end=max(e['monotonic_end'] for e in lane_executions),
            unix_start=min(e['unix_start'] for e in lane_executions), unix_end=max(e['unix_end'] for e in lane_executions),
            proof=dict(status='passed', games=400, ordered_games=stage['ordered_games'], lane_proofs=lane_proofs,
                       original_completed_timings=[records[p]['receipt_elapsed_seconds'] for p in old_completed],
                       decision_sources=stage_sources, qualified_prior_audit_reused=True)))
        games.extend(stage['ordered_games'])
        checked = pa.verify_execution(replay['execution'], plan, expected_request=replay['request'],
                                      expected_module=pc.PACKAGE + '.live.worker', boundary=boundary)
        payload = checked['payload']
        require(payload == replay['payload'] and bound(payload['receipt']) == {k: v for k, v in payload.items() if k != 'receipt'},
                'Exact successful serial replay receipt')
        replay_records = closed_services(payload, 'replay')
        proof = bound(payload['replay_proof'], anchor=True)
        require(proof['status'] == 'passed' and proof['games'] == 4 and
                proof['actions_root_visits_root_value_bytes_and_full_results'] is True and
                proof['terminal_outcomes_exact'] is True, 'Four full exact scientific trajectory replays passed')
        replay_paths = []
        for original, row, check in zip(replay['request']['games'], payload['replayed'], proof['checks'], strict=True):
            saved = bound(row['replay'])
            require(row['original'] == original == check['original'] and check['replay'] == row['replay'] and check['exact'] is True,
                    'Each mandatory replay retains exact original and proof')
            replay_paths.extend(move['source']['path'] for move in saved['moves'])
        require(len(replay_paths) == len(set(replay_paths)) == proof['exact_decisions'] and
                set(replay_paths) == set(replay_records) and not set(replay_paths).intersection(records),
                'Exact exclusive scientific replay source population')
        ex = checked['execution']
        require(stages[-1]['unix_end'] <= ex['unix_start'] and replays[-1]['unix_end'] <= stages[-1]['unix_start'],
                'Original complete block/replay barriers')
        replays.append(dict(receipt=replay_item, execution=replay['execution'], proof=proof,
                            monotonic_end=ex['monotonic_end'], unix_end=ex['unix_end'], qualified_prior_audit_reused=True))
        executions.append(replay['execution']); looks.append(look_item)
        descriptors = schedule.pair_descriptors('main')
        calibration = bound(plan['statistical_qualification'], anchor=True)
        for block in range(3):
            boundary()
            stage_doc = bound(stages[block]['receipt'], anchor=True)
            replay_doc = bound(replays[block]['receipt'], anchor=True)
            look_doc = bound(looks[block], anchor=True)
            validate_checkpoint(stages[block]['receipt'], replays[block]['receipt'], looks[block], stage_doc, replay_doc, look_doc, block)
            require([r['spec'] for r in stage_doc['ordered_games']] == schedule.stage_specs('main', block),
                    'Unchanged exact prospective game schedule')
            pairs = pa.pair_records([g for s in stages[:block + 1] for g in s['games']], descriptors)
            arithmetic = sequential.verify_ordered(descriptors, pairs, calibration, (block + 1) * 200, look_doc['analysis'])
            require(look_doc['completed'] == pairs and look_doc['independent_arithmetic_check'] == arithmetic,
                    'Independently reconstructed exact scheduled arithmetic')
        all_sources = inherited_data['decision_sources'] + stage_sources
        require(len(all_sources) == len(set(all_sources)) == len(records), 'Every playing source appears once across all1200 games')
        ordered_records = [records[p] for p in sorted(all_sources)]
        for record in ordered_records:
            remember(record['source'])
        data = dict(status='passed', stage_proofs=stages, replay_proofs=replays, original_games=games,
                    records=ordered_records, decision_sources=sorted(all_sources), executions=executions)
        proof_item = save_once(output / 'proof_data.json', data)
        obligations_item = save_once(output / 'retained_artifacts.json', dict(status='manifest_only_not_freshly_verified',
            artifacts=sorted(final_obligations.values(), key=lambda r: r['path']),
            inherited_preservation=plan['recovery']['preservation'],
            ancestor_recovery=inherited['inherited_archive'], full_archive_integrity_required=True,
            exhaustive_predecessor_inventory=False,
            remaining='The descriptor subset is not a complete original-output inventory. Final acceptance must separately check complete retained predecessor archives, including failures, and all new work.'))
        result = dict(schema=SCHEMA, status='passed_qualified_checkpoint_reuse', source=artifact(__file__),
            original_plan=plan_item, blocks=[0, 1, 2], games_reused=1200, whole_game_replays_reused=12,
            stage_proofs=[s['receipt'] for s in stages], replay_proofs=[r['receipt'] for r in replays], looks=looks,
            proof_data=proof_item, anchors=sorted(anchors.values(), key=lambda r: r['path']), archive_obligations=obligations_item,
            accepted_decisions=len(all_sources), decision_sources_sha256=digest(sorted(all_sources)),
            accepted_records_sha256=digest(ordered_records), models_run=0, new_games_run=0, new_retry_authorizations=0,
            prior_consumed_retry_exceptions=8, prior_root_clean_exit_claimed=False,
            previously_verified_evidence_reused=True, raw_archive_rehashed=False, final_integrity_required=True,
            scientific_acceptance_granted=False, original_model_utc_deadline=MODEL_DEADLINE,
            original_total_utc_deadline=TOTAL_DEADLINE, elapsed_seconds=time.monotonic() - start,
            reuse_contract='Prior passed ledger, forensic and replay semantics reused; ownership, source partitions and all three looks checked. New block2 compressed clocks authenticated once to seal the legacy timing map, with no model/result recomputation. Full retained raw-archive integrity remains required before scientific acceptance.')
        validate_result(result); validate_data(result, data)
        save_once(output / 'result.json', result)
        return result
    except BaseException:
        save_once(output / 'failure.json', dict(status='failed', error=traceback.format_exc(), models_run=0,
                  new_games_run=0, original_evidence_untouched=True))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default=str(PREP / 'checkpoints' / 'import01'))
    parser.add_argument('--seconds', type=float, default=1800)
    args = parser.parse_args()
    result = audit(args.output, seconds=args.seconds)
    print(canonical({key: result[key] for key in ('status', 'games_reused', 'accepted_decisions', 'elapsed_seconds')}))
