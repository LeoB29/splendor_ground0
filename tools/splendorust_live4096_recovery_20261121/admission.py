"""Fail-closed recovery inspection and a prospective four-move amendment.

This module cannot run a model, retry a move or launch a recovery. Passing its
tests qualifies only this admission checker; execution still needs a separate
qualified recovery and explicit authorization of the listed clock resets.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[2]
ORIGINAL = ROOT / 'outputs/splendorust_live4096_20261120_02'
PREP = ROOT / 'outputs/splendorust_live4096_recovery_preparation_20261121_01'
FREEZE_SHA = '51e6eb11a3053d3f6b117250ba307222e88027dca77aed5e853adbbeaf50e7ea'
ORIGIN = 1795218401.973923
EXPECTED = ((0, 'g0230', 31, 'request-00003021'),
            (1, 'g0231', 25, 'request-00003279'),
            (2, 'g0229', 34, 'request-00003330'),
            (3, 'g0232', 15, 'request-00003209'))
SCIENTIFIC_KEYS = ('design', 'outcome_rule', 'designated_candidate', 'models_run',
                   'model_manifests', 'checkpoint_bindings', 'control_profiles',
                   'research_profiles', 'initials', 'pair_schedule', 'schedules',
                   'reservation', 'ruleset_id', 'catalogue_sha256', 'turn_contract',
                   'statistical_qualification', 'placement')


def require(value, message):
    if not value:
        raise ValueError('Recovery admission: ' + message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def artifact(path):
    path = Path(path).resolve()
    with path.open('rb') as stream:
        sha = hashlib.file_digest(stream, 'sha256').hexdigest()
    return dict(path=path.relative_to(ROOT).as_posix(), bytes=path.stat().st_size, sha256=sha)


def read(path):
    def unique(pairs):
        out = {}
        for key, value in pairs:
            require(key not in out, 'Duplicate JSON key')
            out[key] = value
        return out
    return json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=unique,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))


def verify_original_item(item):
    require(set(item) == {'path', 'bytes', 'sha256'}, 'Exact original artifact descriptor')
    path = (ROOT / item['path']).resolve()
    require(path.is_relative_to(ORIGINAL.resolve()), 'Original artifact stays in original attempt')
    require(artifact(path) == item, 'Original evidence changed: ' + item['path'])


def map_deadlines(claim, limits, *, utc_now, monotonic_before):
    """Map fixed UTC cutoffs conservatively into this boot's monotonic clock.

    Capture monotonic_before immediately BEFORE utc_now. Never reuse the old
    boot's monotonic origin or grant a fresh 144/192-hour allowance.
    """
    require(claim['unix_origin'] == ORIGIN, 'Original wall-clock origin is immutable')
    require(limits['model_seconds'] == 144 * 3600 and limits['total_seconds'] == 192 * 3600,
            'Original stage allowances are immutable')
    require(all(type(x) in (int, float) and math.isfinite(x)
                for x in (utc_now, monotonic_before)), 'Finite clock anchors')
    require(utc_now >= ORIGIN and monotonic_before >= 0, 'Valid present clock anchors')
    result = dict(original_utc_origin=ORIGIN, utc_anchor=utc_now,
                  monotonic_anchor_before=monotonic_before,
                  mapped_monotonic_origin=monotonic_before - (utc_now - ORIGIN))
    for kind in ('model', 'total'):
        deadline = ORIGIN + limits[kind + '_seconds']
        require(utc_now < deadline, 'Original ' + kind + ' deadline expired')
        result[kind + '_utc_deadline'] = deadline
        result[kind + '_monotonic_deadline'] = monotonic_before + (deadline - utc_now)
    return result


def key(case):
    return case['lane'], case['game'], case['zero_based_ply'], case['request_id']


def ordinary_continuation(case):
    """An unfinished dispatched move is blocked, even if a raw wire result exists.

    This checker has no authenticated-response salvage implementation. Finding
    an unexpected clock or response requires a separate audit, not a Boolean
    field claiming that the original deadline was met.
    """
    require(key(case) in EXPECTED, 'Only the four inspected boundaries are in scope')
    require(case['durable_dispatch']['kind'] == 'dispatch', 'Original dispatched boundary')
    require(case['durable_dispatch']['data']['ply'] == case['zero_based_ply'], 'Exact original ply')
    return dict(allowed=False, reason='Outstanding original dispatch; never silently reset or replay',
                response_salvage_requires_separate_authenticated_clock_audit=True)


def validate_cases(audit):
    require(audit['status'] == 'passed' and audit['original_freeze']['sha256'] == FREEZE_SHA,
            'Passed raw audit of the original freeze')
    cases = audit['cases']
    require(len(cases) == 4 and tuple(key(row) for row in cases) == EXPECTED,
            'Exactly four fixed original decisions, no duplicate or replacement')
    for row in cases:
        require(not ordinary_continuation(row)['allowed'], 'Original no-retry policy remains enforced')
        require(row['response_artifacts_present'] == [] and
                row['outcome'] == 'interrupted_without_completed_response_or_receipt_clock' and
                row['can_resume_without_retry'] is False and row['not_a_confirmed_timeout'] is True,
                'No response salvage or invented timeout verdict')
        previous = f"request-{int(row['request_id'].split('-')[1]) - 1:08d}"
        require(row['wire']['last_request_id'] == row['clock_events']['last_request_id'] ==
                row['forensic']['last_request_id'] == previous, 'All three streams stop at preceding move')
    return cases


def amendment(plan, claim, audit, *, utc_now, monotonic_before):
    cases = validate_cases(audit)
    clocks = map_deadlines(claim, plan['limits'], utc_now=utc_now, monotonic_before=monotonic_before)
    retry_list = [dict(lane=row['lane'], game=row['game'], zero_based_ply=row['zero_based_ply'],
                       original_request_id=row['request_id'], original_journal=row['journal'],
                       original_input=row['input'], original_dispatch_sha256=digest(row['durable_dispatch']),
                       new_attempt=2, maximum_new_attempts=1, external_seconds=120,
                       internal_seconds=119) for row in cases]
    return dict(schema='live4096_four_move_amendment_proposal_v1', status='prepared_not_authorized',
                original_freeze=audit['original_freeze'], original_attempt_status='incomplete_preserved',
                continuation_label='amended_recovered_benchmark', eligible_retries=retry_list,
                completed_games_preserved=229, maximum_original_games=3600, scheduled_look_games=400,
                original_scientific_bindings={k:deepcopy(plan[k]) for k in SCIENTIFIC_KEYS},
                original_limits=deepcopy(plan['limits']), original_utc_origin=ORIGIN,
                original_model_utc_deadline=clocks['model_utc_deadline'],
                original_total_utc_deadline=clocks['total_utc_deadline'],
                permitted_changes=['One disclosed new attempt for each listed interrupted move',
                                   'New process ownership and monotonic clock mapping after reboot'],
                forbidden_changes=['Completed game replay as new evidence', 'Game replacement or resampling',
                                   'Other failed or interrupted move retries', 'Player/rule/sample/threshold changes',
                                   'Deadline extensions', 'Changes to original evidence'],
                requires_explicit_four_move_retry_authorization=True,
                requires_separate_execution_qualification=True, model_calls=0, launched=False)


def validate_retry_authorization(proposal, authorization, previously_claimed):
    """Validate policy permission only; does not grant execution qualification."""
    require(authorization is not None and authorization.get('explicit_four_move_retries') is True,
            'Explicit four-move clock-reset exception is required')
    require(authorization.get('proposal_sha256') == digest(proposal), 'Permission binds this exact proposal')
    wanted = [(r['lane'], r['game'], r['zero_based_ply'], r['original_request_id'])
              for r in proposal['eligible_retries']]
    require(wanted == list(EXPECTED), 'No unlisted or duplicate retry')
    require(authorization.get('eligible_retries') == proposal['eligible_retries'], 'Exact permitted move set')
    require(previously_claimed == [], 'A retry claim already exists; never retry the retry')
    return dict(policy_permission=True, execution_qualified=False, launch_authorized=False)


def save(path, value):
    path = Path(path).resolve()
    require(path.is_relative_to((PREP / 'admission').resolve()), 'Separate admission outputs only')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        stream.write(canonical(value) + '\n')
    return artifact(path)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--output-name', default='inspection01')
    args = parser.parse_args()
    require(args.output_name.isalnum(), 'Simple output name')
    from tools.future_training_rules_20261021 import verify_runtime_sources
    sources = verify_runtime_sources()
    plan_path = ORIGINAL / 'freeze.json'; claim_path = ORIGINAL / 'claim.json'
    require(artifact(plan_path)['sha256'] == FREEZE_SHA, 'Original freeze unchanged')
    plan, claim = read(plan_path), read(claim_path)
    require(claim['plan'] == artifact(plan_path), 'Original claim binds exact freeze')
    require(sources == plan['corrected_source_receipt'], 'Corrected runtime sources unchanged')
    audit_path = PREP / 'inspection/raw_audit.json'; audit = read(audit_path)
    for row in validate_cases(audit):
        verify_original_item(row['journal']); verify_original_item(row['input'])
    before = time.monotonic(); utc = time.time()
    proposal = amendment(plan, claim, audit, utc_now=utc, monotonic_before=before)
    folder = PREP / 'admission' / args.output_name
    item = save(folder / 'amendment_proposal.json', proposal)
    report = dict(status='passed_blocked_as_required', ordinary_continuation_allowed=False,
                  blocker='Four original dispatched moves have no accepted response and cannot be retried under frozen policy',
                  raw_audit=artifact(audit_path), original_claim=artifact(claim_path), proposal=item,
                  tested_component='Recovery admission checker only; not a qualified execution runner',
                  clock_mapping=map_deadlines(claim, plan['limits'], utc_now=utc, monotonic_before=before),
                  original_deadlines_unchanged=True, source=artifact(Path(__file__)),
                  runtime_sources=sources, model_calls=0, games_run=0, launched=False,
                  observed_utc=datetime.now(timezone.utc).isoformat())
    save(folder / 'result.json', report)
    print(canonical(dict(status=report['status'], output=str(folder), models=0, games=0)))


if __name__ == '__main__':
    main()
