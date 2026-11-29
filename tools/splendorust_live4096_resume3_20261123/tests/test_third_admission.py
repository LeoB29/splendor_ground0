"""Independent model-free checks of the exact user-approved third amendment.

Only compact frozen plans, boundary/authorization receipts and eight token files
are read. No raw archive, model, game, process mutation or historical write.
"""
from copy import deepcopy

import pytest

from tools.splendorust_live4096_resume3_20261123 import admission as a, common as c, continuity as k


@pytest.fixture(scope='module')
def saved():
    raw = c.read(a.RAW)
    proposal = c.read(c.PREP / 'amendment_proposal.json')
    authorization = c.read(c.PREP / 'four_new_move_authorization.json')
    return raw, proposal, authorization


def test_exact_saved_third_proposal_and_explicit_approval(saved):
    raw, proposal, authorization = saved
    assert a.make_proposal(raw) == proposal
    assert a.validate_authorization(proposal, authorization)
    assert proposal['amendment_number'] == 3
    assert proposal['result_label'] == 'thrice_amended_recovered_benchmark'
    assert proposal['completed_games_preserved'] == 1542
    assert proposal['accepted_pending_prefix_plies'] == 104
    assert proposal['original_model_utc_deadline'] == 1795736801.973923
    assert proposal['original_total_utc_deadline'] == 1795909601.973923
    assert sum(case['ply'] for case in proposal['pending_cases']) == 104
    assert [(case['lane'], case['game_index'], case['ply'], case['request_id'])
            for case in proposal['pending_cases']] == list(a.EXPECTED)
    provenance = c.read(c.PREP / 'user_approval.json')
    assert provenance['proposal'] == c.artifact(c.PREP / 'amendment_proposal.json')
    assert provenance['original_deadlines_unchanged'] is True


def test_prior_eight_tokens_are_consumed_and_never_reusable(saved):
    tokens = saved[1]['prior_eight_consumed_retry_tokens']
    assert len(tokens) == len({item['path'] for item in tokens}) == 8
    c.verify(tokens)
    for item in tokens:
        token = c.read(c.resolve(item))
        assert token['consumed_before_dispatch'] is True
        assert token['reusable_after_failure'] is False
    indices = set()
    for item in tokens:
        case = c.read(c.resolve(item))['case']
        indices.add(case['game_index'] if 'game_index' in case else int(case['game'][1:]))
    assert indices == {229, 230, 231, 232, 944, 945, 946, 947}


@pytest.mark.parametrize('field,value', [
    ('status', 'passed'), ('completed_games', 1541), ('completed_games', 1543),
    ('accepted_pending_prefix_plies', 103), ('accepted_pending_prefix_plies', 105),
    ('no_models_or_games_executed', False), ('no_original_evidence_written', False),
])
def test_changed_saved_boundary_is_not_admissible(saved, field, value):
    raw = deepcopy(saved[0]); raw[field] = value
    with pytest.raises(ValueError):
        a.make_proposal(raw)


@pytest.mark.parametrize('lane', range(4))
@pytest.mark.parametrize('field,value', [
    ('original_clock_salvage_available', True), ('genuine_timeout_proven', True),
    ('pending_ply', -1), ('game_index', 0), ('pending_request_id', 'request-00000002'),
])
def test_no_genuine_timeout_retry_or_substituted_pending_decision(saved, lane, field, value):
    raw = deepcopy(saved[0]); raw['cases'][lane][field] = value
    with pytest.raises(ValueError):
        a.make_proposal(raw)


@pytest.mark.parametrize('mutation', ['missing', 'extra', 'duplicate', 'reordered', 'wrong_freeze'])
def test_exact_four_ordered_cases_and_predecessor(saved, mutation):
    raw = deepcopy(saved[0])
    if mutation == 'missing': raw['cases'].pop()
    if mutation == 'extra': raw['cases'].append(deepcopy(raw['cases'][0]))
    if mutation == 'duplicate': raw['cases'][1] = deepcopy(raw['cases'][0])
    if mutation == 'reordered': raw['cases'].reverse()
    if mutation == 'wrong_freeze': raw['freeze']['sha256'] = '0' * 64
    with pytest.raises(ValueError):
        a.make_proposal(raw)


@pytest.mark.parametrize('field,value', [
    ('schema', 'explicit_second_retry_authorization_v1'), ('author', 'inferred'),
    ('explicit_four_new_clock_resets', False), ('proposal_sha256', '0' * 64),
    ('fresh_allowance_seconds', 121), ('maximum_new_retries', 5),
    ('qualified_raw_tail_exception', None),
])
def test_approval_cannot_be_inferred_or_expanded(saved, field, value):
    authorization = deepcopy(saved[2]); authorization[field] = value
    with pytest.raises(ValueError):
        a.validate_authorization(saved[1], authorization)


@pytest.mark.parametrize('field,value', [
    ('lane', 1), ('game_index', 1545), ('accepted_ply', 44),
    ('request_id', 'request-00004704'), ('no_invented_bytes', False),
    ('no_clean_service_exit_claim', False), ('qualification_required', False),
])
def test_raw_logging_exception_is_single_exact_qualified_record(saved, field, value):
    authorization = deepcopy(saved[2]); authorization['qualified_raw_tail_exception'][field] = value
    with pytest.raises(ValueError):
        a.validate_authorization(saved[1], authorization)


@pytest.mark.parametrize('lane', range(4))
def test_each_approved_input_state_and_dispatch_is_bound(saved, lane):
    for field in ('before_sha256', 'dispatch_sha256', 'observer_sha256'):
        authorization = deepcopy(saved[2]); authorization['exact_cases'][lane][field] = '0' * 64
        with pytest.raises(ValueError):
            a.validate_authorization(saved[1], authorization)
    for field in ('journal', 'input'):
        authorization = deepcopy(saved[2]); authorization['exact_cases'][lane][field]['sha256'] = '0' * 64
        with pytest.raises(ValueError):
            a.validate_authorization(saved[1], authorization)


def test_no_approval_or_unsolicited_extra_permission_rejects(saved):
    for authorization in (None, {}, {'explicit_user_launch': True},
                          dict(saved[2], permit_further_retries=True)):
        with pytest.raises(ValueError):
            a.validate_authorization(saved[1], authorization)


def test_historical_roots_remain_read_only():
    for root in c.HISTORICAL_ROOTS:
        assert c.allowed_evidence(root / 'freeze.json')
        assert not c.allowed_output(root / 'freeze.json')
        with pytest.raises(ValueError):
            c._destination(root / 'freeze.json')


@pytest.fixture(scope='module')
def contract():
    plan = c.read(c.ORIGINAL_OUT / 'freeze.json')
    plan['recovery'] = dict(
        original_plan=c.artifact(c.ORIGINAL_OUT / 'freeze.json'),
        original_claim=c.artifact(c.ORIGINAL_OUT / 'claim.json'),
        proposal=c.artifact(c.PREP / 'amendment_proposal.json'),
        raw_audit=c.artifact(a.RAW),
        authorization=c.artifact(c.PREP / 'four_new_move_authorization.json'),
        label='thrice_amended_recovered_benchmark', original_attempt_status='incomplete_preserved',
        all_prior_attempts_incomplete_preserved=True, prior_consumed_exceptions=8,
        new_authorized_exceptions=4)
    return plan


def test_actual_third_contract_binds_same_science_and_original_origin(contract):
    original, claim, proposal, authorization = k.validate_contract(contract)
    assert claim['unix_origin'] == a.ORIGIN
    assert proposal['freeze'] == c.artifact(c.ORIGINAL_OUT / 'freeze.json')
    assert a.validate_authorization(proposal, authorization)
    assert all(contract[key] == original[key] for key in a.SCIENCE)


@pytest.mark.parametrize('field', a.SCIENCE)
def test_each_scientific_field_is_immutable(contract, field):
    plan = deepcopy(contract); plan[field] = {'changed': True}
    with pytest.raises(ValueError): k.validate_contract(plan)


@pytest.mark.parametrize('field', ['model_seconds', 'total_seconds', 'process_rss', 'aggregate_rss', 'evidence_bytes'])
def test_third_recovery_cannot_expand_limits(contract, field):
    plan = deepcopy(contract); plan['limits'][field] += 1
    with pytest.raises(ValueError): k.validate_contract(plan)


@pytest.mark.parametrize('field,value', [
    ('prior_consumed_exceptions', 4), ('new_authorized_exceptions', 5),
    ('label', 'ordinary_benchmark'), ('original_attempt_status', 'complete'),
    ('all_prior_attempts_incomplete_preserved', False),
])
def test_no_lost_prior_exception_or_invented_prior_completion(contract, field, value):
    plan = deepcopy(contract); plan['recovery'][field] = value
    with pytest.raises(ValueError): k.validate_contract(plan)


def test_live_predecessor_prevents_coexistence(contract, monkeypatch):
    monkeypatch.setattr(c, 'exact_alive', lambda identity: True)
    with pytest.raises(ValueError, match='cannot coexist'): k.validate_contract(contract)


def test_reboot_epoch_does_not_reset_absolute_deadlines(contract):
    mapping = k.clock_mapping(contract, monotonic_before=100, utc_now=a.ORIGIN + 200000)
    assert mapping['mapped_monotonic_origin'] == -199900
    claim = dict(unix_origin=a.ORIGIN, monotonic_origin=mapping['mapped_monotonic_origin'])
    assert k.validate_mapping(mapping, claim, contract['limits'])
    assert mapping['model_utc_deadline'] == a.MODEL_DEADLINE
    assert mapping['total_utc_deadline'] == a.TOTAL_DEADLINE
    assert mapping['model_monotonic_deadline'] - 100 == a.MODEL_DEADLINE - (a.ORIGIN + 200000)
    for field in ('model_utc_deadline', 'total_monotonic_deadline', 'mapped_monotonic_origin'):
        bad = deepcopy(mapping); bad[field] += 1
        with pytest.raises(ValueError): k.validate_mapping(bad, claim, contract['limits'])
    with pytest.raises(ValueError):
        k.validate_mapping(mapping, dict(unix_origin=a.ORIGIN, monotonic_origin=409376.203), contract['limits'])


def test_qualification_cannot_extend_expiring_model_cutoff(contract):
    mapping = k.clock_mapping(contract, qualification=True, monotonic_before=100, utc_now=a.MODEL_DEADLINE - 30)
    assert mapping['qualification_monotonic_deadline'] == 130
    assert mapping['qualification_utc_deadline'] == a.MODEL_DEADLINE
    with pytest.raises(ValueError):
        k.clock_mapping(contract, monotonic_before=100, utc_now=a.MODEL_DEADLINE)
