"""Model-free counterexamples for compare.identity (design 7.2) and compare.game (design 7.3)."""
from copy import deepcopy

import pytest

from tools.splendorust_cycle3_qualification_20261206 import compare


def _identity_pair(eligible=True):
    phase = dict(action=dict(kind='Take', index=3), inference=[dict(batch=1, input_sha256='a', output_sha256='b')],
                 neural_callback_count=1, simulations=512, heuristic_phase=False)
    trace = dict(opponent_id='splendorust', profile_id='capture', observer_seed=7, phases=[phase],
                 inference_calls=1, inference_rows=1, forced_pass=False)
    row = dict(action=dict(action_type='TAKE_TOKENS', take_tokens=['red']), trace=trace,
               training_capture=dict(eligible=eligible, native_capture=dict(visits67=[1, 2], q67=[.5, .25],
                                                                            root_value=.5, network_value=.4)))
    r2 = dict(action=deepcopy(row['action']), diagnostics=dict(deepcopy(trace), profile_id='research_r2'),
              research=dict(phases=[dict(telemetry=dict(visits=[1, 2], q=[.5, .25], root_value=.5, network_value=.4,
                                                        selected_edge_value=.9),
                                         sampling=dict(world_seed=1), callback_bits=[dict(x=1)], phase_kind='Main')]))
    return row, r2


def test_identity_passes_and_ignores_profile_id_sampling_and_callback_bits():
    row, r2 = _identity_pair()
    r2['research']['phases'][0]['sampling'] = dict(world_seed=999)
    r2['research']['phases'][0]['callback_bits'] = []
    result = compare.identity(row, r2)
    assert result['status'] == 'passed' and result['compare_capture_reference'] == 'passed'
    assert set(result['checks']) == {'action', 'trace', 'visits', 'q', 'root_value', 'network_value'}


@pytest.mark.parametrize('field,mutate', [
    ('action', lambda row, r2: r2['action'].update(take_tokens=['blue'])),
    ('trace', lambda row, r2: r2['diagnostics'].update(observer_seed=8)),
    ('trace', lambda row, r2: r2['diagnostics']['phases'][0]['inference'][0].update(output_sha256='c')),
    ('visits', lambda row, r2: r2['research']['phases'][0]['telemetry'].update(visits=[2, 1])),
    ('q', lambda row, r2: r2['research']['phases'][0]['telemetry'].update(q=[.5, .2500001])),
    ('root_value', lambda row, r2: r2['research']['phases'][0]['telemetry'].update(root_value=.51)),
    ('network_value', lambda row, r2: r2['research']['phases'][0]['telemetry'].update(network_value=.41)),
])
def test_identity_mismatch_is_reported_by_field(field, mutate):
    row, r2 = _identity_pair()
    mutate(row, r2)
    result = compare.identity(row, r2)
    assert result['status'] == 'mismatch' and field in result['mismatches']
    assert result['compare_capture_reference'] != 'passed'


def test_ineligible_capture_compares_action_and_trace_only():
    row, r2 = _identity_pair(eligible=False)
    r2['research']['phases'][0]['telemetry']['visits'] = [9, 9]
    result = compare.identity(row, r2)
    assert result['status'] == 'passed' and set(result['checks']) == {'action', 'trace'}


def _game(n=3, capture_path='a/capture_profile.json'):
    teacher = dict(model_id='larger_r0', weights_sha256='w', capture_profile=dict(path=capture_path, bytes=1, sha256='s'))
    rows = []
    for ply in range(n):
        rows.append(dict(game_id='engineering_0000', ply=ply, before={'s': ply}, observer={'o': ply}, action={'a': ply},
                         after={'s': ply + 1}, result=dict(action={'a': ply}, teacher=deepcopy(teacher), diagnostics={}),
                         trace={'t': ply}, training_capture={'c': ply}, teacher=deepcopy(teacher),
                         spec=dict(game_id='engineering_0000'), actor=ply % 2,
                         clock={'x': capture_path}, dispatch={'d': capture_path}, lane=0, route='cpu'))
    document = dict(schema='cycle2_corrected_target_game_v1', spec=dict(game_id='engineering_0000'), teacher=teacher,
                    initial={'s': 0}, final={'s': n}, winner=1, rows=[dict(path=f'{capture_path}/{i}') for i in range(n)])
    return document, rows


def test_game_passes_with_only_the_declared_capture_profile_difference():
    left, left_rows = _game(capture_path='prepared_root02/capture_profile.json')
    right, right_rows = _game(capture_path='qualification/capture_profile.json')
    result = compare.game(left, right, left_rows, right_rows)
    assert result['status'] == 'passed'
    assert result['declared_header']['differing_keys'] == ['path']


@pytest.mark.parametrize('mutate,where', [
    (lambda d, r: r[1]['teacher'].update(model_id='cycle2_r0'), 'teacher'),
    (lambda d, r: r[1]['result']['teacher'].update(weights_sha256='x'), 'result'),
    (lambda d, r: r[1]['result'].update(diagnostics={'z': 1}), 'result'),
    (lambda d, r: r[2].update(training_capture={'c': 2.0000001}), 'training_capture'),
    (lambda d, r: r[0].update(actor=1), 'actor'),
    (lambda d, r: r[0].update(spec=dict(game_id='engineering_0000', teacher_id='cycle2_r0')), 'spec'),
    (lambda d, r: r[2].update(action={'a': 2.0}), 'action'),
])
def test_game_mismatch_in_any_compared_field(mutate, where):
    left, left_rows = _game()
    right, right_rows = _game()
    mutate(right, right_rows)
    result = compare.game(left, right, left_rows, right_rows)
    assert result['status'] == 'mismatch' and where in result['first_mismatch']['details']


def test_game_header_teacher_other_key_and_winner_are_compared():
    left, left_rows = _game()
    right, right_rows = _game()
    right['teacher'] = dict(right['teacher'], precision='float16')
    assert compare.game(left, right, left_rows, right_rows)['header'] is not None
    right, right_rows = _game()
    right['winner'] = 0
    assert compare.game(left, right, left_rows, right_rows)['status'] == 'mismatch'


def test_game_ply_count_and_order():
    left, left_rows = _game(3)
    right, right_rows = _game(2)
    assert compare.game(left, right, left_rows, right_rows)['ply_count'] is not None
    right, right_rows = _game(3)
    right_rows[0], right_rows[1] = right_rows[1], right_rows[0]
    result = compare.game(left, right, left_rows, right_rows)
    assert result['status'] == 'mismatch' and 'ply_order' in result['first_mismatch']['details']


def test_uncompared_fields_are_ignored_as_in_cycle_2():
    left, left_rows = _game()
    right, right_rows = _game()
    for row in right_rows:
        row.update(clock={'other': 1}, dispatch={'other': 2}, lane=3, route='gpu', forensic={}, inference_journal={})
    assert compare.game(left, right, left_rows, right_rows)['status'] == 'passed'


def test_teacher_without_capture_profile_is_refused():
    with pytest.raises(ValueError):
        compare.masked('teacher', dict(model_id='larger_r0'))
