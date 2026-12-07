"""Exact comparisons; no tolerance. Model-free.

identity(): design 7.2. The same components as cycle 2's compare_capture_reference
(tools/splendorust_cycle2_collection_20261125_v3/qualification.py:6-17, byte-identical in the cycle-3 copy):
the action; the trace without profile_id against the reference diagnostics without profile_id; and, when the
capture is eligible, visits/Q/root value/network value against research phase 0 telemetry. R2's research
records are given as ``research=r2_result['research']['phases']``: only phase 0's telemetry is read, so
R2's sampling records (and callback_bits) are never compared, as in cycle 2. Each component is reported
separately, and the cycle-3 copy of compare_capture_reference must give the same verdict.

game(): design 7.3, as cycle 2's exact reruns (tools/splendorust_cycle2_20261125/reproduction_20261128.py:11
and compare_batch): the header without rows, the exact ply count, ply == index and the game id per row, and
the canonical digest of each of FIELDS. The only declared difference is the ``capture_profile`` descriptor
inside a teacher record: header['teacher'], row['teacher'] and row['result']['teacher']. Nothing else is
masked.
"""
from copy import deepcopy

from tools.splendorust_cycle3_collection_20261206 import common as cc

FIELDS = ('before', 'observer', 'action', 'after', 'result', 'trace', 'training_capture', 'teacher', 'spec', 'ply', 'actor')
DECLARED = 'capture_profile descriptor inside teacher (header.teacher, row.teacher, row.result.teacher)'
MASK = '<declared difference: capture_profile descriptor>'
TEXT = 400


def _short(value):
    text = cc.canonical(value) if not isinstance(value, str) else value
    return text if len(text) <= TEXT else text[:TEXT] + f'... ({len(text)} chars)'


def first_difference(left, right, path='$'):
    """First differing location in canonical order; None if canonically equal."""
    if type(left) is not type(right) and not (isinstance(left, (int, float)) and isinstance(right, (int, float))
                                              and not isinstance(left, bool) and not isinstance(right, bool)):
        return dict(path=path, left=_short(left), right=_short(right), kind='type')
    if isinstance(left, dict):
        for key in sorted(set(left) | set(right)):
            if key not in left or key not in right:
                return dict(path=f'{path}.{key}', left=_short(left.get(key, '<absent>')),
                            right=_short(right.get(key, '<absent>')), kind='key')
            found = first_difference(left[key], right[key], f'{path}.{key}')
            if found:
                return found
        return None
    if isinstance(left, list):
        for index, (a, b) in enumerate(zip(left, right)):
            found = first_difference(a, b, f'{path}[{index}]')
            if found:
                return found
        if len(left) != len(right):
            return dict(path=path, left=f'list[{len(left)}]', right=f'list[{len(right)}]', kind='length')
        return None
    if cc.canonical(left) != cc.canonical(right):
        return dict(path=path, left=_short(left), right=_short(right), kind='value')
    return None


def identity(row, r2_result):
    from tools.splendorust_cycle3_collection_20261206 import qualification
    reference = dict(action=r2_result['action'], diagnostics=r2_result['diagnostics'],
                     research=r2_result['research']['phases'])
    checks, mismatches = {}, {}
    checks['action'] = row['action'] == reference['action']
    if not checks['action']:
        mismatches['action'] = first_difference(row['action'], reference['action'], '$.action')
    trace, research_trace = deepcopy(row['trace']), deepcopy(reference['diagnostics'])
    trace.pop('profile_id'); research_trace.pop('profile_id')
    checks['trace'] = trace == research_trace
    if not checks['trace']:
        mismatches['trace'] = first_difference(trace, research_trace, '$.trace')
    capture = row['training_capture']
    if capture['eligible']:
        native, telemetry = capture['native_capture'], reference['research'][0]['telemetry']
        for name, key in (('visits', 'visits67'), ('q', 'q67'), ('root_value', 'root_value'), ('network_value', 'network_value')):
            checks[name] = native[key] == telemetry[name]
            if not checks[name]:
                mismatches[name] = first_difference(native[key], telemetry[name], f'$.{name}')
    passed = all(checks.values())
    try:
        official = qualification.compare_capture_reference(row, reference)['status']
    except ValueError as error:
        official = str(error)
    cc.require((official == 'passed') == passed, 'Component verdict equals compare_capture_reference verdict')
    return dict(status='passed' if passed else 'mismatch', eligible=capture['eligible'], checks=checks,
                mismatches=mismatches, compare_capture_reference=official,
                profile_ids=dict(capture=row['trace']['profile_id'], r2=reference['diagnostics']['profile_id']))


def masked(name, value):
    """Apply the one declared difference; refuse a teacher record without a capture_profile descriptor."""
    def teacher(record):
        cc.require(type(record) is dict and 'capture_profile' in record, 'Teacher record with capture_profile')
        return dict(record, capture_profile=MASK)
    if name == 'teacher':
        return teacher(value)
    if name == 'result':
        cc.require(type(value) is dict and 'teacher' in value, 'Result with teacher record')
        return dict(value, teacher=teacher(value['teacher']))
    return value


def header(document):
    value = {k: v for k, v in document.items() if k != 'rows'}
    return dict(value, teacher=masked('teacher', value['teacher']))


def rows(left, right, index, game_id):
    """One ply: ply == index, game ids, then every field by canonical digest. Returns mismatching fields."""
    out = {}
    if not (left['ply'] == right['ply'] == index):
        out['ply_order'] = dict(left=left['ply'], right=right['ply'], index=index)
    if not (left['game_id'] == right['game_id'] == game_id):
        out['game_id'] = dict(left=left['game_id'], right=right['game_id'], expected=game_id)
    for name in FIELDS:
        a, b = masked(name, left[name]), masked(name, right[name])
        if cc.digest(a) != cc.digest(b):
            out[name] = first_difference(a, b, f'$.{name}')
    return out


def declared(left, right):
    """Report (not mask) what the declared field actually differs in."""
    a, b = left['capture_profile'], right['capture_profile']
    return dict(equal=a == b, differing_keys=sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k)),
                left=a, right=b)


def game(left_document, right_document, left_rows, right_rows):
    """Whole game: header without rows, exact ply count, then each ply in order."""
    game_id = left_document['spec']['game_id']
    result = dict(game_id=game_id, plies=[len(left_rows), len(right_rows)], header=None, ply_count=None,
                  mismatching_plies=[], first_mismatch=None,
                  declared_header=declared(left_document['teacher'], right_document['teacher']))
    h_left, h_right = header(left_document), header(right_document)
    if cc.digest(h_left) != cc.digest(h_right):
        result['header'] = first_difference(h_left, h_right, '$.header')
    if not (len(left_rows) == len(right_rows) == len(left_document['rows']) == len(right_document['rows']) > 0):
        result['ply_count'] = dict(left=len(left_rows), right=len(right_rows),
                                   left_header=len(left_document['rows']), right_header=len(right_document['rows']))
    for index, (a, b) in enumerate(zip(left_rows, right_rows)):
        found = rows(a, b, index, game_id)
        if found:
            result['mismatching_plies'].append(dict(ply=index, fields=sorted(found)))
            if result['first_mismatch'] is None:
                result['first_mismatch'] = dict(ply=index, details=found)
    declared_rows = {cc.canonical(declared(a['teacher'], b['teacher'])['differing_keys']) for a, b in zip(left_rows, right_rows)}
    result['declared_rows_differing_keys'] = sorted(declared_rows)
    result['status'] = 'passed' if (result['header'] is None and result['ply_count'] is None and
                                    not result['mismatching_plies']) else 'mismatch'
    return result
