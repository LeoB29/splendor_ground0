"""Which accepted cycle-3 collection the training uses (design B.6 admission, F3, F8; rerun package review N1-N3).

Two admissible cases, decided by the collection self-check record the frozen code writes after the driver ended:
(a) scientific: P3/collection/scientific_driver01, or a resume chain starting there, with collection_check.json
    (cycle3_collection_scientific_self_check_v1, R3 collection_stage.accept_scientific) and the independent closeout
    P3/reviews/collection_scientific_closeout01.json;
(b) rerun: P3/collection/scientific_rerun_NN (or its resume chain), with collection_check.json
    (cycle3_collection_rerun_self_check_v1, RR3 cli.accept) and the closeout P3/reviews/collection_rerun_NN_closeout.json.
Anything else refuses. In both cases: the frozen driver-exit validation, the acceptance phase exit (component
collection, mode acceptance, the ORIGINAL scientific stage), the C3 acceptance (accepted_cycle2_collection, 4096 + 256
games, teacher cycle2_r0/b1cfd8a0, raw integrity passed, the stage's implementation plan, the corrected identity), and
a chain that starts at collection/scientific_driver01 (review N2). The rerun case adds: the rerun stage and incident
record (RR3 check_stage, validate_record), audit K of every rerun from its own G3/amended_rerun_NN folder and every
acceptance audit from a driver of this chain (N3), the comparisons, and a reviewed rerun package version (F8).

Review 01 N6: the running scientific stage (collection/scientific_freeze01.json, 053e382f...) and the first driver's
request (collection/scientific_driver01/driver_request.json, b348b850...) are pinned by sha256; every case must name
exactly them. N7: a rerun closeout also records the rerun package review and the incident reviewer's manual checks that
rerun_package01 left to people (its N1: the failed attempt's error records; its N2/N3: the chain start and audit K).

The independent closeout schemas are not defined by any frozen code; this module defines the required fields
(closeout_template). The admission record is written once, to P3/training/admission01/admission.json, and is re-derived
and compared by check() wherever it is used. No model work; nothing written outside P3/training.
"""
from pathlib import Path
import re

from tools.splendorust_cycle3_20261206 import common as c, execution, launch, stage_preparation as sp

SCHEMA = 'cycle3_training_collection_admission_v1'
DESTINATION = 'training/admission01/admission.json'          # under P3
FIRST_DRIVER = 'collection/scientific_driver01'               # under P3 (review N2)
SCIENTIFIC_CHECK_SCHEMA = 'cycle3_collection_scientific_self_check_v1'
RERUN_CHECK_SCHEMA = 'cycle3_collection_rerun_self_check_v1'
CLOSEOUT_SCHEMA = 'cycle3_independent_collection_closeout_v1'  # defined here (no frozen definition)
SCIENTIFIC_CLOSEOUT = 'reviews/collection_scientific_closeout01.json'
RERUN_DRIVER = re.compile(r'^scientific_rerun_(\d{2})(_resume\d+)?$')
TEACHER = 'cycle2_r0'
TEACHER_WEIGHTS = 'b1cfd8a0b8aa839dd365524d93878b467145d00b4c87adaeae79d1362ff1a323'
CELLS = 272
# F8: rerun package versions with an independent package review (path, bytes, sha256). A v2 is added only after review.
RERUN_PACKAGE_REVIEWS = {
    'tools/splendorust_cycle3_rerun_20261206/': dict(
        path='outputs/splendorust_cycle3_preparation_20261206_01/reviews/rerun_package01.json', bytes=12958,
        sha256='83f6564d3ab9c56eab64097625f89963cbce0df6b6608776f180d11925155974'),
}
RERUN_PACKAGE_PREFIX = 'tools/splendorust_cycle3_rerun'
# N6: the running scientific collection, by hash (repository-relative paths; read only through verified descriptors).
SCIENCE_FREEZE = dict(path='outputs/splendorust_cycle3_preparation_20261206_01/collection/scientific_freeze01.json',
                      sha256='053e382f5264a503abd5864dc8aae09d847d43d9eabe88c37b941e7883fae123')
FIRST_REQUEST = dict(path='outputs/splendorust_cycle3_preparation_20261206_01/collection/scientific_driver01/driver_request.json',
                     sha256='b348b850fa105925ab7cf98a0033e57a52c3f48098822820543b211717acd941')
# N7: what the incident reviewer confirms by hand for a rerun (rerun_package01 non-blocking N1-N3), each true.
RERUN_MANUAL_CHECKS = ('incident_error_records_checked_in_full', 'chain_starts_at_scientific_driver01_confirmed',
                       'audit_k_from_amended_folder_confirmed')
TRAINING_GAMES, ASSESSMENT_GAMES, COMPLETED_GAMES = 4096, 256, 4352


def rel(path):
    return Path(path).absolute().relative_to(c.ROOT).as_posix()


def rerun_module():
    from tools.splendorust_cycle3_rerun_20261206 import rerun
    return rerun


def rerun_launch():
    from tools.splendorust_cycle3_rerun_20261206 import launch as copied
    return copied


# ---------------------------------------------------------------- pending reruns (B.7: no TR3 while one is pending)

def rerun_numbers():
    """Every rerun number present: incident folders collection/rerun_NN and rerun driver roots scientific_rerun_NN*."""
    base = c.PREP / 'collection'
    found = set(rerun_module().numbers())
    if base.is_dir():
        for path in base.iterdir():
            match = RERUN_DRIVER.match(path.name)
            if match and path.is_dir():
                found.add(int(match.group(1)))
    return sorted(found)


def pending_reruns(admitted=0):
    """Rerun numbers above the admitted one (scientific case: 0). Any pending rerun blocks render, preflight, prepare."""
    return [n for n in rerun_numbers() if n > admitted]


# ---------------------------------------------------------------- the closeout fields this module requires

def closeout_template(check_item):
    check = execution.read_bound(check_item)
    required = dict(schema=CLOSEOUT_SCHEMA, status='passed', approved=True, blocking_findings=[],
                    collection_check=check_item, actual_driver_exit=check['actual_driver_exit'],
                    collection_acceptance=check['collection_result'], collection_acceptance_exit=check['acceptance'],
                    training_use_approved=True)
    if check.get('schema') == RERUN_CHECK_SCHEMA:
        stage = execution.read_bound(check['stage'])
        required.update(rerun_contract=check['rerun_contract'], rerun_package_review=check_package_review(stage),
                        **{key: True for key in RERUN_MANUAL_CHECKS})
    return dict(destination=check['independent_closeout_required'], schema=CLOSEOUT_SCHEMA, required=required,
                manual_checks=dict(
                    incident_error_records_checked_in_full='rerun_package01 N1: every traceback of the failed attempt '
                    'read in full (chained context too); no WORKER_EXIT_ZERO phase without its worker result.json; no '
                    'failure.json.pending.* and no service startup_failure.json with an undeclared error',
                    chain_starts_at_scientific_driver01_confirmed='rerun_package01 N2: drivers[0] is the first '
                    'scientific driver collection/scientific_driver01',
                    audit_k_from_amended_folder_confirmed='rerun_package01 N3: audit K is the amended_rerun_NN folder '
                    'and later audits belong to this chain') if check.get('schema') == RERUN_CHECK_SCHEMA else {})


def check_closeout(closeout_item, check_item, check, case):
    closeout = execution.read_bound(closeout_item)
    c.require(closeout_item['path'] == check['independent_closeout_required'], 'The closeout the self-check names')
    c.require(closeout.get('schema') == CLOSEOUT_SCHEMA and closeout.get('status') == 'passed'
              and closeout.get('approved') is True and closeout.get('blocking_findings') == []
              and closeout.get('collection_check') == check_item
              and closeout.get('actual_driver_exit') == check['actual_driver_exit']
              and closeout.get('collection_acceptance') == check['collection_result']
              and closeout.get('collection_acceptance_exit') == check['acceptance']
              and closeout.get('training_use_approved') is True, 'Independent passed closeout of this exact collection')
    if case['case'] == 'rerun':
        c.require(closeout.get('rerun_contract') == case['rerun_contract']
                  and closeout.get('rerun_package_review') == case['rerun_package_review']
                  and all(closeout.get(key) is True for key in RERUN_MANUAL_CHECKS),
                  'Rerun closeout records the package review and the manual incident checks (N7)')
    return closeout


# ---------------------------------------------------------------- shared checks

def check_acceptance(acceptance_exit, collection_result, science_item, science):
    """The C3 acceptance phase ran under the original scientific stage and accepted the whole fresh collection."""
    outer = execution.validate_exit(execution.read_bound(acceptance_exit))
    request = execution.read_bound(outer['request'])
    c.require(request['component'] == 'collection' and request['mode'] == 'acceptance'
              and request['stage'] == science_item and request['plan'] == science['plan']
              and type(outer['payload']) is dict and set(outer['payload']) == {'result'}
              and outer['payload']['result'] == collection_result,
              'Collection acceptance phase of the original scientific stage (not a qualification or fixture)')
    c.require(len(request['inputs']['cell_executions']) == CELLS, 'Acceptance over all 272 cell audits')
    accepted = execution.read_bound(collection_result)
    plan = execution.read_bound(science['implementation_plan'])
    c.require(accepted['status'] == 'accepted_cycle2_collection' and accepted['training_games'] == TRAINING_GAMES
              and accepted['assessment_games'] == ASSESSMENT_GAMES and accepted['training_updates'] == 0
              and accepted['engineering_excluded'] is True and accepted['fresh_training_only'] is True
              and accepted['raw_integrity']['status'] == 'passed' and len(accepted['cell_audits']) == CELLS,
              'Complete independent collection acceptance (4096 training and 256 assessment games)')
    c.require(accepted['teacher']['model_id'] == TEACHER and accepted['teacher']['weights_sha256'] == TEACHER_WEIGHTS
              and accepted['teacher'] == plan['teacher'], 'Collected by the adopted cycle2_r0 teacher')
    c.require(accepted['plan'] == science['implementation_plan'] and plan['identity'] == c.IDENTITY
              and all(type(accepted[k]) is dict and set(accepted[k]) == {'path', 'bytes', 'sha256'}
                      for k in ('training_manifest', 'assessment_manifest', 'schedule')),
              'Corrected-rules identity and the scientific implementation plan')
    return request, accepted


def pinned(item, pin, what):
    c.require(type(item) is dict and item.get('path') == pin['path'] and item.get('sha256') == pin['sha256'], what)
    return item


def check_chain(rows, science_item):
    """Review N2: the chain of drivers starts at collection/scientific_driver01, whose request is pinned (N6) and is a
    fresh collection driver of the pinned scientific stage."""
    c.require(type(rows) is list and rows and rows[0]['root'] == rel(c.PREP / FIRST_DRIVER)
              and rows[0]['kind'] == 'scientific', 'The chain starts at collection/scientific_driver01')
    pinned(rows[0]['request'], FIRST_REQUEST, 'The pinned collection/scientific_driver01 request (N6)')
    first = execution.read_bound(rows[0]['request'])
    c.require(first['stage'] == science_item and first['operation'] == 'collection' and first['resume_from'] is None
              and first['root'] == rows[0]['root'], 'collection/scientific_driver01 runs the pinned scientific stage')
    return [row['root'] for row in rows]


def check_record_fields(check, check_item, original, payload, exit_item):
    root = c.ROOT / original['root']
    c.require(check_item['path'] == rel(root / 'collection_check.json'), 'Self-check in its driver root')
    c.require(check['status'] == 'passed' and check['actual_driver_exit'] == exit_item
              and check['stage'] == original['stage'] and check['resumed_from'] == original['resume_from']
              and check['acceptance'] == payload['acceptance'] and check['collection_result'] == payload['collection_result']
              and check['training_games'] == TRAINING_GAMES and check['assessment_games'] == ASSESSMENT_GAMES
              and check['completed_games'] == COMPLETED_GAMES and check['training_updates'] == 0
              and check['all_exact_owned_and_observer_absent'] is True, 'Exact collection self-check')
    c.require(original['operation'] == 'collection' and payload['status'] == 'passed'
              and payload['completed_games'] == COMPLETED_GAMES, 'Completed scientific collection driver')


def check_package_review(stage):
    """F8: the rerun stage's bound sources name one reviewed rerun package version, byte for byte."""
    packages = {x['path'][:x['path'].index('/', len('tools/')) + 1] for x in stage['sources']
                if x['path'].startswith(RERUN_PACKAGE_PREFIX)}
    c.require(len(packages) == 1 and next(iter(packages)) in RERUN_PACKAGE_REVIEWS,
              'Exactly one rerun package version with an independent package review')
    package = next(iter(packages))
    review_item = RERUN_PACKAGE_REVIEWS[package]
    review = execution.read_bound(review_item)
    c.require(review['status'] == 'passed' and review['approved'] is True and review['blocking_findings'] == []
              and review['package'] + '/' == package, 'Passed independent rerun package review')
    bound = sorted((x for x in stage['sources'] if x['path'].startswith(package)), key=lambda x: x['path'])
    modules = sorted((x for x in review['package_files'] if '/' not in x['path'][len(package):]),
                     key=lambda x: x['path'])
    c.require(bound == modules, 'The rerun stage binds exactly the reviewed package modules')
    return review_item


# ---------------------------------------------------------------- the two cases

def scientific(check_item, check):
    exit_item = check['actual_driver_exit']
    original, result = launch.validate_driver_exit(exit_item)
    payload = result['payload']
    check_record_fields(check, check_item, original, payload, exit_item)
    science = execution.validate_stage(original['stage'], original['plan'])
    c.require(science['purpose'] == 'scientific' and 'rerun_contract' not in science
              and science['driver_operations'] == ['collection'], 'The frozen scientific collection stage')
    pinned(original['stage'], SCIENCE_FREEZE, 'The pinned scientific collection stage scientific_freeze01 (N6)')
    rows = rerun_module().chain(c.ROOT / original['root'])
    c.require(all(row['kind'] in ('scientific', 'resume') for row in rows), 'A scientific chain without reruns')
    chain = check_chain(rows, original['stage'])
    check_acceptance(check['acceptance'], check['collection_result'], original['stage'], science)
    c.require(check['independent_closeout_required'] == rel(c.PREP / SCIENTIFIC_CLOSEOUT), 'Scientific closeout path')
    return dict(case='scientific', science_stage=original['stage'], collection_stage=original['stage'],
                implementation_plan=science['implementation_plan'], chain=chain, rerun=None, rerun_contract=None,
                rerun_package_review=None, rerun_comparisons=None)


def rerun_case(check_item, check):
    rerun = rerun_module()
    exit_item = check['actual_driver_exit']
    original, result = rerun_launch().validate_driver_exit(exit_item)
    payload = result['payload']
    check_record_fields(check, check_item, original, payload, exit_item)
    stage = execution.validate_stage(original['stage'], original['plan'])
    rerun.check_stage(stage, recompute=False)
    record = execution.read_bound(stage['rerun_contract'])
    checked = rerun.validate_record(record, deep=False)
    science_item = record['original_scientific_stage']
    science = execution.validate_stage(science_item, original['plan'])
    c.require(science['purpose'] == 'scientific' and 'rerun_contract' not in science
              and check['original_scientific_stage'] == science_item and check['rerun_contract'] == stage['rerun_contract'],
              'Rerun of the frozen scientific collection stage')
    pinned(science_item, SCIENCE_FREEZE, 'The pinned scientific collection stage scientific_freeze01 (N6)')
    package_review = check_package_review(stage)
    rows = rerun.chain(c.ROOT / original['root'])
    chain = check_chain(rows, science_item)
    c.require(any(row['kind'] == 'rerun' and row['rerun_contract'] == stage['rerun_contract'] for row in rows),
              'The chain contains this rerun')
    request, _ = check_acceptance(check['acceptance'], check['collection_result'], science_item, science)
    audits = request['inputs']['cell_executions']
    c.require(audits[:len(checked['audits'])] == checked['audits'], 'The accepted prefix first')
    # N3: audit K of every rerun of the chain comes from its own amended folder; every audit from a chain driver.
    executions = []
    for row in rows:
        executions += execution.read_bound(row['driver_result'])['executions']
    c.require(all(item in executions for item in audits), 'Every accepted audit ran in a driver of this chain')
    for row in rows:
        if row['kind'] != 'rerun':
            continue
        incident = execution.read_bound(row['rerun_contract'])
        folder = f"{sp.GAMES3}/amended_rerun_{incident['rerun']:02d}/{incident['cell_id']}"
        audit_request = execution.read_bound(execution.read_bound(audits[incident['cell_index']])['request'])
        c.require(incident['destination'] == folder and audit_request['mode'] == 'audit'
                  and Path(audit_request['inputs']['cell_root']) == c.ROOT / folder,
                  'Audit K comes from its own G3/amended_rerun_NN folder')
    comparisons = payload['rerun_comparisons']
    c.require(check['rerun_comparisons'] == comparisons and type(comparisons) is list and comparisons
              and rerun.require_comparisons(record, comparisons[-1]) == comparisons, 'Every rerun compared exactly')
    c.require(check['independent_closeout_required'] == rel(rerun.closeout_path(record['rerun'])), 'Rerun closeout path')
    return dict(case='rerun', science_stage=science_item, collection_stage=original['stage'],
                implementation_plan=science['implementation_plan'], chain=chain, rerun=record['rerun'],
                rerun_contract=stage['rerun_contract'], rerun_package_review=package_review,
                rerun_comparisons=comparisons)


def evaluate(check_item, closeout_item):
    """The admission value for one collection self-check and its closeout (not written)."""
    check = execution.read_bound(check_item)
    if check.get('schema') == SCIENTIFIC_CHECK_SCHEMA:
        case = scientific(check_item, check)
    elif check.get('schema') == RERUN_CHECK_SCHEMA:
        case = rerun_case(check_item, check)
    else:
        raise ValueError('CYCLE2: Unknown collection self-check schema (only scientific or rerun collections)')
    check_closeout(closeout_item, check_item, check, case)
    return dict(schema=SCHEMA, status='admitted', plan=c.artifact(c.PLAN), collection_check=check_item,
                collection_closeout=closeout_item, actual_driver_exit=check['actual_driver_exit'],
                collection_acceptance=check['collection_result'], collection_acceptance_exit=check['acceptance'],
                teacher=dict(model_id=TEACHER, weights_sha256=TEACHER_WEIGHTS), identity=dict(c.IDENTITY),
                training_games=TRAINING_GAMES, assessment_games=ASSESSMENT_GAMES, **case)


def admit(check_item, closeout_item, destination=None):
    value = evaluate(check_item, closeout_item)
    c.require(pending_reruns(value['rerun'] or 0) == [], 'No rerun is pending above the admitted collection')
    return c.publish(c.PREP / (destination or DESTINATION), value)


def check(admission_item, *, recompute=True):
    """A written admission: its place, schema, no pending rerun, and (recompute) the same value derived again."""
    value = execution.read_bound(admission_item)
    c.require(Path(admission_item['path']).parent.parent == Path(rel(c.PREP / 'training'))
              and value.get('schema') == SCHEMA and value.get('status') == 'admitted', 'Admission record under P3/training')
    c.require(pending_reruns(value['rerun'] or 0) == [], 'No rerun is pending above the admitted collection')
    if recompute:
        c.require(evaluate(value['collection_check'], value['collection_closeout']) == value,
                  'Admission re-derived from the same records')
    return value
