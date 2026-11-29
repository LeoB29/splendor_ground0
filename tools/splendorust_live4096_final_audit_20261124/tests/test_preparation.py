"""Source bridge, freeze admission and actual-small-receipt failure regressions."""
from copy import deepcopy
import sys
import types
from pathlib import Path

import pytest

from tools.splendorust_live4096_final_audit_20261124 import preparation as p


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(p.old.canonical(value)+'\n', encoding='utf-8')
    return p.old.artifact(path)


def test_real_source_bridge_is_exact_and_preserves_scientific_checks():
    proof = p.bridge()
    assert proof['status'] == 'passed'
    assert len(proof['changes']) == 2
    source = (p.HERE/'acceptance.py').read_text(encoding='utf-8')
    assert source.count('validate_external_obligation(item,plan,boundary)') == 1
    assert 'proof,rows=verify_archive_manifest(' in source
    assert 'all_three_stopped_attempts_complete=True' in source


@pytest.mark.parametrize('change', ['extra_code', 'removed_full_archive', 'changed_clock', 'removed_provenance'])
def test_source_bridge_rejects_any_extra_scientific_change(tmp_path, monkeypatch, change):
    source = p.expected_acceptance_source()
    if change == 'extra_code': source += '\n# unreviewed addition\n'
    if change == 'removed_full_archive': source = source.replace('all_three_stopped_attempts_complete=True', 'all_three_stopped_attempts_complete=False')
    if change == 'changed_clock': source = source.replace('0<=x<=120', '0<=x<=121')
    if change == 'removed_provenance': source = source.replace('validate_external_obligation(item,plan,boundary)', 'None')
    (tmp_path/'acceptance.py').write_text(source, encoding='utf-8')
    monkeypatch.setattr(p, 'HERE', tmp_path)
    with pytest.raises(ValueError, match='checks unchanged'):
        p.bridge()


@pytest.fixture
def freeze_case(tmp_path, monkeypatch):
    monkeypatch.setattr(p, 'ROOT', tmp_path)
    monkeypatch.setattr(p, 'OUT', tmp_path/'output')
    source = write(tmp_path/'source.py', dict(frozen=True))
    code = [source]
    monkeypatch.setattr(p, 'sources', lambda: deepcopy(code))
    docs = dict(
        test=dict(status='passed', exit_code=0, counts=dict(tests=30, failures=0, errors=0, skipped=0), inputs=code),
        fixture=dict(status='passed', inputs=code, models=0, games=0),
        review=dict(approved=True, blocking_findings=[], inputs=code))
    paths = {key: tmp_path/(key+'.json') for key in docs}
    calls = []
    def build(output, operation, extra_inputs=()):
        calls.append(('build', output, operation, list(extra_inputs)))
        return dict(inputs=[source, *extra_inputs], operation=operation, output_root='output')
    monkeypatch.setattr(p, 'build_plan', build)
    def saved(path, value):
        calls.append(('write', path, value))
        return write(path, value)
    monkeypatch.setattr(p, 'write', saved)
    def verify_fixture(value):
        calls.append(('fixture', value))
        p.old.require(not value.get('invalid_actual_execution'), 'Actual detached fixture must qualify')
    monkeypatch.setitem(sys.modules, p.PACKAGE+'.detached', types.SimpleNamespace(verify_fixture=verify_fixture))
    def run():
        for key, value in docs.items(): write(paths[key], value)
        return p.freeze_main(paths['test'], paths['fixture'], paths['review'])
    return docs, paths, calls, run


def test_valid_freeze_binds_all_three_admission_receipts(freeze_case):
    docs, paths, calls, run = freeze_case
    item = run()
    assert Path(item['path']).parts[-2:] == ('output', 'freeze.json')
    build = next(x for x in calls if x[0] == 'build')
    assert build[2] == 'acceptance'
    assert build[3] == [p.old.artifact(paths[x]) for x in ('test', 'fixture', 'review')]
    assert calls[0][0] == 'fixture' and calls[-1][0] == 'write'
    with pytest.raises(ValueError, match='Single use'):
        run()


@pytest.mark.parametrize('change', ['failed_tests', 'nonzero_exit', 'bool_exit', 'no_tests', 'bool_tests',
    'test_failures', 'test_errors', 'test_skipped', 'bool_failures', 'bool_errors', 'bool_skipped',
    'test_inputs', 'failed_fixture', 'fixture_inputs', 'fixture_models', 'fixture_games', 'actual_fixture',
    'unapproved', 'truthy_approval', 'blocker', 'review_inputs', 'source_bytes'])
def test_freeze_rejects_bad_counts_bindings_reviews_fixtures_or_sources(freeze_case, change):
    docs, paths, calls, run = freeze_case
    if change == 'failed_tests': docs['test']['status'] = 'failed'
    if change == 'nonzero_exit': docs['test']['exit_code'] = 1
    if change == 'bool_exit': docs['test']['exit_code'] = False
    if change == 'no_tests': docs['test']['counts']['tests'] = 0
    if change == 'bool_tests': docs['test']['counts']['tests'] = True
    if change.startswith('test_') and change[5:] in ('failures', 'errors', 'skipped'):
        docs['test']['counts'][change[5:]] = 1
    if change.startswith('bool_') and change[5:] in ('failures', 'errors', 'skipped'):
        docs['test']['counts'][change[5:]] = False
    if change in ('test_inputs', 'fixture_inputs', 'review_inputs'):
        docs[change.split('_')[0]]['inputs'] = []
    if change == 'failed_fixture': docs['fixture']['status'] = 'failed'
    if change == 'fixture_models': docs['fixture']['models'] = 1
    if change == 'fixture_games': docs['fixture']['games'] = 1
    if change == 'actual_fixture': docs['fixture']['invalid_actual_execution'] = True
    if change == 'unapproved': docs['review']['approved'] = False
    if change == 'truthy_approval': docs['review']['approved'] = 1
    if change == 'blocker': docs['review']['blocking_findings'] = ['unresolved']
    if change == 'source_bytes': Path(docs['test']['inputs'][0]['path']).write_text('changed', encoding='utf-8')
    with pytest.raises(ValueError): run()
    assert not any(x[0] == 'write' for x in calls)


@pytest.fixture
def failed_case(monkeypatch):
    """Copy only the failed plan/owner/execution receipts, never raw game data."""
    names = ['freeze.json', 'main_summary.json', 'claim.json', 'failure.json', 'stop.json',
             'owner_final.json', 'observed_owner_exit.json', 'observed_launcher_exit.json',
             'launcher_claim.json', 'detached_main_launch/launch_receipt.json',
             'acceptance/execution.json', 'acceptance/owner.json', 'acceptance/worker/result.json']
    values = {name: p.old.read(p.old.OUT/name) for name in names}
    original_read = p.old.read
    def read(path):
        path = Path(path)
        try: name = path.relative_to(p.old.OUT).as_posix()
        except ValueError: return original_read(path)
        return deepcopy(values[name]) if name in values else original_read(path)
    monkeypatch.setattr(p.old, 'read', read)
    checked = []
    monkeypatch.setattr(p.old, 'verify', lambda items, *args, **kwargs: checked.append(deepcopy(items)))
    monkeypatch.setattr(p.old, 'exact_alive', lambda identity: False)
    return values, checked


def test_actual_saved_failure_provenance_is_admitted_without_archive_reads(failed_case):
    values, checked = failed_case
    plan, items, identities = p.prior_evidence()
    assert plan == values['freeze.json'] and len(items) >= 15 and identities
    assert plan['worker_inputs'] in checked


@pytest.mark.parametrize('change', ['not_failed', 'passed_payload', 'different_failure', 'root_exit',
    'bool_root_exit', 'launcher_exit', 'bool_launcher_exit', 'root_cleanup', 'no_actual_launcher_exit',
    'launcher_not_absent', 'execution_passed', 'execution_exit', 'bool_execution_exit',
    'execution_cleanup', 'execution_retry', 'execution_model', 'worker_identity', 'owner_identity',
    'execution_plan', 'execution_request', 'execution_module', 'wrong_game_count', 'wrong_summary_plan', 'alive'])
def test_failure_provenance_rejects_mismatch(failed_case, monkeypatch, change):
    values, _ = failed_case
    failed = values['acceptance/worker/result.json']
    root = values['observed_owner_exit.json']; launcher = values['observed_launcher_exit.json']
    execution = values['acceptance/execution.json']
    if change == 'not_failed': failed['status'] = 'passed'
    if change == 'passed_payload': failed['payload'] = dict(status='passed')
    if change == 'different_failure': failed['error'] = 'Unrelated lost scientific data'
    if change == 'root_exit': root['actual_root_exit'] = 0
    if change == 'bool_root_exit': root['actual_root_exit'] = True
    if change == 'launcher_exit': launcher['actual_launcher_exit'] = 0
    if change == 'bool_launcher_exit': launcher['actual_launcher_exit'] = True
    if change == 'root_cleanup': root['cleanup_errors'] = ['failure']
    if change == 'no_actual_launcher_exit': launcher['actual_exit_observed'] = False
    if change == 'launcher_not_absent': launcher['exact_launcher_absent'] = False
    if change == 'execution_passed': execution['status'] = 'passed'
    if change == 'execution_exit': execution['exit_code'] = 0
    if change == 'bool_execution_exit': execution['exit_code'] = True
    if change == 'execution_cleanup': execution['cleanup_errors'] = ['failure']
    if change == 'execution_retry': execution['retries'] = 1
    if change == 'execution_model': execution['model_work'] = True
    if change == 'worker_identity': failed['identity']['created'] += 1
    if change == 'owner_identity': values['acceptance/owner.json']['identity']['created'] += 1
    if change == 'execution_plan': execution['plan']['sha256'] = '0'*64
    if change == 'execution_request': execution['request']['mode'] = 'play'
    if change == 'execution_module': execution['module'] = 'unrelated.worker'
    if change == 'wrong_game_count': values['main_summary.json']['games'] = 1999
    if change == 'wrong_summary_plan': values['main_summary.json']['plan']['sha256'] = '0'*64
    if change == 'alive': monkeypatch.setattr(p.old, 'exact_alive', lambda identity: True)
    with pytest.raises(ValueError): p.prior_evidence()
