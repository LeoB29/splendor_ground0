"""Tiny semantic/exit/cache fixtures only; no original archive or model reads."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path

import pytest

from tools.splendorust_phased_verification_20261124 import checkpoints as p
from tools.splendorust_phased_verification_20261124.content import FreshContentEpoch
from tools.splendorust_collection4096_resume_20261118_v2.ownership import METHOD, FILETIME_EPOCH


def write(root, name, value, *, raw=False):
    path = root/name; path.parent.mkdir(parents=True, exist_ok=True)
    data = value if raw else p.canonical(value)+b'\n'
    path.write_bytes(data)
    return dict(path=name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def load(root, item):
    return json.loads((root/item['path']).read_bytes())


@pytest.fixture
def case(tmp_path):
    plan = write(tmp_path, 'config/plan.json', dict(deadline=1000, science='fixed'))
    source = write(tmp_path, 'checker/source.py', b'qualified checker', raw=True)
    data = write(tmp_path, 'evidence/data.json', dict(value=7))
    spec = p.make_phase_spec(original_plan=plan, checker_sources=[source], phase='lane_ledger',
        parameters=dict(lane=0), inputs=[data], path_sets=[dict(root='evidence', paths=['data.json'])],
        absences=['evidence/failed.json'])
    return tmp_path, spec


def attempt(root, spec, name='attempts/a0', *, change=None):
    identity = dict(pid=9999999, created=1700000000.)
    result = dict(status='passed', error=None, phase_key=spec['phase_key'], original_plan=spec['original_plan'],
                  identity=identity, model_calls=0, new_games=0, retries=0, payload=dict(checked=1))
    execution = dict(status='passed', error=None, phase_key=spec['phase_key'], original_plan=spec['original_plan'],
        identity=identity, model_calls=0, new_games=0, retries=0, actual_exit_code=0, cleanup_errors=[],
        observed_owned_identities=[identity], ownership_method=METHOD,
        job_membership_observations=[dict(identity=identity, method=METHOD,
            creation_filetime=FILETIME_EPOCH+1700000000*10000000, retained_job_handle=42,
            kernel_membership=True, live_handle_checked=True)])
    if change is not None: change(result, execution)
    result_item = write(root, name+'/result.json', result)
    execution.setdefault('result', result_item)
    exit_item = write(root, name+'/observed_exit.json', execution)
    candidate = p.write_candidate(root, name, spec, result_item)
    return name, candidate, exit_item


def publish(root, spec, attempt_data, *, sequence=0, previous=None, epoch=None):
    name, candidate, execution = attempt_data
    return p.publish_completion(root, name, spec, candidate, execution, epoch=epoch or FreshContentEpoch(root),
                                sequence=sequence, trusted_previous=previous, exact_alive=lambda _: False)


def reuse(root, spec, reference, *, epoch=None, **changes):
    options = dict(epoch=epoch or FreshContentEpoch(root), expected_sequence=reference['sequence'],
                   expected_previous=reference['previous'], exact_alive=lambda _: False)
    options.update(changes)
    return p.validate_completion(root, reference['commit'], spec, **options)


def test_complete_clean_phase_reuses_only_after_fresh_content(case):
    root, spec = case
    before = FreshContentEpoch(root)
    reference = publish(root, spec, attempt(root, spec), epoch=before)
    before.finish()
    current = FreshContentEpoch(root)
    proof = reuse(root, spec, reference, epoch=current)
    assert proof['status'] == 'passed_semantic_phase_reuse'
    assert proof['prior_content_receipt_reused'] is False
    assert proof['content_receipt']['epoch_id'] != before.epoch_id
    assert proof['scientific_acceptance_granted'] is False
    assert current.files_hashed >= 7
    old_count = current.files_hashed
    reuse(root, spec, reference, epoch=current)
    assert current.files_hashed == old_count
    assert current.finish()['exact_path_sets'] is True


@pytest.mark.parametrize('field', ['original_plan', 'checker_sources', 'parameters', 'inputs', 'path_sets', 'absences', 'phase'])
def test_phase_key_binds_every_semantic_scope_field(case, field):
    _, spec = case
    body = {key: deepcopy(value) for key, value in spec.items() if key not in ('schema', 'phase_key')}
    if field == 'original_plan': body[field]['sha256'] = '1'*64
    if field == 'checker_sources': body[field][0]['sha256'] = '1'*64
    if field == 'parameters': body[field]['lane'] = 1
    if field == 'inputs': body[field][0]['sha256'] = '1'*64
    if field == 'path_sets': body[field] = []
    if field == 'absences': body[field] = []
    if field == 'phase': body[field] = 'another_phase'
    assert p.make_phase_spec(**body)['phase_key'] != spec['phase_key']


@pytest.mark.parametrize('change', ['exit_one', 'exit_bool', 'failed_status', 'cleanup', 'error', 'worker_failed',
    'worker_error', 'worker_identity', 'wrong_result', 'wrong_phase', 'wrong_plan', 'model', 'game', 'retry',
    'bool_count', 'no_ownership', 'unobserved_root', 'false_membership', 'false_handle', 'wrong_birth'])
def test_candidate_cannot_promote_without_exact_passed_exit(case, change):
    root, spec = case
    def mutate(result, execution):
        if change == 'exit_one': execution['actual_exit_code'] = 1
        if change == 'exit_bool': execution['actual_exit_code'] = False
        if change == 'failed_status': execution['status'] = 'failed'
        if change == 'cleanup': execution['cleanup_errors'] = ['failure']
        if change == 'error': execution['error'] = 'failure'
        if change == 'worker_failed': result['status'] = 'failed'
        if change == 'worker_error': result['error'] = 'failure'
        if change == 'worker_identity': result['identity'] = dict(pid=9999998, created=1700000000.)
        if change == 'wrong_result': execution['result'] = dict(spec['inputs'][0])
        if change == 'wrong_phase': execution['phase_key'] = '0'*64
        if change == 'wrong_plan': execution['original_plan'] = dict(spec['original_plan'], sha256='0'*64)
        if change == 'model': execution['model_calls'] = 1
        if change == 'game': result['new_games'] = 1
        if change == 'retry': execution['retries'] = 1
        if change == 'bool_count': result['retries'] = False
        if change == 'no_ownership': execution['ownership_method'] = 'claimed'
        if change == 'unobserved_root': execution['observed_owned_identities'] = []
        if change == 'false_membership': execution['job_membership_observations'][0]['kernel_membership'] = False
        if change == 'false_handle': execution['job_membership_observations'][0]['live_handle_checked'] = False
        if change == 'wrong_birth': execution['job_membership_observations'][0]['creation_filetime'] += 10000000
    data = attempt(root, spec, change=mutate)
    with pytest.raises(ValueError): publish(root, spec, data)
    assert (root/data[0]/'candidate.json').exists()
    assert not (root/data[0]/'completion.json').exists()
    assert not (root/data[0]/'commit.json').exists()


def test_live_or_wrong_root_epoch_cannot_publish(case, tmp_path_factory):
    root, spec = case
    name, candidate, execution = attempt(root, spec)
    with pytest.raises(ValueError, match='absent'):
        p.publish_completion(root, name, spec, candidate, execution, epoch=FreshContentEpoch(root),
            sequence=0, trusted_previous=None, exact_alive=lambda _: True)
    other = tmp_path_factory.mktemp('wrong-root')
    with pytest.raises(ValueError, match='exact root'):
        publish(root, spec, (name, candidate, execution), epoch=FreshContentEpoch(other))


@pytest.mark.parametrize('target', ['input', 'source', 'plan', 'result', 'execution'])
def test_new_epoch_detects_same_size_restored_mtime_corruption(case, target):
    root, spec = case
    data = attempt(root, spec); reference = publish(root, spec, data)
    paths = dict(input=spec['inputs'][0]['path'], source=spec['checker_sources'][0]['path'],
                 plan=spec['original_plan']['path'], result=data[0]+'/result.json', execution=data[2]['path'])
    path = root/paths[target]; saved = path.stat(); raw = path.read_bytes()
    path.write_bytes(b'X'+raw[1:]); os.utime(path, ns=(saved.st_atime_ns, saved.st_mtime_ns))
    assert path.stat().st_size == saved.st_size and path.stat().st_mtime_ns == saved.st_mtime_ns
    with pytest.raises(ValueError): reuse(root, spec, reference)


@pytest.mark.parametrize('change', ['extra_file', 'missing_file', 'absence_appears', 'source_key', 'config_key'])
def test_cache_rejects_inventory_absence_or_configuration_changes(case, change):
    root, spec = case
    reference = publish(root, spec, attempt(root, spec))
    if change == 'extra_file': write(root, 'evidence/extra.json', dict(extra=True))
    if change == 'missing_file': (root/spec['inputs'][0]['path']).unlink()
    if change == 'absence_appears': write(root, 'evidence/failed.json', dict(failed=True))
    if change in ('source_key', 'config_key'):
        spec = deepcopy(spec)
        if change == 'source_key': spec['checker_sources'][0]['sha256'] = '1'*64
        else: spec['parameters']['lane'] = 1
        spec = p.make_phase_spec(**{k:v for k,v in spec.items() if k not in ('schema','phase_key')})
    with pytest.raises((ValueError, FileNotFoundError)): reuse(root, spec, reference)


def test_partial_completion_is_pending_and_failed_attempt_never_overwritten(case, monkeypatch):
    root, spec = case
    data = attempt(root, spec); real = p._write
    def stop_before_commit(root, directory, name, value):
        if name == 'commit.json': raise RuntimeError('simulated parent interruption')
        return real(root, directory, name, value)
    with monkeypatch.context() as patch:
        patch.setattr(p, '_write', stop_before_commit)
        with pytest.raises(RuntimeError): publish(root, spec, data)
    assert (root/data[0]/'completion.json').exists() and not (root/data[0]/'commit.json').exists()
    with pytest.raises(ValueError): publish(root, spec, data)
    reference = publish(root, spec, attempt(root, spec, 'attempts/a1'))
    assert reuse(root, spec, reference)['status'] == 'passed_semantic_phase_reuse'
    assert (root/data[0]/'candidate.json').exists()


def test_candidate_or_completion_file_is_never_a_trusted_commit(case):
    root, spec = case
    data = attempt(root, spec); reference = publish(root, spec, data)
    completion = load(root, reference['commit'])['completion']
    for item in (data[1], completion):
        with pytest.raises(ValueError):
            p.validate_completion(root, item, spec, epoch=FreshContentEpoch(root), expected_sequence=0,
                                  expected_previous=None, exact_alive=lambda _: False)


def test_atomic_pending_file_blocks_publication_and_is_preserved(case):
    root, spec = case
    data = attempt(root, spec)
    write(root, data[0]+'/commit.json.pending', b'partial interrupted bytes', raw=True)
    with pytest.raises(FileExistsError): publish(root, spec, data)
    assert (root/data[0]/'commit.json.pending').read_bytes() == b'partial interrupted bytes'
    assert not (root/data[0]/'commit.json').exists()


def test_dependency_reuse_validates_transitive_content_and_chain(case):
    root, first = case
    reference = publish(root, first, attempt(root, first))
    second = p.make_phase_spec(original_plan=first['original_plan'], checker_sources=first['checker_sources'],
        phase='block_closure', parameters={}, inputs=[], dependencies=[reference])
    final = publish(root, second, attempt(root, second, 'attempts/a1'), sequence=1, previous=reference['commit'])
    epoch = FreshContentEpoch(root)
    proof = reuse(root, second, final, epoch=epoch)
    assert proof['status'] == 'passed_semantic_phase_reuse'
    assert first['inputs'][0]['path'] in epoch._files
    with pytest.raises(ValueError): reuse(root, first, reference, expected_sequence=1, expected_previous=reference['commit'])
    path = root/first['inputs'][0]['path']; path.write_bytes(b'X'*path.stat().st_size)
    with pytest.raises(ValueError): reuse(root, second, final)


def test_failed_dependency_or_wrong_scientific_scope_never_promotes(case):
    root, first = case
    reference = publish(root, first, attempt(root, first))
    commit = load(root, reference['commit']); commit['status'] = 'failed'
    changed = write(root, 'forged/commit.json', commit)
    dep = dict(reference, commit=changed)
    second = p.make_phase_spec(original_plan=first['original_plan'], checker_sources=first['checker_sources'],
        phase='block_closure', parameters={}, inputs=[], dependencies=[dep])
    with pytest.raises(ValueError): publish(root, second, attempt(root, second, 'attempts/a1'))


@pytest.mark.parametrize('sequence,previous', [(True,None),(1,None),(0,{'path':'x','bytes':0,'sha256':'0'*64}),(-1,None)])
def test_parent_authoritative_chain_cannot_skip_or_invent_genesis(case, sequence, previous):
    root, spec = case
    with pytest.raises(ValueError): publish(root, spec, attempt(root, spec), sequence=sequence, previous=previous)


@pytest.mark.parametrize('directory', ['../outside', '/absolute', 'C:/outside', 'a\\b', 'a/../b', 'a//b',
                                     'a/b.', 'a/b ', 'a/CON.txt', 'a/b:stream'])
def test_write_paths_are_canonical_and_contained(case, directory):
    root, spec = case
    with pytest.raises(ValueError):
        p.write_candidate(root, directory, spec, dict(path=directory+'/result.json', bytes=0, sha256='0'*64))


def test_unbound_directory_entry_cannot_be_omitted_from_content_closure(case):
    _, spec = case
    body = {k:v for k,v in spec.items() if k not in ('schema','phase_key')}
    body['path_sets'] = [dict(root='evidence', paths=['data.json', 'unbound.json'])]
    with pytest.raises(ValueError, match='content descriptor'): p.make_phase_spec(**body)


def test_external_runtime_source_requires_exact_current_epoch_allowlist(case, tmp_path_factory):
    root, spec = case
    external_root = tmp_path_factory.mktemp('external-runtime')
    external = write(external_root, 'runtime.dll', b'fixed runtime', raw=True)
    external['path'] = str(external_root/external['path'])
    body = {k:deepcopy(v) for k,v in spec.items() if k not in ('schema','phase_key')}
    body['checker_sources'].append(external); spec = p.make_phase_spec(**body)
    data = attempt(root, spec)
    with pytest.raises(ValueError, match='allowlist'): publish(root, spec, data)
    reference = publish(root, spec, data, epoch=FreshContentEpoch(root, external_inputs=[external]))
    with pytest.raises(ValueError, match='allowlist'): reuse(root, spec, reference)
    assert reuse(root, spec, reference, epoch=FreshContentEpoch(root, external_inputs=[external]))['status'] == 'passed_semantic_phase_reuse'


def test_linked_publication_directory_cannot_write(case):
    root, spec = case
    target = root/'real'; target.mkdir(); link = root/'linked'
    try: link.symlink_to(target, target_is_directory=True)
    except OSError:
        import subprocess
        result = subprocess.run(['cmd','/c','mklink','/J',str(link),str(target)],capture_output=True)
        assert result.returncode == 0
    try:
        with pytest.raises(ValueError):
            p.write_candidate(root, 'linked', spec, dict(path='linked/result.json',bytes=0,sha256='0'*64))
        assert not (target/'candidate.json').exists()
    finally:
        link.rmdir() if link.is_dir() and not link.is_symlink() else link.unlink()
