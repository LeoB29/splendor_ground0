"""Immutable semantic phase checkpoints, admitted by fresh content and real exits.

The caller supplies the frozen phase specification and authoritative commit
sequence/previous pointer. Never discover a trusted tip from a receipt itself.
Stored content-epoch receipts describe history; every reuse validates the full
closure again through the caller's current FreshContentEpoch.
"""
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import re

from .content import canonical, digest, descriptor, require, FreshContentEpoch
from tools.splendorust_future_pause_20261122.receipts import safe_path, _path_parts, _not_link
from tools.splendorust_collection4096_resume_20261118_v2.ownership import verify_observations

SPEC_SCHEMA = 'saved_verification_phase_spec_v1'
CANDIDATE_SCHEMA = 'saved_verification_phase_candidate_v1'
COMPLETION_SCHEMA = 'saved_verification_phase_completion_v1'
COMMIT_SCHEMA = 'saved_verification_phase_commit_v1'


def _input_path(item):
    descriptor(item)
    path = Path(item['path'])
    if path.is_absolute():
        require(str(path.absolute()) == item['path'], 'Exact canonical bound external input pathname')
        _path_parts('/'.join(path.parts[1:]))
    else:
        _path_parts(item['path'])


def _items(items):
    require(type(items) is list, 'Explicit artifact list')
    by_path = {}
    for item in items:
        _input_path(item)
        require(item['path'].casefold() not in by_path, 'No duplicate or case-aliased descriptor')
        by_path[item['path'].casefold()] = item
    return sorted(deepcopy(items), key=lambda x: x['path'])


def _merge(items):
    found = {}
    for item in items:
        _input_path(item)
        key = item['path'].casefold()
        require(key not in found or found[key] == item, 'No conflicting closure descriptor')
        found[key] = item
    return sorted(deepcopy(list(found.values())), key=lambda x: x['path'])


def _hash(value):
    return type(value) is str and re.fullmatch('[0-9a-f]{64}', value) is not None


def _dependency(value):
    require(type(value) is dict and set(value) == {'commit', 'phase_key', 'sequence', 'previous'},
            'Exact externally bound dependency reference')
    descriptor(value['commit']); _path_parts(value['commit']['path'])
    require(_hash(value['phase_key']), 'Exact dependency phase key')
    _chain(value['sequence'], value['previous'])


def _chain(sequence, previous):
    require(type(sequence) is int and sequence >= 0, 'Nonnegative integer commit sequence')
    require((sequence == 0) == (previous is None), 'Exact genesis or predecessor pointer')
    if previous is not None:
        descriptor(previous); _path_parts(previous['path'])


def make_phase_spec(*, original_plan, checker_sources, phase, parameters, inputs,
                    path_sets=(), absences=(), dependencies=()):
    """Construct the exact cache key; the caller owns source/closure completeness."""
    descriptor(original_plan); _path_parts(original_plan['path'])
    require(type(phase) is str and re.fullmatch('[a-z][a-z0-9_]{0,79}', phase), 'Canonical phase name')
    require(type(parameters) is dict, 'Explicit phase parameters')
    sources = _items(checker_sources); require(sources, 'Complete nonempty qualified checker-source inventory')
    inputs = _items(inputs)
    sets = deepcopy(list(path_sets)); roots = set()
    for item in sets:
        require(type(item) is dict and set(item) == {'root', 'paths'} and type(item['paths']) is list,
                'Exact complete directory-set obligation')
        _path_parts(item['root']); key = item['root'].casefold()
        require(key not in roots, 'No duplicate directory-set root'); roots.add(key)
        for path in item['paths']: _path_parts(path)
        require(len(item['paths']) == len({x.casefold() for x in item['paths']}), 'No aliased directory entry')
        item['paths'] = sorted(item['paths'])
    sets.sort(key=lambda x: x['root'])
    absent = list(absences)
    for path in absent: _path_parts(path)
    require(len(absent) == len({x.casefold() for x in absent}), 'No aliased absence obligation')
    absent.sort()
    deps = deepcopy(list(dependencies))
    for value in deps: _dependency(value)
    require(len(deps) == len({x['commit']['path'].casefold() for x in deps}) and
            len(deps) == len({x['phase_key'] for x in deps}), 'Unique dependency commits and phases')
    deps.sort(key=lambda x: x['commit']['path'])
    closure = _merge([original_plan, *sources, *inputs])
    names = {x['path'] for x in closure}
    require(not names.intersection(absent), 'Present input cannot be required absent')
    for item in sets:
        require(all(item['root']+'/'+name in names for name in item['paths']),
                'Every exact directory member has a content descriptor')
    body = dict(schema=SPEC_SCHEMA, original_plan=deepcopy(original_plan), checker_sources=sources,
                phase=phase, parameters=deepcopy(parameters), inputs=inputs, path_sets=sets,
                absences=absent, dependencies=deps)
    return dict(body, phase_key=digest(body))


def _spec(value):
    require(type(value) is dict and set(value) == {'schema', 'original_plan', 'checker_sources', 'phase',
            'parameters', 'inputs', 'path_sets', 'absences', 'dependencies', 'phase_key'}, 'Exact phase specification')
    rebuilt = make_phase_spec(**{k: value[k] for k in ('original_plan', 'checker_sources', 'phase',
        'parameters', 'inputs', 'path_sets', 'absences', 'dependencies')})
    require(canonical(rebuilt) == canonical(value), 'Canonical sealed phase specification')
    return value


def _directory(root, relative):
    root = Path(root).absolute(); parts = _path_parts(relative)
    require(root.is_dir(), 'Existing trusted output root')
    for parent in reversed([root, *root.parents]): _not_link(parent)
    current = root
    for part in parts:
        current /= part
        if not current.exists(): current.mkdir()
        _not_link(current); require(current.is_dir(), 'Real checkpoint directory')
    return current


def _write(root, directory, name, value):
    require(name in ('candidate.json', 'completion.json', 'commit.json'), 'Fixed checkpoint filename')
    _directory(root, directory)
    relative = directory+'/'+name
    path = safe_path(root, relative, existing=False)
    temporary = safe_path(root, relative+'.pending', existing=False)
    require(not path.exists(), 'Checkpoint receipts are never overwritten')
    raw = canonical(value)+b'\n'
    with temporary.open('xb') as stream:
        stream.write(raw); stream.flush(); os.fsync(stream.fileno())
    require(not path.exists(), 'No competing checkpoint publication')
    _not_link(temporary); os.rename(temporary, path)
    return dict(path=relative, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def _read(epoch, item):
    descriptor(item); _path_parts(item['path'])
    def unique(pairs):
        out = {}
        for key, value in pairs:
            require(key not in out, 'No duplicate JSON keys'); out[key] = value
        return out
    return json.loads(epoch.read_verified(item), object_pairs_hook=unique,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError('Nonfinite receipt')))


def _epoch(root, epoch):
    require(type(epoch) is FreshContentEpoch, 'Qualified live content-epoch authority')
    require(Path(root).absolute() == Path(epoch.root).absolute(), 'Fresh content epoch for this exact root')


def _alive(identity):
    import psutil
    try: return psutil.Process(identity['pid']).create_time() == identity['created']
    except psutil.NoSuchProcess: return False


def _identity(value):
    require(type(value) is dict and set(value) == {'pid', 'created'} and type(value['pid']) is int and value['pid'] > 0
            and type(value['created']) in (int, float) and math.isfinite(value['created']) and value['created'] > 0,
            'Exact process birth identity')


def write_candidate(root, attempt_dir, spec, worker_result):
    """Only a pending candidate. It conveys no exit, content or acceptance claim."""
    _spec(spec); descriptor(worker_result); _path_parts(worker_result['path'])
    require(worker_result['path'].startswith(attempt_dir+'/'), 'Result belongs to this exclusive phase attempt')
    return _write(root, attempt_dir, 'candidate.json', dict(schema=CANDIDATE_SCHEMA,
                  status='pending_exit_and_commit', phase_key=spec['phase_key'], worker_result=deepcopy(worker_result)))


def _candidate_and_exit(epoch, candidate_item, execution_item, spec, exact_alive, verify_ownership):
    candidate = _read(epoch, candidate_item)
    require(set(candidate) == {'schema', 'status', 'phase_key', 'worker_result'} and
            candidate['schema'] == CANDIDATE_SCHEMA and candidate['status'] == 'pending_exit_and_commit' and
            candidate['phase_key'] == spec['phase_key'], 'Exact pending phase candidate')
    directory = str(Path(candidate_item['path']).parent).replace('\\', '/')
    require(candidate['worker_result']['path'].startswith(directory+'/'),
            'Worker result belongs to the exact candidate attempt')
    result = _read(epoch, candidate['worker_result']); execution = _read(epoch, execution_item)
    require(execution['status'] == 'passed' and type(execution['actual_exit_code']) is int and
            execution['actual_exit_code'] == 0 and execution['cleanup_errors'] == [] and execution['error'] is None,
            'Actually observed clean phase-worker exit0')
    require(result['status'] == 'passed' and result['error'] is None and
            result['identity'] == execution['identity'] and execution['result'] == candidate['worker_result'],
            'Exact passed result of the actually exited worker')
    for value in (result, execution):
        _identity(value['identity'])
        require(value['phase_key'] == spec['phase_key'] and value['original_plan'] == spec['original_plan'],
                'Exact executed phase and original scientific plan')
        require(all(type(value[k]) is int and value[k] == 0 for k in ('model_calls', 'new_games', 'retries')),
                'Saved-only phase; no model, game or retry')
    proof = verify_ownership(execution)
    require(type(proof) is dict and proof, 'Qualified kernel ownership verification must succeed')
    identities = [execution['identity'], *execution['observed_owned_identities']]
    require(execution['identity'] in execution['observed_owned_identities'], 'Executed root belongs to recorded ownership')
    for identity in identities:
        _identity(identity)
        require(exact_alive(identity) is False, 'Every exact phase-worker identity is absent')
    return candidate, result, execution, proof


def _fresh(epoch, spec):
    closure = _merge([spec['original_plan'], *spec['checker_sources'], *spec['inputs']])
    receipt = epoch.verify_closure(closure, spec['path_sets'], spec['absences'])
    require(epoch.assert_receipt(receipt, closure, spec['path_sets'], spec['absences']) is True,
            'Authenticated current content-epoch receipt')
    return receipt


def _dependencies(root, epoch, spec, exact_alive, verify_ownership, active):
    for dependency in spec['dependencies']:
        commit = _read(epoch, dependency['commit'])
        completion = _read(epoch, commit['completion'])
        child = _spec(completion['spec'])
        require(child['phase_key'] == dependency['phase_key'] and child['original_plan'] == spec['original_plan'] and
                child['checker_sources'] == spec['checker_sources'], 'Dependency has same frozen science and complete checker inventory')
        _validate(root, dependency['commit'], child, epoch, dependency['sequence'], dependency['previous'],
                  exact_alive, verify_ownership, active)


def _previous(epoch, sequence, previous):
    _chain(sequence, previous)
    if previous is not None:
        old = _read(epoch, previous)
        require(old['schema'] == COMMIT_SCHEMA and old['status'] == 'committed' and
                type(old['sequence']) is int and old['sequence']+1 == sequence,
                'Exact parent-authorized immediately preceding commit')


def publish_completion(root, attempt_dir, spec, candidate, execution, *, epoch,
                       sequence, trusted_previous, exact_alive=_alive, verify_ownership=verify_observations):
    """Parent-only commit after clean actual exit and all current content checks.

    ``sequence``/``trusted_previous`` come from the coordinator, never from a
    candidate. Keep a failed/pending attempt intact and allocate a new directory.
    """
    _epoch(root, epoch); _spec(spec); _previous(epoch, sequence, trusted_previous)
    require(candidate['path'] == attempt_dir+'/candidate.json' and execution['path'].startswith(attempt_dir+'/'),
            'Candidate and observed exit belong to this exact attempt')
    _, _, _, ownership = _candidate_and_exit(epoch, candidate, execution, spec, exact_alive, verify_ownership)
    _dependencies(root, epoch, spec, exact_alive, verify_ownership, set())
    receipt = _fresh(epoch, spec)
    completion = _write(root, attempt_dir, 'completion.json', dict(schema=COMPLETION_SCHEMA, status='complete',
        spec=deepcopy(spec), candidate=deepcopy(candidate), execution=deepcopy(execution),
        content_receipt=receipt, ownership=ownership, all_exact_workers_absent=True,
        scientific_acceptance_granted=False))
    commit = _write(root, attempt_dir, 'commit.json', dict(schema=COMMIT_SCHEMA, status='committed',
        phase_key=spec['phase_key'], sequence=sequence, previous=deepcopy(trusted_previous), completion=completion))
    return dict(commit=commit, phase_key=spec['phase_key'], sequence=sequence, previous=deepcopy(trusted_previous))


def _validate(root, trusted_commit, expected_spec, epoch, sequence, previous, exact_alive, verify_ownership, active):
    _epoch(root, epoch); _spec(expected_spec); _chain(sequence, previous)
    marker = digest(trusted_commit)
    require(marker not in active, 'No cyclic dependency checkpoint chain')
    active.add(marker)
    try:
        commit = _read(epoch, trusted_commit)
        require(set(commit) == {'schema', 'status', 'phase_key', 'sequence', 'previous', 'completion'} and
                commit['schema'] == COMMIT_SCHEMA and commit['status'] == 'committed' and
                type(commit['sequence']) is int and commit['sequence'] == sequence and commit['previous'] == previous and
                commit['phase_key'] == expected_spec['phase_key'], 'Exact trusted committed phase; no rollback or swapped node')
        _previous(epoch, sequence, previous)
        completion = _read(epoch, commit['completion'])
        require(set(completion) == {'schema', 'status', 'spec', 'candidate', 'execution', 'content_receipt',
                'ownership', 'all_exact_workers_absent', 'scientific_acceptance_granted'} and
                completion['schema'] == COMPLETION_SCHEMA and completion['status'] == 'complete' and
                canonical(completion['spec']) == canonical(expected_spec) and
                completion['all_exact_workers_absent'] is True and completion['scientific_acceptance_granted'] is False,
                'Exact complete semantic proof with explicit acceptance limit')
        directory = str(Path(trusted_commit['path']).parent).replace('\\', '/')
        require(commit['completion']['path'] == directory+'/completion.json' and
                completion['candidate']['path'] == directory+'/candidate.json' and
                completion['execution']['path'].startswith(directory+'/'), 'Exclusive immutable attempt publication chain')
        _, _, _, ownership = _candidate_and_exit(epoch, completion['candidate'], completion['execution'],
                                                expected_spec, exact_alive, verify_ownership)
        require(ownership == completion['ownership'], 'Exact saved kernel ownership proof')
        _dependencies(root, epoch, expected_spec, exact_alive, verify_ownership, active)
        receipt = _fresh(epoch, expected_spec)
        return dict(status='passed_semantic_phase_reuse', commit=deepcopy(trusted_commit),
                    phase_key=expected_spec['phase_key'], content_receipt=receipt,
                    prior_content_receipt_reused=False, scientific_acceptance_granted=False)
    finally:
        active.remove(marker)


def validate_completion(root, trusted_commit, expected_spec, *, epoch, expected_sequence,
                        expected_previous, exact_alive=_alive, verify_ownership=verify_observations):
    """Reuse only the externally selected commit after fresh transitive content checks."""
    return _validate(root, trusted_commit, expected_spec, epoch, expected_sequence, expected_previous,
                     exact_alive, verify_ownership, set())
