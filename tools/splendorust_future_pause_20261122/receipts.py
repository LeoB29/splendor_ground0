"""Future semantic-checkpoint reuse; never a claim of fresh archive integrity.

The caller must hold a trusted latest checkpoint digest outside the mutable
checkpoint itself (for example in an independently authenticated coordinator
record). A SHA seal is an integrity check, not a signature. This module neither
qualifies a checker nor turns arbitrary old receipts into qualified receipts.
Only an independently qualified checker may issue the semantic receipt schema.
Historical raw evidence is deliberately not opened by fast verification. Its
full final integrity audit remains mandatory before scientific acceptance.
"""
from pathlib import Path, PurePosixPath
import hashlib
import json
import math
import os
import re
import stat

SCHEMA = 'future_semantic_checkpoint_v1'
RECEIPT_SCHEMA = 'future_verified_semantic_receipt_v1'
CHECKS = ('ledger', 'clock', 'ownership', 'replay', 'rules', 'source_partition')
MAX_JSON_BYTES = 8 * 1024 * 1024
MAX_BINDINGS = 4096
HEX = re.compile(r'^[0-9a-f]{64}$')


def require(value, message):
    if not value:
        raise ValueError('CHECKPOINT: ' + message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False, allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode('utf-8')).hexdigest()


def _unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, 'Duplicate JSON key')
        result[key] = value
    return result


def _hash(value):
    return isinstance(value, str) and HEX.fullmatch(value) is not None


def _not_link(path):
    info = path.lstat()
    require(not stat.S_ISLNK(info.st_mode) and
            not (getattr(info, 'st_file_attributes', 0) & 0x400),
            'No symlink, junction or other reparse point: ' + str(path))


def _path_parts(relative):
    require(isinstance(relative, str) and relative and '\\' not in relative and
            ':' not in relative and not any(ord(x) < 32 for x in relative),
            'Canonical relative POSIX pathname required')
    parts = relative.split('/')
    require(not PurePosixPath(relative).is_absolute() and all(
        p and p not in ('.', '..') and p[-1] not in (' ', '.') for p in parts),
        'No traversal, empty components or pathname aliases')
    reserved = {'CON', 'PRN', 'AUX', 'NUL', *('COM'+str(i) for i in range(1, 10)),
                *('LPT'+str(i) for i in range(1, 10))}
    require(all(p.split('.')[0].upper() not in reserved for p in parts),
            'No Windows device pathname')
    return parts


def safe_path(root, relative, *, existing=True):
    """Portable canonical relative paths; also rejects Windows aliases/ADS."""
    parts = _path_parts(relative)
    root = Path(root).absolute()
    require(root.is_dir(), 'Existing trusted artifact root required')
    # Reject a linked ancestor of the supplied root as well as linked children.
    for ancestor in reversed([root, *root.parents]):
        _not_link(ancestor)
    current = root
    for index, part in enumerate(parts):
        current = current / part
        if current.exists() or current.is_symlink():
            _not_link(current)
            if index < len(parts)-1:
                require(current.is_dir(), 'Artifact parent must be a directory')
        else:
            require(not existing and index == len(parts)-1,
                    'Missing artifact or parent directory')
    require(current.absolute().is_relative_to(root), 'Artifact remains within root')
    if existing:
        require(current.is_file(), 'Artifact is a regular file')
    return current


def _descriptor(item):
    require(isinstance(item, dict) and set(item) == {'path', 'bytes', 'sha256'} and
            isinstance(item['path'], str) and type(item['bytes']) is int and
            item['bytes'] >= 0 and _hash(item['sha256']), 'Exact artifact descriptor')
    _path_parts(item['path'])


def artifact(root, relative, *, max_bytes=None):
    path = safe_path(root, relative)
    size = path.stat().st_size
    require(max_bytes is None or size <= max_bytes, 'Artifact exceeds bounded size')
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    require(path.stat().st_size == size, 'Artifact changed during hashing')
    return dict(path=relative, bytes=size, sha256=h.hexdigest())


def verify_artifact(root, item, *, max_bytes=None):
    _descriptor(item)
    actual = artifact(root, item['path'], max_bytes=max_bytes)
    require(actual == item, 'Artifact bytes or digest changed: ' + item['path'])
    return actual


def _read(root, item):
    verify_artifact(root, item, max_bytes=MAX_JSON_BYTES)
    data = safe_path(root, item['path']).read_bytes()
    require(len(data) == item['bytes'] and hashlib.sha256(data).hexdigest() == item['sha256'],
            'JSON bytes changed between authentication and reading')
    value = json.loads(data.decode('utf-8'), object_pairs_hook=_unique,
                       parse_constant=lambda x: (_ for _ in ()).throw(ValueError('Nonfinite JSON')))
    require(data == (canonical(value)+'\n').encode('utf-8'), 'Canonical JSON framing')
    return value


def _items(items):
    require(isinstance(items, list) and len(items) <= MAX_BINDINGS, 'Bounded artifact list')
    for item in items:
        _descriptor(item)
    require(len({i['path'].casefold() for i in items}) == len(items),
            'No duplicate or case-aliased artifact')


def _scope(scope):
    require(isinstance(scope, dict) and set(scope) == {
        'run_id', 'science_sha256', 'rules', 'models', 'sources', 'schedule',
        'model_deadline_utc', 'total_deadline_utc'}, 'Exact scientific scope fields')
    require(isinstance(scope['run_id'], str) and scope['run_id'] and
            _hash(scope['science_sha256']), 'Exact run and scientific identity')
    for key in ('rules', 'models', 'sources', 'schedule'):
        _items(scope[key]); require(scope[key], 'Nonempty scientific binding: '+key)
    for key in ('model_deadline_utc', 'total_deadline_utc'):
        require(type(scope[key]) in (int, float) and math.isfinite(scope[key]) and
                scope[key] > 0, 'Finite absolute original UTC deadline')
    require(scope['model_deadline_utc'] <= scope['total_deadline_utc'], 'Deadline ordering')


def _inventory(inventory):
    require(isinstance(inventory, dict) and set(inventory) == {'games', 'decisions', 'replays'},
            'Exact cumulative verified game/decision/replay inventory')
    for value in inventory.values():
        require(isinstance(value, dict) and set(value) == {'count', 'sha256'} and
                type(value['count']) is int and value['count'] >= 0 and _hash(value['sha256']),
                'Explicit count and digest for every verified inventory')


def inventory_from_ids(*, games, decisions, replays):
    """Ordered IDs may be strings or canonical JSON identity objects."""
    result = {}
    for key, values in (('games', games), ('decisions', decisions), ('replays', replays)):
        require(isinstance(values, list), 'Ordered identity list required')
        encoded = [canonical(value) for value in values]
        require(len(encoded) == len(set(encoded)), 'No duplicated '+key+' identity')
        result[key] = dict(count=len(values), sha256=digest(values))
    return result


def _semantic_receipts(root, receipts, scope, inventory, checkers):
    _items(receipts); _items(checkers)
    require(checkers, 'Trusted qualified checker source bindings required')
    require(receipts or all(x['count'] == 0 for x in inventory.values()),
            'Nonempty verified evidence requires passed semantic receipts')
    for checker in checkers:
        verify_artifact(root, checker)
    for item in receipts:
        receipt = _read(root, item)
        required = {'schema', 'status', 'complete', 'scope_sha256',
                    'inventory', 'checker_sources', 'checks'}
        require(set(receipt) in (required, required | {'evidence'}),
                'Exact qualified semantic receipt shape')
        require(receipt['schema'] == RECEIPT_SCHEMA and receipt['status'] == 'passed' and
                receipt['complete'] is True and receipt['scope_sha256'] == digest(scope),
                'Only complete passed receipts for this exact run/scope')
        require(receipt['inventory'] == inventory and receipt['checker_sources'] == checkers,
                'Exact independently trusted inventory and qualified checker')
        require(set(receipt['checks']) == set(CHECKS) and
                all(receipt['checks'][key] is True for key in CHECKS),
                'Every required prior semantic check passed')
        if 'evidence' in receipt:
            evidence = receipt['evidence']
            require(isinstance(evidence, dict), 'Bound prior verification evidence metadata')
            if 'ordered_ids' in evidence:
                ids = evidence['ordered_ids']
                require(isinstance(ids, dict) and set(ids) == {'games', 'decisions', 'replays'} and
                        inventory_from_ids(**ids) == inventory,
                        'Recorded ordered IDs equal the exact trusted inventory')
            if 'archive_manifests' in evidence:
                _items(evidence['archive_manifests'])
            # Archive manifests and prior audit details in this metadata are
            # hash-bound attestations, never silently read or freshly validated.


def build_checkpoint(root, *, scope, sequence, previous_sha256, coordinator_state,
                     inventory, verification_receipts, checker_sources, new_tail=None):
    """Seal existing qualified evidence. Does not itself issue verification."""
    _scope(scope); _inventory(inventory)
    require(type(sequence) is int and sequence >= 0 and
            ((sequence == 0 and previous_sha256 is None) or
             (sequence > 0 and _hash(previous_sha256))), 'Checkpoint chain origin/sequence')
    require(isinstance(coordinator_state, dict), 'Explicit coordinator state required')
    new_tail = [] if new_tail is None else new_tail
    _items(new_tail)
    _semantic_receipts(root, verification_receipts, scope, inventory, checker_sources)
    for key in ('rules', 'models', 'sources', 'schedule'):
        for item in scope[key]: verify_artifact(root, item)
    for item in new_tail: verify_artifact(root, item)
    payload = dict(scope=scope, sequence=sequence, previous_sha256=previous_sha256,
        coordinator_state=coordinator_state, coordinator_state_sha256=digest(coordinator_state),
        inventory=inventory, verification_receipts=verification_receipts,
        checker_sources=checker_sources, new_tail=new_tail,
        evidence_semantics='previously_verified_evidence_reused',
        raw_archive_rehashed=False, final_integrity_required=True,
        scientific_acceptance_granted=False)
    capsule = dict(schema=SCHEMA, payload=payload, payload_sha256=digest(payload))
    require(len(canonical(capsule).encode()) <= MAX_JSON_BYTES, 'Bounded checkpoint capsule')
    return dict(capsule=capsule, digest=digest(capsule))


def write_checkpoint(root, relativepath, capsule):
    """Exclusive durable publication; returns an immutable descriptor and tip."""
    path = safe_path(root, relativepath, existing=False)
    require(not path.exists(), 'Never overwrite a published checkpoint')
    require(capsule['schema'] == SCHEMA and capsule['payload_sha256'] == digest(capsule['payload']),
            'Valid capsule seal before publication')
    data = (canonical(capsule)+'\n').encode('utf-8')
    require(len(data) <= MAX_JSON_BYTES, 'Bounded checkpoint publication')
    with path.open('xb') as stream:
        stream.write(data); stream.flush(); os.fsync(stream.fileno())
    return dict(artifact=artifact(root, relativepath), digest=digest(capsule))


def verify_checkpoint(root, item, *, expected_scope, expected_sequence,
                      expected_previous_sha256, trusted_tip_sha256,
                      trusted_checker_sources, expected_inventory):
    """Fast semantic reuse. Trust anchors must come from outside this capsule."""
    _scope(expected_scope); _inventory(expected_inventory); _items(trusted_checker_sources)
    require(type(expected_sequence) is int and expected_sequence >= 0,
            'Trusted nonnegative integer checkpoint sequence')
    require(_hash(trusted_tip_sha256), 'External trusted latest tip is mandatory')
    capsule = _read(root, item)
    require(set(capsule) == {'schema', 'payload', 'payload_sha256'} and
            capsule['schema'] == SCHEMA and digest(capsule) == trusted_tip_sha256,
            'Exact latest trusted checkpoint, not a stale/swapped/self-asserted tip')
    payload = capsule['payload']
    require(capsule['payload_sha256'] == digest(payload), 'Checkpoint payload seal')
    expected_fields = {'scope', 'sequence', 'previous_sha256', 'coordinator_state',
        'coordinator_state_sha256', 'inventory', 'verification_receipts', 'checker_sources',
        'new_tail', 'evidence_semantics', 'raw_archive_rehashed', 'final_integrity_required',
        'scientific_acceptance_granted'}
    require(set(payload) == expected_fields, 'Exact capsule payload shape')
    require(type(payload['sequence']) is int and payload['sequence'] == expected_sequence and
            payload['previous_sha256'] == expected_previous_sha256 and payload['scope'] == expected_scope,
            'No rollback, skipped chain link, new run, changed player/rules/source/schedule/deadline')
    require((expected_sequence == 0 and expected_previous_sha256 is None) or
            (expected_sequence > 0 and _hash(expected_previous_sha256)), 'Trusted chain origin')
    require(isinstance(payload['coordinator_state'], dict) and
            payload['coordinator_state_sha256'] == digest(payload['coordinator_state']),
            'Coordinator state binds the sealed checkpoint')
    require(payload['inventory'] == expected_inventory and
            payload['checker_sources'] == trusted_checker_sources, 'Exact trusted verified scope')
    require(payload['evidence_semantics'] == 'previously_verified_evidence_reused' and
            payload['raw_archive_rehashed'] is False and payload['final_integrity_required'] is True and
            payload['scientific_acceptance_granted'] is False, 'No false fresh-integrity or acceptance claim')
    _semantic_receipts(root, payload['verification_receipts'], expected_scope,
                       expected_inventory, trusted_checker_sources)
    for key in ('rules', 'models', 'sources', 'schedule'):
        for binding in expected_scope[key]: verify_artifact(root, binding)
    _items(payload['new_tail'])
    for binding in payload['new_tail']: verify_artifact(root, binding)
    return dict(status='passed_semantic_checkpoint_reuse', checkpoint=item,
                trusted_tip_sha256=trusted_tip_sha256, sequence=expected_sequence,
                coordinator_state=payload['coordinator_state'], inventory=expected_inventory,
                previously_verified_evidence_reused=True, raw_archive_rehashed=False,
                final_integrity_required=True, scientific_acceptance_granted=False,
                new_tail_verified=len(payload['new_tail']))
