"""Exhaustive archive manifest using qualified descriptor reuse.

Previously bound bytes are NOT reread here. Their expected hashes are carried
forward with explicit provenance, and the exhaustive file set is captured.
Only unrepresented files receive a fresh hash. Final independent acceptance
must enumerate the same archive and rehash every byte, including ancestors.
"""
from pathlib import Path
import argparse
import gzip
import json
import os
import re
import stat
import time
import traceback
from . import checkpoint_reuse as cp

SCHEMA = 'live4096_reboot_semantic_preservation_manifest_v1'
STATUS = 'passed_semantic_preservation_manifest'
HASH = re.compile(r'^[0-9a-f]{64}$')


def descriptor(item):
    cp.require(isinstance(item, dict) and set(item) == {'path', 'bytes', 'sha256'}, 'Exact artifact descriptor')
    relative = item['path']
    cp.require(isinstance(relative, str) and relative and '\\' not in relative and ':' not in relative and
               '\x00' not in relative and not relative.startswith('/') and
               all(part not in ('', '.', '..') for part in relative.split('/')),
               'Canonical contained relative artifact path')
    cp.require(type(item['bytes']) is int and item['bytes'] >= 0 and isinstance(item['sha256'], str) and
               HASH.fullmatch(item['sha256']) is not None, 'Exact finite size and SHA256')
    return item


def merge_expected(groups, original_output):
    """Accept repeated identical descriptors; reject case aliases/conflicts."""
    prefix = original_output + '/'
    rows = {}
    aliases = {}
    for group in groups:
        for item in group:
            descriptor(item)
            path = item['path']
            if not path.startswith(prefix):
                # A checkpoint also binds its earlier-generation evidence.
                continue
            cp.require(aliases.get(path.casefold(), path) == path, 'No case-aliased preserved artifact')
            aliases[path.casefold()] = path
            cp.require(rows.get(path, item) == item, 'Conflicting expected artifact hashes or sizes')
            rows[path] = item
    return rows


def _not_link(path):
    value = path.stat(follow_symlinks=False)
    cp.require(not stat.S_ISLNK(value.st_mode) and
               not (getattr(value, 'st_file_attributes', 0) & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 1024)),
               'No linked or reparse-point archive path')
    return value


def output_directory(path):
    """Normalize containment and reject existing links before any directory write."""
    raw = Path(path).absolute()
    cp.require('..' not in raw.parts, 'No parent traversal in preservation output')
    for ancestor in reversed([raw, *raw.parents]):
        try:
            _not_link(ancestor)
        except FileNotFoundError:
            continue
    output = raw.resolve(strict=False)
    cp.require(output.is_relative_to(cp.PREP.resolve()) and not output.exists(),
               'Fresh separate preservation output')
    return output


def enumerate_files(root, boundary=lambda: None):
    """Enumerate exact regular files without following a link or junction."""
    root = Path(root).absolute()
    cp.require(root.is_relative_to(cp.ROOT), 'Archive root lies inside the workspace')
    for parent in reversed([root, *root.parents]):
        _not_link(parent)
    result = {}
    aliases = set()
    pending = [root]
    while pending:
        boundary()
        folder = pending.pop()
        with os.scandir(folder) as stream:
            entries = sorted(stream, key=lambda entry: entry.name)
        for entry in entries:
            boundary()
            path = Path(entry.path)
            metadata = _not_link(path)
            if stat.S_ISDIR(metadata.st_mode):
                pending.append(path)
                continue
            cp.require(stat.S_ISREG(metadata.st_mode), 'Archive contains only directories and regular files')
            relative = path.relative_to(cp.ROOT).as_posix()
            cp.require(relative.casefold() not in aliases, 'No duplicate or case-aliased archive file')
            aliases.add(relative.casefold())
            result[relative] = (metadata.st_size, metadata.st_mtime_ns, metadata.st_ino)
    cp.require(result, 'Nonempty complete predecessor archive')
    return result


def materialize_manifest(files, expected, hash_file, boundary=lambda: None):
    """Pure decision layer: known descriptors are never passed to hash_file."""
    cp.require(set(expected).issubset(files), 'No previously bound predecessor artifact may disappear')
    rows = []
    reused = hashed = 0
    for path in sorted(files):
        boundary()
        size = files[path][0]
        if path in expected:
            item = descriptor(expected[path])
            cp.require(item['bytes'] == size, 'Known preserved artifact size changed')
            reused += 1
        else:
            item = descriptor(hash_file(path))
            cp.require(item['path'] == path and item['bytes'] == size, 'Fresh artifact hash binds exact enumerated file')
            hashed += 1
        rows.append(item)
    cp.require(reused + hashed == len(rows) == len(files), 'Exhaustive disjoint reused/fresh partition')
    return rows, reused, hashed


def read_inventory(item, *, expected_files=None, expected_bytes=None, boundary=lambda: None):
    from tools.splendorust_future_pause_20261122.receipts import verify_artifact
    verify_artifact(cp.ROOT, item)
    rows = []
    seen = set()
    with gzip.open(cp.path_for(item['path']), 'rt', encoding='utf-8') as stream:
        for line in stream:
            boundary()
            cp.require(line.endswith('\n'), 'Complete preserved inventory line')
            row = descriptor(json.loads(line, object_pairs_hook=cp.unique))
            cp.require(row['path'].casefold() not in seen, 'No duplicate inventory entry or case alias')
            seen.add(row['path'].casefold()); rows.append(row)
    cp.require(rows == sorted(rows, key=lambda item: item['path']), 'Canonical ordered artifact inventory')
    if expected_files is not None:
        cp.require(len(rows) == expected_files, 'Exact inventory file count')
    if expected_bytes is not None:
        cp.require(sum(row['bytes'] for row in rows) == expected_bytes, 'Exact inventory physical byte count')
    return rows


def validate_result(result):
    cp.require(result['schema'] == SCHEMA and result['status'] == STATUS, 'Qualified semantic preservation manifest')
    cp.require(result['original_output'] == cp.OLD.relative_to(cp.ROOT).as_posix() and
               result['original_freeze_sha256'] == cp.FREEZE, 'Exact interrupted resume2 archive')
    cp.require(type(result['files']) is int and result['files'] > 0 and type(result['physical_bytes']) is int and
               result['physical_bytes'] > 0 and result['reused_expected_files'] + result['freshly_hashed_unrepresented_files'] == result['files'],
               'Exhaustive file/byte and hashing provenance counts')
    cp.require(result['raw_archive_rehashed'] is False and result['final_integrity_required'] is True and
               result['exhaustive_file_inventory'] is True and result['no_original_writes'] is True and
               result['models_run'] == result['games_run'] == 0 and result['policy_exceptions_authorized'] is False,
               'Honest metadata reuse, mandatory final bytes check and no scientific authorization')
    cp.require(len(result['ancestor_preservations']) == 2, 'Both older full archive manifests retained')
    descriptor(result['inventory'])
    return True


def prepare(output, checkpoint_reuse_item, tail_audit_item, *, seconds=1800):
    started = time.monotonic()
    output = output_directory(output)
    output.mkdir(parents=True, exist_ok=False)
    def boundary():
        cp.require(time.monotonic() - started < seconds and time.time() < cp.TOTAL_DEADLINE,
                   'Bounded preservation preparation within original total deadline')
    try:
        from tools.future_training_rules_20261021 import verify_runtime_sources
        runtime_sources = verify_runtime_sources()
        checkpoint = cp.read_bound(checkpoint_reuse_item, boundary)
        cp.validate_result(checkpoint)
        old_plan = cp.read_bound(checkpoint['original_plan'], boundary)
        cp.require(runtime_sources == old_plan['corrected_source_receipt'], 'Exact retained corrected runtime sources')
        cp.require(checkpoint['source'] == cp.artifact(cp.ROOT / 'tools/splendorust_live4096_resume3_20261123/checkpoint_reuse.py'),
                   'Same qualified checkpoint importer')
        retained = cp.read_bound(checkpoint['archive_obligations'], boundary)
        cp.require(retained['status'] == 'manifest_only_not_freshly_verified' and retained['full_archive_integrity_required'] is True,
                   'Honest imported descriptor reuse')
        tail = cp.read_bound(tail_audit_item, boundary)
        cp.require(tail['schema'] == 'live4096_reboot_tail_saved_audit_v1' and
                   tail['status'] == 'passed_with_disclosed_redundant_transport_gap' and
                   tail['freeze'] == checkpoint['original_plan'] and tail['games_verified'] == 342 and
                   tail['completed_prefix_decisions'] == 104 and tail['accepted_decisions'] == 19110 and
                   tail['models_run'] == tail['new_games_run'] == 0 and tail['original_evidence_untouched'] is True and
                   tail['policy_exception_authorized_by_this_audit'] is False, 'Qualified exact current tail without policy authorization')
        tail_rows = read_inventory(tail['inventory'], expected_files=tail['inventory_files'],
                                   expected_bytes=tail['inventory_bytes'], boundary=boundary)
        original_output = cp.OLD.relative_to(cp.ROOT).as_posix()
        expected = merge_expected([retained['artifacts'], tail_rows], original_output)
        cp.require(expected.get(checkpoint['original_plan']['path']) == checkpoint['original_plan'],
                   'Manifest includes exact predecessor freeze')
        before = enumerate_files(cp.OLD, boundary)
        rows, reused, hashed = materialize_manifest(before, expected,
            lambda path: cp.artifact(cp.path_for(path)), boundary)
        after = enumerate_files(cp.OLD, boundary)
        cp.require(before == after, 'No predecessor addition, deletion, resize or mutation during manifest preparation')
        inventory_path = output / 'inventory.jsonl.gz'
        with inventory_path.open('xb') as physical:
            with gzip.GzipFile(filename='', mode='wb', fileobj=physical, mtime=0, compresslevel=3) as zipped:
                for row in rows:
                    boundary(); zipped.write((cp.canonical(row) + '\n').encode())
            physical.flush(); os.fsync(physical.fileno())
        ancestor_items = [retained['inherited_preservation'], retained['ancestor_recovery']['preservation']]
        for item in ancestor_items:
            prior = cp.read_bound(item, boundary)
            cp.require(prior['status'] == 'passed', 'Earlier complete full preservation receipt remains passed')
        result = dict(schema=SCHEMA, status=STATUS, source=cp.artifact(__file__),
            original_output=original_output, original_freeze_sha256=cp.FREEZE,
            files=len(rows), physical_bytes=sum(row['bytes'] for row in rows), inventory=cp.artifact(inventory_path),
            reused_expected_files=reused, freshly_hashed_unrepresented_files=hashed,
            expected_descriptor_digest=cp.digest(sorted(expected.values(), key=lambda row: row['path'])),
            checkpoint_reuse=checkpoint_reuse_item, tail_audit=tail_audit_item,
            ancestor_preservations=ancestor_items, original_total_utc_deadline=cp.TOTAL_DEADLINE,
            raw_archive_rehashed=False, final_integrity_required=True, exhaustive_file_inventory=True,
            no_original_writes=True, models_run=0, games_run=0, policy_exceptions_authorized=False,
            elapsed_seconds=time.monotonic()-started,
            limitation='Bound prior hashes reused without rereading those bytes. Final acceptance must independently enumerate all three retained attempt archives and freshly rehash every byte before scientific acceptance.')
        validate_result(result)
        cp.save_once(output / 'result.json', result)
        return result
    except BaseException:
        cp.save_once(output / 'failure.json', dict(status='failed', error=traceback.format_exc(),
            no_original_writes=True, models_run=0, games_run=0))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--tail', required=True)
    parser.add_argument('--seconds', type=float, default=1800)
    args = parser.parse_args()
    result = prepare(args.output, cp.artifact(args.checkpoint), cp.artifact(args.tail), seconds=args.seconds)
    print(cp.canonical({key: result[key] for key in ('status', 'files', 'physical_bytes', 'reused_expected_files', 'freshly_hashed_unrepresented_files', 'elapsed_seconds')}))
