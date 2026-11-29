import gzip
import hashlib
import json
import os
import pytest
from tools.splendorust_live4096_resume3_20261123 import preservation_checkpoint as m


def item(path, size=1, sha='a' * 64):
    return dict(path=path, bytes=size, sha256=sha)


def test_exact_reuse_never_rereads_known_bytes():
    files = {'old/a': (1, 10, 1), 'old/b': (2, 20, 2)}
    calls = []
    def fresh(path):
        calls.append(path)
        return item(path, 2)
    rows, reused, hashed = m.materialize_manifest(files, {'old/a': item('old/a')}, fresh)
    assert rows == [item('old/a'), item('old/b', 2)]
    assert (reused, hashed, calls) == (1, 1, ['old/b'])


@pytest.mark.parametrize('mutation', ['missing', 'changed_size', 'wrong_fresh_path', 'wrong_fresh_size'])
def test_manifest_mismatch_rejects(mutation):
    files = {'old/a': (1, 10, 1), 'old/b': (2, 20, 2)}
    expected = {'old/a': item('old/a')}
    fresh = item('old/b', 2)
    if mutation == 'missing': files.pop('old/a')
    if mutation == 'changed_size': files['old/a'] = (3, 10, 1)
    if mutation == 'wrong_fresh_path': fresh['path'] = 'other/b'
    if mutation == 'wrong_fresh_size': fresh['bytes'] = 4
    with pytest.raises(ValueError):
        m.materialize_manifest(files, expected, lambda path: fresh)


def test_merge_filters_ancestor_artifacts_and_deduplicates_exact():
    assert m.merge_expected([[item('old/a'), item('ancestor/a')], [item('old/a')]], 'old') == {'old/a': item('old/a')}


@pytest.mark.parametrize('other', [item('old/a', 2), item('old/a', sha='b'*64), item('old/A')])
def test_merge_conflicts_or_case_aliases_reject(other):
    with pytest.raises(ValueError):
        m.merge_expected([[item('old/a')], [other]], 'old')


@pytest.mark.parametrize('path', ['../old/a', 'old/../a', '/old/a', 'C:/old/a', 'old\\a', 'old//a', 'old/./a'])
def test_unsafe_descriptor_rejects(path):
    with pytest.raises(ValueError):
        m.descriptor(item(path))


def test_enumerates_exact_relative_files(tmp_path, monkeypatch):
    monkeypatch.setattr(m.cp, 'ROOT', tmp_path)
    root = tmp_path / 'old'
    (root / 'nested').mkdir(parents=True)
    (root / 'a').write_bytes(b'a')
    (root / 'nested/b').write_bytes(b'bb')
    inventory = m.enumerate_files(root)
    assert {key: value[0] for key, value in inventory.items()} == {'old/a': 1, 'old/nested/b': 2}


def test_linked_archive_rejects(tmp_path, monkeypatch):
    monkeypatch.setattr(m.cp, 'ROOT', tmp_path)
    root = tmp_path / 'old'; root.mkdir()
    target = tmp_path / 'target'; target.write_bytes(b'known')
    try:
        (root / 'linked').symlink_to(target)
    except OSError:
        pytest.skip('File symlink privilege unavailable')
    with pytest.raises(ValueError):
        m.enumerate_files(root)


@pytest.mark.skipif(os.name != 'nt', reason='Windows junction containment')
def test_real_directory_junction_rejects(tmp_path, monkeypatch):
    import _winapi
    monkeypatch.setattr(m.cp, 'ROOT', tmp_path)
    root = tmp_path / 'old'; root.mkdir()
    target = tmp_path / 'target'; target.mkdir()
    (target / 'secret').write_bytes(b'untouched')
    junction = root / 'linked'
    _winapi.CreateJunction(str(target), str(junction))
    with pytest.raises(ValueError, match='reparse-point'):
        m.enumerate_files(root)
    junction.rmdir()


def test_output_parent_escape_rejects_without_writes(tmp_path, monkeypatch):
    prep = tmp_path / 'prep'; prep.mkdir()
    monkeypatch.setattr(m.cp, 'PREP', prep)
    with pytest.raises(ValueError, match='parent traversal'):
        m.output_directory(prep / '..' / 'old')
    assert not (tmp_path / 'old').exists()


def test_output_outside_root_rejects(tmp_path, monkeypatch):
    prep = tmp_path / 'prep'; prep.mkdir()
    monkeypatch.setattr(m.cp, 'PREP', prep)
    with pytest.raises(ValueError):
        m.output_directory(tmp_path / 'old')


def test_fresh_contained_output_allowed(tmp_path, monkeypatch):
    prep = tmp_path / 'prep'; prep.mkdir()
    monkeypatch.setattr(m.cp, 'PREP', prep)
    assert m.output_directory(prep / 'new/sub') == prep / 'new/sub'
    assert not (prep / 'new').exists()


@pytest.mark.skipif(os.name != 'nt', reason='Windows junction containment')
def test_output_directory_junction_rejects_before_write(tmp_path, monkeypatch):
    import _winapi
    prep = tmp_path / 'prep'; prep.mkdir()
    target = tmp_path / 'target'; target.mkdir()
    monkeypatch.setattr(m.cp, 'PREP', prep)
    junction = prep / 'linked'
    _winapi.CreateJunction(str(target), str(junction))
    with pytest.raises(ValueError, match='reparse-point'):
        m.output_directory(junction / 'new')
    assert not (target / 'new').exists()
    junction.rmdir()


@pytest.mark.parametrize('mutation', ['none', 'duplicate', 'case_alias', 'unsorted', 'missing_newline', 'wrong_count', 'wrong_bytes', 'changed_manifest'])
def test_bound_compressed_inventory(tmp_path, monkeypatch, mutation):
    monkeypatch.setattr(m.cp, 'ROOT', tmp_path)
    rows = [item('old/a'), item('old/b', 2)]
    if mutation == 'duplicate': rows[1] = item('old/a')
    if mutation == 'case_alias': rows[1] = item('old/A')
    if mutation == 'unsorted': rows.reverse()
    raw = ''.join(json.dumps(row)+'\n' for row in rows).encode()
    if mutation == 'missing_newline': raw = raw.rstrip(b'\n')
    physical = gzip.compress(raw)
    path = tmp_path / 'inventory.gz'; path.write_bytes(physical)
    bound = item('inventory.gz', len(physical), hashlib.sha256(physical).hexdigest())
    if mutation == 'changed_manifest': path.write_bytes(b'changed')
    count = 3 if mutation == 'wrong_count' else 2
    size = 4 if mutation == 'wrong_bytes' else 3
    if mutation == 'none':
        assert m.read_inventory(bound, expected_files=count, expected_bytes=size) == rows
    else:
        with pytest.raises(ValueError):
            m.read_inventory(bound, expected_files=count, expected_bytes=size)


def result_fixture():
    return dict(schema=m.SCHEMA, status=m.STATUS,
        original_output=m.cp.OLD.relative_to(m.cp.ROOT).as_posix(), original_freeze_sha256=m.cp.FREEZE,
        files=2, physical_bytes=3, reused_expected_files=1, freshly_hashed_unrepresented_files=1,
        raw_archive_rehashed=False, final_integrity_required=True, exhaustive_file_inventory=True,
        no_original_writes=True, models_run=0, games_run=0, policy_exceptions_authorized=False,
        ancestor_preservations=[item('one'), item('two')], inventory=item('inventory'))


def test_result_semantics():
    assert m.validate_result(result_fixture())


@pytest.mark.parametrize('field,value', [
    ('status', 'passed'), ('original_freeze_sha256', 'b'*64), ('original_output', 'other'),
    ('files', 3), ('raw_archive_rehashed', True), ('final_integrity_required', False),
    ('exhaustive_file_inventory', False), ('no_original_writes', False), ('models_run', 1),
    ('games_run', 1), ('policy_exceptions_authorized', True), ('ancestor_preservations', []),
])
def test_false_integrity_or_authority_claims_reject(field, value):
    result = result_fixture(); result[field] = value
    with pytest.raises(ValueError):
        m.validate_result(result)
