"""Bridge counterexamples (design 5.1). Real originals are only read; mutations use temp copies."""
import hashlib
import json
import shutil

import pytest

from tools.splendorust_cycle3_20261206 import bridge as b


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _style(raw):
    if b'\r' not in raw:
        return 'LF'
    return 'CRLF' if raw.count(b'\r\n') == raw.count(b'\n') else 'MIXED'


def _source_tree(tmp_path, paths):
    """Copy frozen originals into a temp tree at the same repository-relative paths."""
    src = tmp_path / 'src'
    for path in paths:
        target = src / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(b.ROOT / path, target)
    return src


def test_verify_passes_on_the_real_packages():
    result = b.verify()
    assert result['status'] == 'passed' and result['schema'] == 'cycle3_collection_source_bridge_v1'
    assert len(result['modules']) == len(b.ORIGINALS) == 19
    assert result['byte_identical'] == ['collector/data.py', 'collector/qualification.py']
    assert len(result['edited']) == 17 and result['replacement_sites'] == 44
    assert result['new_modules'] == ['root/bridge.py', 'root/collection_stage.py', 'root/custody.py', 'root/cycle_clock.py', 'root/plan.py',
                                     'root/reservation.py', 'root/stage_preparation.py', 'collector/teacher.py']
    assert result['pending'] == [] and b.PENDING == ()
    assert {x['path'] for x in result['imported_unchanged']} == set(b.IMPORTED_UNCHANGED)


def test_every_original_and_imported_module_matches_its_pin():
    for path, expected in [*b.ORIGINAL_SHA256.items(), *b.IMPORTED_UNCHANGED.items()]:
        assert _sha((b.ROOT / path).read_bytes()) == expected, path
    assert set(b.ORIGINAL_SHA256) == set(b.ORIGINALS.values())


def test_every_copy_keeps_its_original_line_endings():
    for key, original in b.ORIGINALS.items():
        assert _style(b.copy_path(key).read_bytes()) == _style((b.ROOT / original).read_bytes()), key


@pytest.mark.parametrize('key', ['root/common.py', 'collector/service.py', 'collector/data.py', 'root/__init__.py'])
def test_changed_original_is_refused(tmp_path, key):
    src = _source_tree(tmp_path, [b.ORIGINALS[key]])
    assert b.render(key, source_root=src) == b.render(key)
    target = src / b.ORIGINALS[key]
    target.write_bytes(target.read_bytes() + b'# drift\n')
    with pytest.raises(ValueError, match='Frozen original bytes'):
        b.render(key, source_root=src)


@pytest.mark.parametrize('delta', [-5, -1, 1])
def test_wrong_replacement_count_is_refused(monkeypatch, delta):
    key = 'root/pipeline.py'
    edits = list(b.EDITS[key])
    before, after, count = edits[1]
    assert count == 6
    edits[1] = (before, after, count + delta)
    monkeypatch.setitem(b.EDITS, key, edits)
    with pytest.raises(ValueError, match='exactly'):
        b.render(key)


@pytest.mark.parametrize('edit', [('text that is not in the original', 'x', 1),
                                  ('from . import common as c', 'x', 0)])
def test_absent_or_zero_count_site_is_refused(monkeypatch, edit):
    key = 'collector/data.py'
    monkeypatch.setitem(b.EDITS, key, [edit])
    with pytest.raises(ValueError, match='exactly'):
        b.render(key)


def test_write_creates_only_missing_copies_and_never_overwrites(tmp_path):
    assert b.write(tmp_path) == list(b.ORIGINALS)
    for key in b.ORIGINALS:
        assert b.copy_path(key, tmp_path).read_bytes() == b.render(key)
    result = b.verify(tmp_path)
    assert result['status'] == 'passed' and result['new_modules'] == []
    target = b.copy_path('collector/common.py', tmp_path)
    target.write_bytes(b'tampered')
    assert b.write(tmp_path) == []
    assert target.read_bytes() == b'tampered'
    with pytest.raises(ValueError, match='declared replacements'):
        b.verify(tmp_path)
    target.unlink()
    assert b.write(tmp_path) == ['collector/common.py']
    assert b.verify(tmp_path)['status'] == 'passed'


def test_write_refuses_a_drifted_original_without_writing(tmp_path):
    src = _source_tree(tmp_path, list(b.ORIGINALS.values()))
    drifted = src / b.ORIGINALS['collector/schedule.py']
    drifted.write_bytes(drifted.read_bytes().replace(b'4096', b'4097'))
    base = tmp_path / 'out'
    with pytest.raises(ValueError, match='Frozen original bytes'):
        b.write(base, source_root=src)
    assert not b.copy_path('collector/schedule.py', base).exists()


def test_undeclared_top_level_module_is_refused_but_tests_folder_is_ignored(tmp_path):
    b.write(tmp_path)
    folder = tmp_path / b.PACKAGES['collector']
    (folder / 'tests').mkdir()
    (folder / 'tests' / 'test_anything.py').write_text('', encoding='utf-8')
    assert b.verify(tmp_path)['status'] == 'passed'
    (folder / 'extra.py').write_text('', encoding='utf-8')
    with pytest.raises(ValueError, match='undeclared'):
        b.verify(tmp_path)


def test_imported_unchanged_drift_is_refused(tmp_path):
    src = _source_tree(tmp_path, [*b.ORIGINALS.values(), *b.IMPORTED_UNCHANGED])
    assert b.verify(source_root=src)['status'] == 'passed'
    database = src / 'tools/splendorust_cycle2_downstream_20261129/database.py'
    database.write_bytes(database.read_bytes().replace(b'BUSY_SECONDS = 90', b'BUSY_SECONDS = 10'))
    with pytest.raises(ValueError, match='imported unchanged'):
        b.verify(source_root=src)


def test_cli_verify_and_usage(capsys):
    assert b.main(['verify']) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed['status'] == 'passed' and len(printed['modules']) == 19
    assert b.main(['overwrite']) == 2
