"""The declared-edit bridge: copies = frozen R2 originals + declared edits, and every tamper is refused."""
import importlib
import shutil

import pytest


@pytest.fixture(scope='module')
def bridge(lv3):
    return lv3.bridge


@pytest.fixture
def rendered_base(bridge, tmp_path):
    written = bridge.write(tmp_path)
    assert written == sorted(bridge.ORIGINALS)
    return tmp_path


def test_repository_copies_verify(bridge):
    value = bridge.verify()
    assert value['status'] == 'passed' and value['schema'] == 'cycle3_live_source_bridge_v1'
    assert value['edit_sites'] == 71 and len(value['edited']) == 21 and len(value['modules']) == 33
    assert set(value['byte_identical']) | set(value['edited']) == set(bridge.ORIGINALS)
    assert value['new_modules'] == list(bridge.NEW_MODULES)
    assert {row['path'] for row in value['relied_on']} == set(bridge.RELIED_ON)


def test_every_edit_site_is_declared_with_its_exact_count(bridge):
    for name, edits in bridge.EDITS.items():
        assert name in bridge.ORIGINALS
        original = (bridge.ROOT / bridge.ORIGINALS[name]).read_text(encoding='utf-8').replace('\r\n', '\n')
        for before, after, count in edits:
            assert type(count) is int and count > 0 and original.count(before) == count, (name, before[:60])
            assert before != after


def test_render_into_temporary_root_verifies(bridge, rendered_base):
    assert bridge.verify(rendered_base)['status'] == 'passed'
    assert bridge.write(rendered_base) == []  # never overwrites


def test_modified_copy_refused(bridge, rendered_base):
    target = rendered_base / bridge.PACKAGE / 'transport.py'
    target.write_bytes(target.read_bytes() + b'\n# tamper\n')
    with pytest.raises(ValueError, match='frozen original plus only declared replacements: transport.py'):
        bridge.verify(rendered_base)


def test_reverted_a0_edit_refused(bridge, rendered_base):
    target = rendered_base / bridge.PACKAGE / 'shared_records.py'
    original = (bridge.ROOT / bridge.ORIGINALS['shared_records.py']).read_bytes()
    target.write_bytes(original)
    with pytest.raises(ValueError, match='shared_records.py'):
        bridge.verify(rendered_base)


@pytest.mark.parametrize('name', ['extra.py', '__pycache__', 'notes.txt'])
def test_undeclared_file_or_cache_refused(bridge, rendered_base, name):
    path = rendered_base / bridge.PACKAGE / name
    if name == '__pycache__':
        path.mkdir()
    else:
        path.write_text('x = 1\n', encoding='utf-8')
    with pytest.raises(ValueError, match='No undeclared file|No __pycache__'):
        bridge.verify(rendered_base)


def test_nested_pycache_refused(bridge, rendered_base):
    (rendered_base / bridge.PACKAGE / 'tests' / '__pycache__').mkdir(parents=True)
    with pytest.raises(ValueError, match='No __pycache__'):
        bridge.verify(rendered_base)


def test_missing_copy_refused(bridge, rendered_base):
    (rendered_base / bridge.PACKAGE / 'closure.py').unlink()
    with pytest.raises(ValueError, match='Every declared copy present'):
        bridge.verify(rendered_base)


def test_edit_count_mismatch_refused(bridge, monkeypatch):
    before, after, count = bridge.EDITS['common.py'][0]
    monkeypatch.setitem(bridge.EDITS, 'common.py', [(before, after, count + 1)] + list(bridge.EDITS['common.py'][1:]))
    with pytest.raises(ValueError, match='present exactly'):
        bridge.render('common.py')


def test_undeclared_module_name_refused(bridge):
    with pytest.raises(ValueError, match='Declared copy'):
        bridge.render('queue.py')


def test_changed_original_refused(bridge, tmp_path):
    for name, relative in bridge.ORIGINALS.items():
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(bridge.ROOT / relative, tmp_path / relative)
    changed = tmp_path / bridge.ORIGINALS['common.py']
    changed.write_bytes(changed.read_bytes().replace(b'MAX_PLIES', b'MAX_PLIEZ', 1))
    assert bridge.render('owner.py', source_root=tmp_path) == bridge.render('owner.py')
    with pytest.raises(ValueError, match='Frozen original bytes'):
        bridge.render('common.py', source_root=tmp_path)


def test_changed_relied_on_refused(bridge, tmp_path):
    for relative in bridge.RELIED_ON:
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(bridge.ROOT / relative, tmp_path / relative)
    assert len(bridge.pinned(source_root=tmp_path)) == len(bridge.RELIED_ON)
    reads = tmp_path / bridge.A0 / 'reads.py'
    reads.write_bytes(reads.read_bytes() + b'\n')
    with pytest.raises(ValueError, match='Relied-on frozen bytes unchanged'):
        bridge.pinned(source_root=tmp_path)


def test_regrep_finds_cycle2_identities(bridge):
    assert bridge.regrep({'owner.py': "x = 'larger_r0'\n"}) == ["owner.py:1: x = 'larger_r0'"]
    assert bridge.regrep({'owner.py': 'from tools.splendorust_cycle2_live_recovery_20261201 import common\n'})
    assert bridge.regrep({'owner.py': "# larger_r1 in a comment is history\n"}) == []
    assert bridge.regrep({name: raw.decode('utf-8') for name, raw in bridge.rendered().items()}) == []


def test_copies_import_lv3_not_r2(lv3, bridge):
    for name in bridge.ORIGINALS:
        module = importlib.import_module(bridge.MODULE + '.' + name.removesuffix('.py'))
        assert module.__file__.replace('\\', '/').endswith(bridge.PACKAGE + '/' + name)
