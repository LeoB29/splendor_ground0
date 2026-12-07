"""D1 (bridge), D2 (re-grep of the rendered TR3) and D6 (TR3 import closure, in a temporary root)."""
import ast
import hashlib
import shutil

import pytest

from tools.splendorust_cycle3_training_stage_20261206 import bridge
from conftest import REAL, TR3_REAL

TR3_NAMES = sorted(bridge.ORIGINALS)


# ---------------------------------------------------------------- D1

def test_every_original_matches_its_pin():
    for name, original in bridge.ORIGINALS.items():
        assert hashlib.sha256((REAL / original).read_bytes()).hexdigest() == bridge.ORIGINAL_SHA256[original]
    assert set(bridge.ORIGINAL_SHA256) == set(bridge.ORIGINALS.values()) and len(TR3_NAMES) == 8


def test_every_edit_site_present_exactly_count_times():
    sites = 0
    for name, edits in bridge.EDITS.items():
        text = (REAL / bridge.ORIGINALS[name]).read_text(encoding='utf-8')
        for before, after, count in edits:
            assert text.count(before) == count, (name, before[:60])
            text = text.replace(before, after)
            sites += count
    assert sites == 39 and set(bridge.EDITS) == set(bridge.ORIGINALS)


def test_render_is_deterministic_and_matches_written_copies(tr3_base):
    first = bridge.rendered()
    assert first == bridge.rendered()
    for name in TR3_NAMES:
        assert (tr3_base / bridge.PACKAGE / name).read_bytes() == first[name]
        assert b'\r\n' not in first[name]  # TR2 is LF; render keeps it


def test_write_is_create_only(tmp_path):
    assert bridge.write(tmp_path) == list(bridge.ORIGINALS)
    target = tmp_path / bridge.PACKAGE / 'common.py'
    target.write_bytes(target.read_bytes() + b'# tampered\n')
    with pytest.raises(ValueError, match='Fresh TR3 folder only'):
        bridge.write(tmp_path)
    assert target.read_bytes().endswith(b'# tampered\n')
    with pytest.raises(ValueError, match='Copied module equals'):
        bridge.verify(tmp_path, frozen=False)


def test_write_renders_everything_before_writing_anything(tmp_path, monkeypatch):
    """Review 01 N2: a render refusal for the last original leaves no TR3 folder at all."""
    real_render = bridge.render

    def failing(name, **kwargs):
        if name == list(bridge.ORIGINALS)[-1]:
            raise ValueError('CYCLE3_TRAINING_BRIDGE: stand-in render refusal')
        return real_render(name, **kwargs)
    monkeypatch.setattr(bridge, 'render', failing)
    with pytest.raises(ValueError, match='stand-in render refusal'):
        bridge.write(tmp_path)
    assert not (tmp_path / bridge.PACKAGE).exists() and not (tmp_path / 'tools').exists()


def test_a_partial_tr3_is_refused_and_never_completed(tmp_path):
    """Review 01 N2: a TR3 left by a failed write (some files missing) is named by verify and never completed."""
    bridge.write(tmp_path)
    for name in ('worker.py', 'seal.py'):
        (tmp_path / bridge.PACKAGE / name).unlink()
    with pytest.raises(ValueError, match=r"Partial TR3 .*missing \['seal.py', 'worker.py'\]"):
        bridge.verify(tmp_path, frozen=False)
    with pytest.raises(ValueError, match='Fresh TR3 folder only'):
        bridge.write(tmp_path)
    assert not (tmp_path / bridge.PACKAGE / 'seal.py').exists()


def test_write_refuses_the_repository_without_the_cli_gate():
    with pytest.raises(ValueError, match='only by cli.render'):
        bridge.write(REAL)
    assert not TR3_REAL.exists()


def test_bridge_cli_renders_outside_the_repository_only():
    with pytest.raises(ValueError, match='outside the repository'):
        bridge.main(['render', '--base', str(REAL / 'tmp_never_written_by_tests')])
    assert not (REAL / 'tmp_never_written_by_tests').exists()


def test_verify_refuses_undeclared_module_or_subfolder(tmp_path):
    bridge.write(tmp_path)
    folder = tmp_path / bridge.PACKAGE
    (folder / 'extra.py').write_text('X = 1\n', encoding='utf-8')
    with pytest.raises(ValueError, match='No undeclared file'):
        bridge.verify(tmp_path, frozen=False)
    (folder / 'extra.py').unlink()
    (folder / 'tests').mkdir()
    (folder / 'tests' / 'test_x.py').write_text('', encoding='utf-8')
    with pytest.raises(ValueError, match='No subfolder'):
        bridge.verify(tmp_path, frozen=False)
    (folder / 'tests' / 'test_x.py').unlink()
    (folder / 'tests').rmdir()
    (folder / 'empty').mkdir()
    with pytest.raises(ValueError, match='No subfolder'):
        bridge.verify(tmp_path, frozen=False)
    (folder / 'empty').rmdir()
    bridge.verify(tmp_path, frozen=False)


@pytest.mark.parametrize('name', ['worker.pyd', 'worker.cp311-win_amd64.pyd', 'seal.so', 'notes.txt', 'fit.pyc',
                                  '.hidden'])
def test_verify_refuses_any_non_py_file(tmp_path, name):
    """Review 01 N1: an extension module or any other file next to the copies could shadow or add to them."""
    bridge.write(tmp_path)
    (tmp_path / bridge.PACKAGE / name).write_bytes(b'\x00')
    with pytest.raises(ValueError, match='No undeclared file'):
        bridge.verify(tmp_path, frozen=False)


@pytest.mark.parametrize('relative', ['__pycache__/seal.cpython-311.pyc', '__pycache__/', 'x/__pycache__/y.pyc'])
def test_verify_refuses_any_pycache(tmp_path, relative):
    """Review 01 N1: a stale .pyc is used even under -B (unchecked-hash pycs), so no __pycache__ may exist."""
    bridge.write(tmp_path)
    target = tmp_path / bridge.PACKAGE / relative
    if relative.endswith('/'):
        target.mkdir()
    else:
        target.parent.mkdir(parents=True)
        target.write_bytes(b'\x00')
    with pytest.raises(ValueError, match='No __pycache__'):
        bridge.verify(tmp_path, frozen=False)


def test_gl3_package_files_cover_every_file_and_refuse_pycache(tmp_path):
    """Review 01 N1 for GL3: package_files binds every file (so an extra file differs from the review) and refuses
    a __pycache__ outright."""
    shutil.copytree(REAL / bridge.GL3, tmp_path / bridge.GL3)
    before = [x['path'] for x in bridge.package_files(tmp_path)]
    assert before == [x['path'] for x in bridge.package_files(REAL)]
    (tmp_path / bridge.GL3 / 'notes.txt').write_bytes(b'x')
    assert len(bridge.package_files(tmp_path)) == len(before) + 1
    (tmp_path / bridge.GL3 / 'tests' / '__pycache__').mkdir()
    with pytest.raises(ValueError, match='No __pycache__ in'):
        bridge.package_files(tmp_path)


@pytest.mark.parametrize('table', ['IMPORTED_UNCHANGED', 'RELIED_ON'])
def test_verify_refuses_a_changed_pin(tmp_path, monkeypatch, table):
    bridge.write(tmp_path)
    pins = dict(getattr(bridge, table))
    path = sorted(pins)[0]
    pins[path] = '0' * 64
    monkeypatch.setattr(bridge, table, pins)
    with pytest.raises(ValueError, match='Pinned frozen bytes unchanged'):
        bridge.verify(tmp_path, frozen=False)


def test_render_refuses_changed_original_or_wrong_count(tmp_path, monkeypatch):
    source = tmp_path / 'source'
    for original in bridge.ORIGINALS.values():
        (source / original).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REAL / original, source / original)
    assert bridge.render('seal.py', source_root=source) == bridge.render('seal.py')
    (source / bridge.ORIGINALS['seal.py']).write_bytes((REAL / bridge.ORIGINALS['seal.py']).read_bytes() + b'\n')
    with pytest.raises(ValueError, match='Frozen original bytes'):
        bridge.render('seal.py', source_root=source)
    edits = dict(bridge.EDITS)
    edits['worker.py'] = [(b, a, n + 1 if b.startswith("'cycle2_'") else n) for b, a, n in edits['worker.py']]
    monkeypatch.setattr(bridge, 'EDITS', edits)
    with pytest.raises(ValueError, match='present exactly 3x'):
        bridge.render('worker.py')


def test_render_keeps_crlf_line_endings(tmp_path, monkeypatch):
    original = bridge.ORIGINALS['seal.py']
    lf = bridge.render('seal.py', source_root=REAL)
    raw = (REAL / original).read_bytes().replace(b'\n', b'\r\n')
    (tmp_path / original).parent.mkdir(parents=True)
    (tmp_path / original).write_bytes(raw)
    monkeypatch.setitem(bridge.ORIGINAL_SHA256, original, hashlib.sha256(raw).hexdigest())
    out = bridge.render('seal.py', source_root=tmp_path)
    assert out.count(b'\r\n') == out.count(b'\n') and out.replace(b'\r\n', b'\n') == lf


def test_verify_in_temporary_root_with_frozen_bridges(tr3_base):
    result = bridge.verify(tr3_base)
    assert result['status'] == 'passed' and result['replacement_sites'] == 39 and result['base_is_repository'] is False
    assert result['frozen']['cycle3']['status'] == result['frozen']['rerun']['status'] == 'passed'
    assert result['present_modules'] == TR3_NAMES and result['relied_on'] == len(bridge.RELIED_ON)


# ---------------------------------------------------------------- D2

def test_regrep_leaves_only_deliberately_kept_words():
    texts = {name: data.decode('utf-8') for name, data in bridge.rendered().items()}
    hits, unexplained = bridge.regrep(texts)
    assert unexplained == [] and hits
    words = {h['word'] for h in hits}
    assert words <= set(bridge.DELIBERATELY_KEPT)
    lineage = [h for h in hits if h['word'] == 'larger_r0']
    assert [h['module'] for h in lineage] == ['common.py']
    joined = '\n'.join(texts.values())
    for forbidden in ('execution_v4', 'splendorust_cycle2_downstream_20261129', 'splendorust_cycle2_collection_20261125',
                      'splendorust_cycle2_20261125.', 'splendorust_training4096', '202611071', '202611251',
                      "'cycle2_'+", 'adopted_larger_r0'):
        assert forbidden not in joined, forbidden
    assert [w for w in words if 'cycle2_collection' in w] == ['accepted_cycle2_collection']


def test_regrep_catches_an_undeclared_cycle2_string():
    texts = {name: data.decode('utf-8') for name, data in bridge.rendered().items()}
    texts['fit.py'] += "\nX='larger_r0'\nY='splendorust_cycle2_collection_20261125_v3'\n"
    _, unexplained = bridge.regrep(texts)
    assert {u['word'] for u in unexplained} == {'larger_r0', 'splendorust_cycle2_collection_20261125_v3'}


# ---------------------------------------------------------------- D6

def imported_modules(text, package):
    found = set()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            found |= {x.name for x in node.names}
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ''
            if node.level:
                base = package + ('.' + base if base else '')
            found |= {base} | {base + '.' + x.name for x in node.names}
    return found


def test_tr3_direct_imports_name_cycle3_routes_only():
    modules = set()
    for name, data in bridge.rendered().items():
        modules |= imported_modules(data.decode('utf-8'), bridge.MODULE)
    assert {'tools.splendorust_cycle3_collection_20261206.data', 'tools.splendorust_cycle3_collection_20261206.schedule',
            'tools.splendorust_cycle3_20261206.execution.validate_exit',
            'tools.splendorust_cycle3_20261206.execution.worker',
            'tools.splendorust_cycle2_live_recovery_20261201.checkpoint'} <= modules
    for module in modules:
        for forbidden in ('execution_v4', 'splendorust_cycle2_downstream_20261129', 'splendorust_cycle2_collection_',
                          'splendorust_cycle2_20261125', 'splendorust_cycle2_training_'):
            assert forbidden not in module, module


def test_r3_closure_has_no_unresolved_string_once_tr3_exists(tmp_path, monkeypatch):
    """sp.source_closure over the frozen R3 seeds: today only the TR3 worker string is unresolved; with TR3 rendered
    into a mirror root (repository files copied lazily as the closure reaches them) nothing is unresolved and the
    closure grows by exactly the eight TR3 modules."""
    from tools.splendorust_cycle3_20261206 import common as rc, stage_preparation as sp
    seeds = sp.source_seeds()
    baseline, unresolved = sp.source_closure(seeds)
    assert unresolved == [bridge.MODULE + '.worker']
    real = rc.ROOT.resolve()
    mirror = tmp_path / 'mirror'
    bridge.write(mirror)

    def bring(path):
        relative = path.resolve().relative_to(real)
        target = mirror / relative
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(real / relative, target)
        for parent in relative.parents:
            init = real / parent / '__init__.py'
            if parent.parts and init.is_file() and not (mirror / parent / '__init__.py').exists():
                (mirror / parent).mkdir(parents=True, exist_ok=True)
                shutil.copyfile(init, mirror / parent / '__init__.py')
        return target.resolve()

    original = sp.resolve_module

    def resolve(module):
        found = original(module)
        if found is not None:
            return found
        for base in (real, real / 'src'):
            target = base.joinpath(*module.rstrip('.').split('.'))
            for candidate in (target.with_suffix('.py'), target / '__init__.py'):
                if candidate.is_file():
                    return bring(candidate)
        return None

    mirrored_seeds = [bring(p) for p in seeds]
    monkeypatch.setattr(rc, 'ROOT', mirror)
    monkeypatch.setattr(sp, 'resolve_module', resolve)
    files, unresolved = sp.source_closure(mirrored_seeds)
    assert unresolved == []
    names = {p.resolve().relative_to(mirror.resolve()).as_posix() for p in files}
    before = {p.relative_to(real).as_posix() for p in baseline}
    assert names - before == {bridge.PACKAGE + '/' + n for n in TR3_NAMES}
    assert before <= names
