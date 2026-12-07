"""The rerun package's declared-edit bridge (design note 8.2 and 8.6): pinned originals, exact replacement counts,
no overwrite, no undeclared module, the frozen cycle-3 packages unchanged; and the corrected-rules startup check in
every new observer, driver and command entry point (AGENTS.md)."""
import hashlib
import inspect
from pathlib import Path

import pytest

from tools.splendorust_cycle3_20261206 import bridge as frozen_bridge, common as c, execution
from tools.splendorust_cycle3_rerun_20261206 import bridge as rb, cli, launch as rl, pipeline as rp, rerun

REAL = Path(rb.__file__).resolve().parents[2]


def _sources(tmp_path):
    root = tmp_path / 'src'
    for original in rb.ORIGINALS.values():
        (root / original).parent.mkdir(parents=True, exist_ok=True)
        (root / original).write_bytes((REAL / original).read_bytes())
    return root


def test_the_real_copies_verify_and_the_frozen_packages_are_unchanged():
    result = rb.verify()
    assert result['status'] == 'passed' and result['replacement_sites'] == 21
    assert [x['copy'] for x in result['modules']] == ['launch.py', 'pipeline.py']
    assert result['present_modules'] == sorted(set(rb.ORIGINALS) | set(rb.NEW_MODULES))
    assert result['frozen_cycle3']['status'] == 'passed' and frozen_bridge.verify()['status'] == 'passed'
    for original, pinned in rb.ORIGINAL_SHA256.items():
        assert hashlib.sha256((REAL / original).read_bytes()).hexdigest() == pinned
    assert (REAL / rb.PACKAGE / 'launch.py').read_bytes() == rb.render('launch.py')
    # The copies run the frozen cycle-3 modules themselves, never copies of them.
    assert rl.c is c and rl.execution is execution and rp.c is c and rp.execution is execution and rp.launch is rl


def test_render_refuses_a_changed_original(tmp_path):
    source = _sources(tmp_path)
    assert rb.render('pipeline.py', source_root=source) == rb.render('pipeline.py')
    path = source / rb.ORIGINALS['pipeline.py']
    path.write_bytes(path.read_bytes() + b'# changed\r\n')
    with pytest.raises(ValueError, match='Frozen original bytes'):
        rb.render('pipeline.py', source_root=source)


@pytest.mark.parametrize('change', ['count', 'absent'])
def test_render_refuses_a_wrong_replacement_count(monkeypatch, change):
    before, after, count = rb.EDITS['launch.py'][4]
    edits = list(rb.EDITS['launch.py'])
    edits[4] = (before, after, 2) if change == 'count' else (before.replace('module', 'modul'), after, count)
    monkeypatch.setitem(rb.EDITS, 'launch.py', edits)
    with pytest.raises(ValueError, match='Declared replacement site present exactly'):
        rb.render('launch.py')


def test_write_never_overwrites_and_verify_refuses_a_changed_copy(tmp_path):
    base = tmp_path / 'base'
    assert rb.write(base) == ['launch.py', 'pipeline.py']
    for name in rb.NEW_MODULES:
        (base / rb.PACKAGE / name).write_bytes((REAL / rb.PACKAGE / name).read_bytes())
    assert rb.verify(base)['status'] == 'passed'
    copy = base / rb.PACKAGE / 'pipeline.py'
    copy.write_bytes(copy.read_bytes().replace(b'Owned phase failed', b'Owned phase passed'))
    assert rb.write(base) == []
    assert b'Owned phase passed' in copy.read_bytes()
    with pytest.raises(ValueError, match='only declared replacements: pipeline.py'):
        rb.verify(base)


def test_verify_refuses_an_undeclared_module(tmp_path):
    base = tmp_path / 'base'
    rb.write(base)
    (base / rb.PACKAGE / 'recovery_prefix.py').write_text('x = 1\n', encoding='utf-8')
    with pytest.raises(ValueError, match='No undeclared top-level module'):
        rb.verify(base)


def test_bridge_cli_usage(capsys):
    assert rb.main(['bogus']) == 2


def test_every_new_entry_point_checks_the_corrected_rules_sources_first(monkeypatch, tmp_path):
    from tools import future_training_rules_20261021 as guard
    calls = []
    monkeypatch.setattr(guard, 'verify_runtime_sources', lambda: calls.append('guard') or {})
    monkeypatch.setattr(cli, 'status', lambda root: calls.append('status') or dict(root=root))
    assert cli.main(['status', '--root', 'collection/none']) == 0 and calls == ['guard', 'status']
    # The observer (frozen code, kept), the driver (frozen code, kept) and the launch role (declared edit L7).
    assert inspect.getsource(rl.observer).index('guard.verify_runtime_sources()') < inspect.getsource(rl.observer).index('request(item)')
    assert 'self.runtime_sources=guard.verify_runtime_sources()' in inspect.getsource(rp.Driver.__init__)
    text = (REAL / rb.PACKAGE / 'launch.py').read_text(encoding='utf-8')
    assert "guard.verify_runtime_sources();print(c.canonical(launch(item)))" in text
    assert inspect.getsource(cli.main).index('verify_runtime_sources()') < inspect.getsource(cli.main).index('parse_args')


def test_the_declared_outcomes_are_the_frozen_custody_texts():
    from tools.splendorust_cycle3_20261206 import custody
    assert rerun.outcome_of('RuntimeError: ' + custody.UNTRACKED) == 'c201'
    assert rerun.outcome_of('RuntimeError: ' + custody.UNTRACKED + custody.DETAILS_SEPARATOR + '{"retained":[]}') == 'c201'
    assert rerun.outcome_of('RuntimeError: ' + custody.UNTRACKED + custody.DETAILS_SEPARATOR) is None
    assert rerun.outcome_of('RuntimeError: ' + custody.UNTRACKED + '; other') is None
    assert rerun.outcome_of('ValueError: ' + custody.UNSTABLE) == 'c137'
    assert rerun.outcome_of('sqlite3.OperationalError: database is locked') == 'c157'
    for line in ('ValueError: ' + custody.UNTRACKED, 'sqlite3.OperationalError: database is locked.',
                 'RuntimeError: ' + custody.UNSTABLE, rerun.OWNED_PHASE_FAILED, rerun.LANE_FAILURE, ''):
        assert rerun.outcome_of(line) is None
