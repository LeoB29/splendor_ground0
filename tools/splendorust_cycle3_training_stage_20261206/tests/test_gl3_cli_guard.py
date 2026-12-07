"""D10: the rendering-order guard, the read-only preflight, and the corrected-sources guard of every GL3 entry point.

Nothing here renders TR3 into the repository: the R3 root paths point at a temporary workspace, so cli.render writes
TR3 (and its bridge record) there only. The autouse conftest fixture checks before and after every test that
tools/splendorust_cycle3_training_20261206 does not exist in the repository.
"""
from collections import namedtuple
import time
from types import SimpleNamespace

import pytest

from tools import future_training_rules_20261021 as guard
from tools.splendorust_cycle3_20261206 import collection_stage as cs, common as c, cycle_clock
from tools.splendorust_cycle3_training_stage_20261206 import admission, bridge, cli, same_training, stage as st
from conftest import TR3_REAL

P3 = 'outputs/splendorust_cycle3_preparation_20261206_01'
GB = 10 ** 9


@pytest.fixture
def ws(tmp_path, monkeypatch):
    root = tmp_path / 'ws'
    root.mkdir()
    prep = root / P3
    for attr, value in (('ROOT', root), ('PREP', prep), ('OUT', prep / 'cycle'), ('PLAN', prep / 'cycle' / 'plan.json')):
        monkeypatch.setattr(c, attr, value)
    c.publish(c.PLAN, dict(schema='stand_in_plan', limits=dict(final_reserve=20 * GB)))
    (prep / 'collection').mkdir()
    monkeypatch.setattr(admission, 'rerun_module', lambda: SimpleNamespace(numbers=lambda: []))
    return root


def admitted(monkeypatch, *, rerun=None):
    """A written admission file whose (separately tested) check passes."""
    item = c.publish(c.PREP / admission.DESTINATION, dict(schema=admission.SCHEMA, status='admitted'))
    seen = []

    def check(admission_item, *, recompute=True):
        c.require(admission_item == item, 'The stand-in admission')
        seen.append(recompute)
        return dict(case='scientific', rerun=rerun)
    monkeypatch.setattr(admission, 'check', check)
    return item, seen


def written(root):
    return sorted(p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file())


# ---------------------------------------------------------------- render

def test_render_refuses_before_the_admission(ws):
    with pytest.raises(ValueError, match='not admitted yet'):
        cli.render()
    assert not (ws / bridge.PACKAGE).exists()


def test_render_refuses_an_admission_that_does_not_check(ws, monkeypatch):
    c.publish(c.PREP / admission.DESTINATION, dict(schema=admission.SCHEMA, status='admitted'))

    def failed(item, *, recompute=True):
        raise ValueError('CYCLE2: Independent passed closeout of this exact collection')
    monkeypatch.setattr(admission, 'check', failed)
    with pytest.raises(ValueError, match='Independent passed closeout'):
        cli.render()
    assert not (ws / bridge.PACKAGE).exists()


@pytest.mark.parametrize('pending', ['collection/scientific_rerun_01', 'collection/scientific_rerun_02_resume01'])
def test_render_refuses_while_a_rerun_is_pending(ws, monkeypatch, pending):
    admitted(monkeypatch)
    (c.PREP / pending).mkdir(parents=True)
    with pytest.raises(ValueError, match='No rerun is pending'):
        cli.render()
    assert not (ws / bridge.PACKAGE).exists()


def test_render_refuses_a_rerun_above_the_admitted_one(ws, monkeypatch):
    admitted(monkeypatch, rerun=1)
    monkeypatch.setattr(admission, 'rerun_module', lambda: SimpleNamespace(numbers=lambda: [1, 2]))
    with pytest.raises(ValueError, match='No rerun is pending'):
        cli.render()
    assert not (ws / bridge.PACKAGE).exists()


@pytest.mark.parametrize('damage', ['changed_byte', 'extra_module', 'subfolder_file', 'missing_module'])
def test_render_refuses_an_existing_tr3_with_other_bytes(ws, monkeypatch, damage):
    admitted(monkeypatch)
    bridge.write(ws)
    folder = ws / bridge.PACKAGE
    if damage == 'changed_byte':
        (folder / 'common.py').write_bytes((folder / 'common.py').read_bytes().replace(b'202612061', b'202611071'))
    elif damage == 'extra_module':
        (folder / 'late.py').write_text('X = 1\n', encoding='utf-8')
    elif damage == 'subfolder_file':
        (folder / 'tests').mkdir()
        (folder / 'tests' / 'test_x.py').write_text('', encoding='utf-8')
    else:
        (folder / 'offline.py').unlink()
    with pytest.raises(ValueError, match='CYCLE3_TRAINING_BRIDGE'):
        cli.render()
    assert not (c.PREP / st.SOURCE_BRIDGE).exists()


def test_render_succeeds_only_into_the_patched_root_and_is_idempotent(ws, monkeypatch):
    item, seen = admitted(monkeypatch)
    first = cli.render()
    assert first['written'] == list(bridge.ORIGINALS) and seen == [True]
    assert first['rendered_sha256'] == {n: bridge._sha(bridge.render(n)) for n in sorted(bridge.ORIGINALS)}
    record = c.read(c.resolve(first['record']))
    assert first['record']['path'] == f'{P3}/{st.SOURCE_BRIDGE}' and record['admission'] == item
    assert record['schema'] == st.SOURCE_BRIDGE_SCHEMA and record['verify']['frozen']['cycle3']['status'] == 'passed'
    assert record['verify']['base_is_repository'] is False
    again = cli.render()
    assert again['written'] == [] and again['record'] == first['record']
    assert cli.verify()['rendered_sha256'] == first['rendered_sha256']
    assert cli.status()['tr3'] == 'present' and admission.DESTINATION in cli.status()['present']
    assert not TR3_REAL.exists()


def test_cli_main_render_refuses_before_the_admission(ws):
    with pytest.raises(ValueError, match='not admitted yet'):
        cli.main(['render'])
    assert not (ws / bridge.PACKAGE).exists()


def test_verify_refuses_without_tr3(ws):
    with pytest.raises(ValueError, match='TR3 folder present'):
        cli.verify()


def test_status_is_read_only(ws):
    before = written(ws)
    assert cli.status() == dict(tr3='absent', present=[], training_folder=False)
    assert written(ws) == before


# ---------------------------------------------------------------- preflight (read-only)

@pytest.fixture
def ready(ws, monkeypatch):
    """Every preflight input passes; each test then breaks one."""
    item, seen = admitted(monkeypatch)
    now = 1.0e9
    monkeypatch.setattr(cycle_clock, 'release', lambda: dict(model_unix_deadline=now + 400 * 3600,
                                                             boot_identity=dict(path='b', bytes=1, sha256='0' * 64)))
    monkeypatch.setattr(cli, 'commit_headroom', lambda: 20 * GB)
    Usage = namedtuple('Usage', 'total used free')
    monkeypatch.setattr(cli.shutil, 'disk_usage', lambda path: Usage(10 ** 13, 0, 200 * GB))
    monkeypatch.setattr(cli, 'pinned_processes', lambda cpus=cli.BUSY_CPUS: [])
    monkeypatch.setattr(cs, 'shell_job', lambda: dict(in_job=False, breakaway_ok=None, can_launch=True))
    return SimpleNamespace(item=item, seen=seen, now=now)


def test_preflight_passes_and_writes_nothing(ws, ready):
    before = written(ws)
    report = cli.preflight(now=ready.now)
    assert report['status'] == 'passed' and report['tr3'] == 'absent' and report['pending_reruns'] == []
    assert report['model_cutoff_hours'] == 400.0 and report['pins']['frozen'] == 'passed'
    assert report['pins']['originals'] == 8 and ready.seen == [True]
    assert written(ws) == before
    cli.preflight(now=ready.now, quick=True)
    assert ready.seen == [True, False]


def test_preflight_refuses_before_the_admission(ws):
    with pytest.raises(ValueError, match='not admitted yet'):
        cli.preflight(now=1.0e9)


def test_preflight_refuses_while_a_rerun_is_pending(ws, ready):
    (c.PREP / 'collection/scientific_rerun_01').mkdir()
    with pytest.raises(ValueError, match='No rerun is pending'):
        cli.preflight(now=ready.now)


def test_preflight_refuses_an_existing_tr3_with_other_bytes(ws, ready):
    bridge.write(ws)
    (ws / bridge.PACKAGE / 'seal.py').write_bytes(b'# other\n')
    with pytest.raises(ValueError, match='CYCLE3_TRAINING_BRIDGE'):
        cli.preflight(now=ready.now)


@pytest.mark.parametrize('damage', ['partial', 'pycache', 'pyd'])
def test_preflight_and_render_refuse_a_partial_or_shadowed_tr3(ws, ready, damage):
    """Review 01 N1/N2: a TR3 left by a failed write, or with a __pycache__ or extension module, is named and refused;
    render never completes it in place."""
    bridge.write(ws)
    folder = ws / bridge.PACKAGE
    if damage == 'partial':
        (folder / 'worker.py').unlink()
    elif damage == 'pycache':
        (folder / '__pycache__').mkdir()
        (folder / '__pycache__' / 'seal.cpython-311.pyc').write_bytes(b'\x00')
    else:
        (folder / 'worker.pyd').write_bytes(b'\x00')
    match = dict(partial='Partial TR3', pycache='No __pycache__', pyd='No undeclared file')[damage]
    with pytest.raises(ValueError, match=match):
        cli.preflight(now=ready.now)
    with pytest.raises(ValueError, match=match):
        cli.render()
    assert not (folder / 'worker.py').exists() if damage == 'partial' else True
    assert not (c.PREP / st.SOURCE_BRIDGE).exists()


def test_preflight_accepts_an_existing_tr3_equal_to_its_render(ws, ready):
    bridge.write(ws)
    assert cli.preflight(now=ready.now)['tr3'] == 'equal_to_render'


@pytest.mark.parametrize('hours', [47, 215])
def test_preflight_refuses_a_short_model_cutoff_margin(ws, ready, monkeypatch, hours):
    """At least max(48 h, the 48 h training stage + 168 h of live) = 216 h before the model cutoff (C.4)."""
    monkeypatch.setattr(cycle_clock, 'release', lambda: dict(model_unix_deadline=ready.now + hours * 3600,
                                                             boot_identity={}))
    with pytest.raises(ValueError, match='before the model cutoff'):
        cli.preflight(now=ready.now)


def test_preflight_refuses_low_commit_headroom(ws, ready, monkeypatch):
    monkeypatch.setattr(cli, 'commit_headroom', lambda: 11 * GB)
    with pytest.raises(ValueError, match='commit headroom'):
        cli.preflight(now=ready.now)


def test_preflight_refuses_low_disk(ws, ready, monkeypatch):
    Usage = namedtuple('Usage', 'total used free')
    monkeypatch.setattr(cli.shutil, 'disk_usage', lambda path: Usage(10 ** 13, 0, 78 * GB))  # needs 20 + 6 + 53 GB
    with pytest.raises(ValueError, match='Free disk'):
        cli.preflight(now=ready.now)


def test_preflight_refuses_busy_cpus_0_or_8(ws, ready, monkeypatch):
    monkeypatch.setattr(cli, 'pinned_processes', lambda cpus=cli.BUSY_CPUS: [
        dict(pid=4242, name='python.exe', cpus=[0], project=True)])
    with pytest.raises(ValueError, match='CPUs 0 and 8 are idle'):
        cli.preflight(now=ready.now)


def test_preflight_reports_but_never_refuses_unrelated_pinned_processes(ws, ready, monkeypatch):
    """Review 01 N14: an unrelated process pinned to CPU 0 or 8 is reported (pinned_other), not refused."""
    other = dict(pid=77, name='vendor_tool.exe', cpus=[0, 1], project=False)
    monkeypatch.setattr(cli, 'pinned_processes', lambda cpus=cli.BUSY_CPUS: [other])
    report = cli.preflight(now=ready.now)
    assert report['status'] == 'passed' and report['pinned_cpu0_or_8'] == [] and report['pinned_other'] == [other]


class FakeProcess:
    def __init__(self, pid, name, cpus, *, cmdline=None, exe=None, cwd=None):
        self.info = dict(pid=pid, name=name)
        self.pid, self._cpus, self._cmdline, self._exe, self._cwd = pid, cpus, cmdline, exe, cwd

    def _get(self, value):
        import psutil
        if value is None:
            raise psutil.AccessDenied(pid=self.pid)
        return value

    def cpu_affinity(self):
        return list(self._get(self._cpus))

    def cmdline(self):
        return self._get(self._cmdline)

    def exe(self):
        return self._get(self._exe)

    def cwd(self):
        return self._get(self._cwd)


def test_pinned_processes_marks_project_processes_only(monkeypatch):
    """N14 rule: 'splendor' in the command line, executable or working folder, or a python whose command line cannot
    be read, is a project process; other pinned processes are reported only; this process and its parents excluded."""
    import psutil
    repo = r'C:\Users\x\Desktop\splendor_ground0'
    rows = [FakeProcess(1, 'python.exe', [0], cmdline=['python', '-m', 'pytest'], exe='python.exe', cwd=repo),
            FakeProcess(2, 'python.exe', [0], cmdline=['python', '-B', '-u', '-m', 'tools.splendorust_cycle3_20261206.worker'],
                        exe=r'C:\anaconda3\python.exe', cwd=r'C:\elsewhere'),
            FakeProcess(3, 'nvcontainer.exe', [0], cmdline=[r'C:\Program Files\NVIDIA\nvcontainer.exe'],
                        exe=r'C:\Program Files\NVIDIA\nvcontainer.exe', cwd='C:\\'),
            FakeProcess(4, 'python.exe', [8]),
            FakeProcess(5, 'svchost.exe', [0, 1]),
            FakeProcess(6, 'engine.exe', [8, 9], cmdline=['engine.exe'], exe=repo + r'\target\release\engine.exe', cwd='C:\\'),
            FakeProcess(7, 'game.exe', list(range(20)), cmdline=['game'], exe='game.exe', cwd=repo),
            FakeProcess(8, 'python.exe', [10, 11], cmdline=['python', '-m', 'tools.splendorust_x'], exe='p', cwd=repo),
            FakeProcess(9, 'locked.exe', None)]
    monkeypatch.setattr(psutil, 'process_iter', lambda attrs=None: iter(rows))
    monkeypatch.setattr(psutil, 'cpu_count', lambda logical=True: 20)
    monkeypatch.setattr(cli, 'own_lineage', lambda: {1})
    found = {row['pid']: row['project'] for row in cli.pinned_processes()}
    assert found == {2: True, 3: False, 4: True, 5: False, 6: True}


def test_system_probes_are_read_only_and_well_formed():
    assert cli.commit_headroom() > 0
    rows = cli.pinned_processes()
    assert type(rows) is list and all(set(r) == {'pid', 'name', 'cpus', 'project'} for r in rows)
    assert all(r['project'] in (True, False) for r in rows)
    assert not {r['pid'] for r in rows} & cli.own_lineage()


# ---------------------------------------------------------------- the corrected-sources guard runs first

@pytest.mark.parametrize('argv', [['render'], ['preflight'], ['status'], ['admit', '--check', 'x', '--closeout', 'y'],
                                  ['request', '--stage', 's', '--qualification-exit', 'q', '--admission', 'a'], ['bogus'],
                                  ['closeout-template', '--check', 'x'], ['launch', '--request', 'q', '--sha256', 'h'],
                                  ['qualify', '--stage', 's'], ['accept', '--exit', 'e']])
def test_cli_main_checks_the_corrected_sources_first(monkeypatch, argv):
    def refuse():
        raise RuntimeError('guard first')
    monkeypatch.setattr(guard, 'verify_runtime_sources', refuse)
    for name in ('render', 'preflight', 'status', 'verify'):
        monkeypatch.setattr(cli, name, lambda *a, **k: pytest.fail('Work before the corrected-sources guard'))
    with pytest.raises(RuntimeError, match='guard first'):
        cli.main(argv)


def test_same_training_checks_the_corrected_sources_first_and_needs_tr3(monkeypatch):
    with pytest.raises(ValueError, match='TR3 is rendered'):
        same_training.modules()

    def refuse():
        raise RuntimeError('guard first')
    monkeypatch.setattr(guard, 'verify_runtime_sources', refuse)
    monkeypatch.setattr(same_training, 'run', lambda **k: pytest.fail('Work before the corrected-sources guard'))
    with pytest.raises(RuntimeError, match='guard first'):
        same_training.main(['run'])


def test_bridge_cli_checks_the_corrected_sources_first(monkeypatch):
    """Review 01 N15."""
    def refuse():
        raise RuntimeError('guard first')
    monkeypatch.setattr(guard, 'verify_runtime_sources', refuse)
    monkeypatch.setattr(bridge, 'write', lambda *a, **k: pytest.fail('Work before the corrected-sources guard'))
    monkeypatch.setattr(bridge, 'verify', lambda *a, **k: pytest.fail('Work before the corrected-sources guard'))
    for argv in (['render', '--base', 'x'], ['verify'], ['verify', '--base', 'x'], []):
        with pytest.raises(RuntimeError, match='guard first'):
            bridge.main(argv)


def test_qualify_refuses_inside_a_job_before_writing_anything(ws, monkeypatch):
    """Review 01 N4: the owned qualification phase needs the user's Terminal tab, like launch."""
    monkeypatch.setattr(cs, 'shell_job', lambda: dict(in_job=True, breakaway_ok=False, can_launch=False))
    monkeypatch.setattr(c, 'artifact', lambda *a, **k: pytest.fail('qualify read or wrote before the Job check'))
    before = written(ws)
    with pytest.raises(ValueError, match="Terminal tab"):
        st.qualify(dict(path=f'{P3}/training/qualification_freeze01.json', bytes=1, sha256='0' * 64))
    assert written(ws) == before and not (c.PREP / st.QUALIFICATION_ROOT).exists()


def test_entry_points_name_the_guard():
    for name in ('cli.py', 'same_training.py', 'bridge.py'):
        text = (bridge.ROOT / bridge.GL3 / name).read_text(encoding='utf-8')
        assert 'guard.verify_runtime_sources()' in text, name
    text = bridge.render('worker.py').decode('utf-8')
    assert 'runtime_sources==guard.SOURCE_HASHES' in text
