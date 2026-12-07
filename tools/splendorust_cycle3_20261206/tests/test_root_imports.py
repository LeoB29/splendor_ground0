"""Import smoke test for every copy, guard reach, module names, roots, teacher identity and c157."""
import ast
from collections import Counter
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path

import pytest

from tools.splendorust_cycle3_20261206 import bridge as b

ROOT_MODULES = ['tools.splendorust_cycle3_20261206.' + n for n in
                ('custody', 'common', 'execution', 'launch', 'pipeline', 'audit_cache', 'bridge',
                 'collection_stage', 'cycle_clock', 'plan', 'reservation', 'stage_preparation')]
COLLECTOR_MODULES = ['tools.splendorust_cycle3_collection_20261206.' + n for n in
                     ('common', 'schedule', 'data', 'service', 'collector', 'control', 'audit', 'replay',
                      'qualification', 'owner', 'adapters', 'preparation', 'teacher')]
GUARD = 'future_training_rules_20261021'


def _module_name(key):
    package, name = key.split('/')
    base = b.ROOT_PACKAGE if package == 'root' else b.COLLECTOR_PACKAGE
    return base if name == '__init__.py' else base + '.' + name[:-3]


@pytest.mark.parametrize('module', [*ROOT_MODULES, *COLLECTOR_MODULES])
def test_every_module_imports(module):
    assert importlib.import_module(module).__file__


def test_every_copy_is_the_imported_module():
    for key in b.ORIGINALS:
        module = importlib.import_module(_module_name(key))
        assert Path(module.__file__).resolve() == b.copy_path(key).resolve(), key


def _guard_sites(source):
    """(enclosing function, kind) for every guard import or verify_runtime_sources reference."""
    sites = []

    def visit(node, scope):
        for child in ast.iter_child_nodes(node):
            inner = scope
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                inner = scope + '.' + child.name
            if isinstance(child, ast.ImportFrom) and child.module and (
                    child.module.endswith(GUARD) or any(a.name == GUARD for a in child.names)):
                sites.append((inner, 'import', tuple(sorted(a.name for a in child.names))))
            elif isinstance(child, ast.Import) and any(a.name.endswith(GUARD) for a in child.names):
                sites.append((inner, 'import', ()))
            elif isinstance(child, ast.Attribute) and child.attr == 'verify_runtime_sources':
                sites.append((inner, 'call', ()))
            elif isinstance(child, ast.Name) and child.id == 'verify_runtime_sources':
                sites.append((inner, 'call', ()))
            visit(child, inner)
    visit(ast.parse(source), '<module>')
    return Counter(sites)


def test_guard_is_reached_where_the_originals_reach_it_plus_the_observer():
    # The one declared addition: the observer (launch.observer) now checks the sources too.
    added = {'root/launch.py': Counter({('<module>.observer', 'import', (GUARD,)): 1,
                                        ('<module>.observer', 'call', ()): 1})}
    reached = {}
    for key, original in b.ORIGINALS.items():
        before = _guard_sites((b.ROOT / original).read_text(encoding='utf-8'))
        after = _guard_sites(b.copy_path(key).read_text(encoding='utf-8'))
        assert before + added.get(key, Counter()) == after, key
        calls = sorted({scope for (scope, kind, _), n in after.items() if kind == 'call'})
        if calls:
            reached[key] = calls
    # Every process entry point calls the guard at startup.
    assert reached['root/pipeline.py'] == ['<module>.Driver.__init__']
    assert reached['root/execution.py'] == ['<module>.worker']
    assert reached['root/launch.py'] == ['<module>.observer']
    assert reached['collector/collector.py'] == ['<module>.lane_worker']
    assert reached['collector/service.py'] == ['<module>.serve']
    from tools.future_training_rules_20261021 import verify_runtime_sources
    assert verify_runtime_sources()


def _observer_harness(monkeypatch):
    from tools import future_training_rules_20261021 as guard
    from tools.splendorust_cycle3_20261206 import common as c, execution, launch
    events = []

    class Stop(Exception):
        pass

    def request(item):
        events.append(('request', item))
        return dict(root='outputs/never/used')

    def publish(path, value):
        events.append(('publish', Path(path).name, value))
        raise Stop()
    monkeypatch.setattr(launch, 'request', request)
    monkeypatch.setattr(launch, 'release_wait', lambda *args: events.append(('release_wait',)))
    monkeypatch.setattr(c, 'publish', publish)
    monkeypatch.setattr(execution, 'identity', lambda: dict(pid=1, created=2.0))
    return guard, launch, events, Stop


def test_observer_checks_runtime_sources_first_and_records_them(monkeypatch):
    guard, launch, events, Stop = _observer_harness(monkeypatch)
    real = guard.verify_runtime_sources

    def checked():
        events.append(('guard',))
        return real()
    monkeypatch.setattr(guard, 'verify_runtime_sources', checked)
    item = dict(path='outputs/x/driver_request.json', bytes=1, sha256='a' * 64)
    with pytest.raises(Stop):
        launch.observer(item)
    assert [e[0] for e in events] == ['guard', 'request', 'release_wait', 'publish']
    name, claim = events[-1][1:]
    assert name == 'observer_claim.json' and claim['runtime_sources'] == real() and claim['request'] == item


@pytest.mark.parametrize('error', [ValueError('FUTURE_RULES: source changed: tools/x.py'), OSError('unreadable source')])
def test_observer_fails_closed_before_any_claim_when_the_check_fails(monkeypatch, error):
    guard, launch, events, Stop = _observer_harness(monkeypatch)

    def refused():
        raise error
    monkeypatch.setattr(guard, 'verify_runtime_sources', refused)
    with pytest.raises(type(error)) as found:
        launch.observer(dict(path='outputs/x/driver_request.json', bytes=1, sha256='a' * 64))
    assert found.value is error and events == []


def test_no_copy_names_a_cycle2_package_module_or_the_old_coordinator():
    forbidden = ('splendorust_cycle2_20261125', 'splendorust_cycle2_collection_20261125',
                 'splendorust_cycle2_training_20261125', b.FUTURE_PAUSE_COORDINATOR, b.FUTURE_PAUSE_CUSTODY,
                 'execution_v4', 'launch_v4', 'pipeline_v4', 'audit_cache_v4', '"tools.splendorust_future_pause_20261122.coordinator"')
    for key in b.ORIGINALS:
        text = b.copy_path(key).read_text(encoding='utf-8')
        for name in forbidden:
            assert name not in text, (key, name)


def test_module_tables_and_command_strings_name_cycle3(monkeypatch):
    from tools.splendorust_cycle3_20261206 import common as c, execution, launch, custody
    assert execution.MODULES['collection'] == 'tools.splendorust_cycle3_collection_20261206.owner'
    assert importlib.util.find_spec(execution.MODULES['collection']) is not None
    # Declared fail-closed: no cycle-3 training package exists yet.
    assert execution.MODULES['training'] == 'tools.splendorust_cycle3_training_20261206.worker'
    assert importlib.util.find_spec('tools.splendorust_cycle3_training_20261206') is None
    item = dict(path='outputs/x/request.json', bytes=1, sha256='a' * 64)
    assert execution._command(Path('C:/folder'), item)[3:5] == ['-m', 'tools.splendorust_cycle3_20261206.execution']
    monkeypatch.setattr(c, 'resolve', lambda value: Path('C:/' + value['path']))
    assert launch.command(item, 'observer')[3:6] == ['-m', 'tools.splendorust_cycle3_20261206.launch', 'observer']
    assert launch.command(item, 'driver')[3:5] == ['-m', 'tools.splendorust_cycle3_20261206.pipeline']
    assert execution.JobCustody is custody.JobCustody and launch.JobCustody is custody.JobCustody
    from tools.splendorust_cycle3_collection_20261206 import owner, service, control
    import inspect
    assert 'from tools.splendorust_cycle3_20261206.execution import validate_exit' in inspect.getsource(owner.verified_phase)
    assert control.JobCustody is service.JobCustody and service.JobCustody.__module__ == custody.__name__


def test_roots_and_publish_allowlist(tmp_path, monkeypatch):
    from tools.splendorust_cycle3_20261206 import common as c
    from tools.splendorust_cycle3_collection_20261206 import common as cc
    assert c.PREP == c.ROOT / b.PREP3 and c.OUT == c.PREP / 'cycle' and c.OUT.is_relative_to(c.PREP)
    assert c.PLAN == c.OUT / 'plan.json' and cc.PREP == c.PREP / 'collection' and cc.OUT == c.ROOT / b.GAMES3
    import inspect
    assert inspect.getsource(c.publish).count("ROOT / 'outputs/") == 1
    # Exercise the frozen publisher logic on a temporary workspace with the same relative layout.
    monkeypatch.setattr(c, 'ROOT', tmp_path)
    monkeypatch.setattr(c, 'PREP', tmp_path / b.PREP3)
    monkeypatch.setattr(c, 'OUT', tmp_path / b.PREP3 / 'cycle')
    for path in (b.PREP3 + '/cycle/cycle_clock.json', b.PREP3 + '/collection/driver01/driver_request.json',
                 b.PREP3 + '/reviews/review01.json', b.GAMES3 + '/cells/c000/x.json'):
        assert c.publish(tmp_path / path, {'ok': True})['path'] == path
    for path in ('outputs/splendorust_cycle2_collection_20261125_01/x.json',
                 'outputs/splendorust_cycle2_preparation_20261125_01/x.json',
                 'outputs/splendorust_cycle3_training_20261206_01/x.json', 'outputs/other/x.json'):
        with pytest.raises(ValueError, match='New evidence boundary'):
            c.publish(tmp_path / path, {'ok': False})


def test_teacher_identity_is_the_adoption_records_cycle2_r0():
    from tools.splendorust_cycle3_20261206 import common as c
    from tools.splendorust_cycle3_collection_20261206 import common as cc
    raw = c.ADOPTION.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == c.ADOPTION_SHA256 == b.ADOPTION_SHA256
    adoption = json.loads(raw)
    assert adoption['data_teacher'] == adoption['working_reference'] == c.TEACHER == cc.TEACHER == 'cycle2_r0'
    assert adoption['weights_sha256'] == c.WEIGHTS == cc.WEIGHTS
    assert adoption['state_export'] == dict(path=c.EXPORT.relative_to(c.ROOT).as_posix(),
                                            bytes=adoption['state_export']['bytes'], sha256=c.EXPORT_SHA256)
    assert adoption['research_profile']['path'] == c.RESEARCH_PROFILE.relative_to(c.ROOT).as_posix()
    assert adoption['research_profile']['sha256'] == c.RESEARCH_PROFILE_SHA256
    assert 'prepared_clone03' not in str(c.EXPORT) and c.WEIGHTS in str(c.EXPORT)


def test_pipeline_literal_roots_and_fit_ids():
    import inspect
    from tools.splendorust_cycle3_20261206 import pipeline
    assert "'" + b.GAMES3 + "/engineering01/cell'" in inspect.getsource(pipeline.Driver.qualify_collection)
    assert "'" + b.GAMES3 + "/cells'" in inspect.getsource(pipeline.Driver.collect_all)
    assert "fit_id='cycle3_'+suffix" in inspect.getsource(pipeline.Driver.train_all)


def _apply(text, edits):
    for before, after, count in edits:
        assert text.count(before) == count, before[:60]
        text = text.replace(before, after)
    return text


# c157: the reviewed database is the future_pause coordinator plus exactly these three changes.
C157_DIFFERENCES = [
    ("SCHEMA='cooperative_pause_coordinator_v1'\n",
     "SCHEMA='cooperative_pause_coordinator_v1'\n"
     "# 90 s rides out every disk stall seen so far (17-46 s) while keeping a stalled move well inside its\n"
     "# 120 s decision allowance; a longer stall still stops the run fail-closed instead of forfeiting a game.\n"
     "BUSY_SECONDS = 90\n\n\n"
     "def _connect(path):\n"
     "    # sqlite3 installs the busy handler on open, before even the WAL/FULL pragmas.\n"
     "    return sqlite3.connect(path, isolation_level=None, timeout=BUSY_SECONDS)\n", 1),
    ("        db=sqlite3.connect(path,isolation_level=None,timeout=10)\n", "        db=_connect(path)\n", 1),
    ("        db=sqlite3.connect(self.path,isolation_level=None,timeout=10)\n"
     "        db.execute('PRAGMA synchronous=FULL');db.execute('PRAGMA busy_timeout=10000')\n"
     "        try:\n",
     "        db=_connect(self.path)\n"
     "        try:\n"
     "            db.execute('PRAGMA synchronous=FULL')\n", 1),
]


def test_c157_database_is_the_coordinator_plus_only_the_busy_wait():
    coordinator = (b.ROOT / 'tools/splendorust_future_pause_20261122/coordinator.py').read_text(encoding='utf-8')
    database = (b.ROOT / 'tools/splendorust_cycle2_downstream_20261129/database.py').read_text(encoding='utf-8')
    assert _apply(coordinator, C157_DIFFERENCES) == database
    from tools.splendorust_cycle2_downstream_20261129 import database as db
    from tools.splendorust_future_pause_20261122 import coordinator as old
    assert db.SCHEMA == old.SCHEMA == 'cooperative_pause_coordinator_v1' and db.BUSY_SECONDS == 90
    from tools.splendorust_cycle3_collection_20261206 import collector, control, owner
    assert collector.Coordinator is control.Coordinator is owner.Coordinator is db.Coordinator
    for key in ('collector/audit.py', 'collector/replay.py', 'root/pipeline.py'):
        text = b.copy_path(key).read_text(encoding='utf-8')
        assert b.C157_COORDINATOR in text or 'splendorust_cycle2_downstream_20261129.database' in text
