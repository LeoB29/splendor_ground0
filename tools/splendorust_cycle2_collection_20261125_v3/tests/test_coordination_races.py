"""Regressions for the two actual qualification02 coordination failures."""
import hashlib
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace
import time
import pytest
import psutil
from tools.splendorust_cycle2_collection_20261125_v3 import common as c,control,schedule
from tools.splendorust_future_pause_20261122.coordinator import Coordinator


@pytest.fixture
def workspace(tmp_path,monkeypatch):
    monkeypatch.setattr(c,'ROOT',tmp_path);monkeypatch.setattr(c,'PREP',tmp_path/'outputs/prep')
    monkeypatch.setattr(c,'OUT',tmp_path/'outputs/out');c.OUT.mkdir(parents=True)
    return c.OUT


def test_saved_failures_are_exact_qualified_race_cases():
    root=Path(__file__).resolve().parents[3]
    paths=[('outputs/splendorust_cycle2_preparation_20261125_01/collection/actual_qualification02/driver_result.json',
        '13bdc14423be4348eeaae66735ee538b567033ef62356fe33443df682aa5c220','TypeError: \'NoneType\' object is not subscriptable'),
        ('outputs/splendorust_cycle2_collection_20261125_01/engineering/cell/epoch_0000/failure.json',
        'ca7b9018e2e56687971f9d8cfa373d71573dc54cab91528bcf3f4e3f8d129d4e','psutil.NoSuchProcess: process no longer exists (pid=29248)')]
    for name,expected,message in paths:
        raw=(root/name).read_bytes();assert hashlib.sha256(raw).hexdigest()==expected
        assert message in json.loads(raw)['error']


@pytest.mark.parametrize('schema_present',(False,True))
def test_filename_or_empty_meta_never_counts_as_ready(workspace,monkeypatch,schema_present):
    root=workspace/'cell';root.mkdir();path=root/'coordinator.sqlite'
    with sqlite3.connect(path) as db:
        if schema_present:db.execute('CREATE TABLE meta(id INTEGER PRIMARY KEY,body TEXT)')
    with pytest.raises((sqlite3.OperationalError,TypeError)):Coordinator(path)
    def forbidden(_):raise AssertionError('No SQLite access without complete ready receipt')
    monkeypatch.setattr(control,'Coordinator',forbidden)
    assert control.qualification_pause_ready(root) is False
    (root/'coordinator_ready.json.pending').write_text('{}',encoding='utf-8')
    assert control.qualification_pause_ready(root) is False


def create(root,monkeypatch):
    plan=dict(schedule=c.save(root.parent/'schedule.json',{'cells':[]}),engineering_specs=schedule.engineering())
    plan_item=c.save(root.parent/'plan.json',plan)
    release=c.save(root.parent/'release.json',dict(model_unix_deadline=time.time()+300,unix_deadline=time.time()+600))
    monkeypatch.setattr(c,'validate_plan',lambda value:value);monkeypatch.setattr(c,'boundary',lambda *_a,**_k:None)
    original=Coordinator.create
    def committed(*args,**kwargs):
        assert not (root/'coordinator_ready.json').exists()
        result=original(*args,**kwargs)
        assert result.meta_snapshot()['provenance']==kwargs['provenance']
        assert not (root/'coordinator_ready.json').exists()
        return result
    monkeypatch.setattr(Coordinator,'create',committed)
    config=control.create_cell(root,plan_item,release,dict(cell_id='engineering',specifications=schedule.engineering()),engineering=True)
    return config,Coordinator(root/'coordinator.sqlite')


def test_ready_publication_follows_commit_then_exact_all_four_active(workspace,monkeypatch):
    root=workspace/'cell';config,coord=create(root,monkeypatch)
    ready=c.read(root/'coordinator_ready.json')
    assert ready['config']==c.artifact(root/'config.json') and ready['provenance_sha256']==c.digest(config)
    assert not list(root.glob('*.pending.*'))
    assert not control.qualification_pause_ready(root)
    for lane,spec in enumerate(config['specs']):
        state=coord.lane_snapshot(lane)
        coord.try_dispatch(lane,epoch=0,game_id=spec['game_id'],ply=0,before_sha256=state['state_sha256'],owner=dict(synthetic=True))
        assert control.qualification_pause_ready(root) is (lane==3)
    control.pause(root,reason='synthetic regression')
    assert not control.qualification_pause_ready(root)


@pytest.mark.parametrize('field',('config','provenance_sha256','schema','initial_epoch'))
def test_bad_ready_binding_rejects_before_database_access(workspace,monkeypatch,field):
    root=workspace/'cell';create(root,monkeypatch);ready=c.read(root/'coordinator_ready.json')
    ready[field]='wrong'
    (root/'coordinator_ready.json').write_text(json.dumps(ready),encoding='utf-8')
    def forbidden(_):raise AssertionError('Wrong ready must reject before SQLite access')
    monkeypatch.setattr(control,'Coordinator',forbidden)
    with pytest.raises(ValueError):control.qualification_pause_ready(root)


@pytest.mark.parametrize('scenario',('ordinary','already_exited','exit_during_sample','still_live_missing','access_denied','other_error','reused_pid'))
def test_rss_race_skips_only_proved_exited_handle(scenario):
    states=[scenario!='already_exited',scenario not in ('exit_during_sample','reused_pid')]
    def alive(_):return states.pop(0) if len(states)>1 else states[0]
    custody=SimpleNamespace(api=SimpleNamespace(alive=alive));item=dict(handle=99,identity=dict(pid=12,created=1.))
    def memory():
        if scenario in ('exit_during_sample','still_live_missing'):raise psutil.NoSuchProcess(12)
        if scenario=='access_denied':raise psutil.AccessDenied(12)
        if scenario=='other_error':raise OSError('unrelated')
        return SimpleNamespace(rss=123)
    def process(pid):
        assert pid==12
        return SimpleNamespace(create_time=lambda:2. if scenario=='reused_pid' else 1.,memory_info=memory)
    if scenario in ('still_live_missing','access_denied','other_error'):
        with pytest.raises((ValueError,psutil.AccessDenied,OSError)):control.read_owned_rss(item,custody,process_factory=process)
    else:assert control.read_owned_rss(item,custody,process_factory=process)==(123 if scenario=='ordinary' else 0)


def test_final_native_proof_and_scientific_sources_are_unchanged():
    import ast,inspect
    from tools.splendorust_cycle2_collection_20261125_v2 import service as old_service,collector as old_collector,qualification as old_qualification,control as old_control
    from tools.splendorust_cycle2_collection_20261125_v3 import service,collector,qualification
    assert inspect.getsource(service)==inspect.getsource(old_service)
    assert inspect.getsource(collector)==inspect.getsource(old_collector)
    assert inspect.getsource(qualification)==inspect.getsource(old_qualification)
    original=inspect.getsource(old_control.run_epoch)
    before="""                    if not absent(item['identity']):
                        process=psutil.Process(item['identity']['pid']);rss=process.memory_info().rss
                        c.require(rss<=plan['limits']['process_rss'], 'Actual owned process RSS cap');total+=rss"""
    after="""                    rss=read_owned_rss(item,custody)
                    c.require(rss<=plan['limits']['process_rss'], 'Actual owned process RSS cap');total+=rss"""
    assert original.count(before)==1
    assert ast.dump(ast.parse(original.replace(before,after)))==ast.dump(ast.parse(inspect.getsource(control.run_epoch)))
