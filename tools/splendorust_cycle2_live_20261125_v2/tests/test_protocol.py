"""Real transactional Coordinator and synthetic saved-clock/closure counterexamples."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import ast,json
import pytest

from tools.splendorust_cycle2_live_20261125_v2 import common as c,lane,audit,control,replay,owner,closure,preparation
from tools.splendorust_future_pause_20261122 import coordinator as co


@pytest.fixture
def workspace(tmp_path,monkeypatch):
    monkeypatch.setattr(c,'ROOT',tmp_path);monkeypatch.setattr(c.root,'ROOT',tmp_path)
    monkeypatch.setattr(c,'OUT',tmp_path/'outputs/live');monkeypatch.setattr(c,'PREP',tmp_path/'outputs/prep')
    monkeypatch.setattr(c.root,'OUT',c.OUT);monkeypatch.setattr(c.root,'PREP',c.PREP)
    return tmp_path


@pytest.mark.parametrize('name',['../escape.json','outputs/../escape.json','outputs/trailing.','outputs/CON.json'])
def test_noncanonical_workspace_paths_rejected(workspace,name):
    with pytest.raises(ValueError):c.safe_path(workspace/name)


def test_directory_is_not_silently_resolved_or_treated_as_file(workspace):
    folder=workspace/'outputs';folder.mkdir()
    assert c.safe_path(folder)==folder and c.normalized(folder)==folder
    with pytest.raises(ValueError):c.resolve(dict(path=str(folder),bytes=1,sha256='a'*64))


def test_unapproved_external_file_rejected(workspace,tmp_path_factory):
    path=tmp_path_factory.mktemp('unapproved')/'other.exe';path.write_bytes(b'test')
    with pytest.raises(ValueError):c.normalized(path)


def test_reparse_guard_runs_without_resolving_alias(workspace,monkeypatch):
    folder=workspace/'outputs';folder.mkdir();source=folder/'x';source.write_text('{}')
    checked=[]
    def guard(path):
        checked.append(path)
        if path==folder:raise ValueError('reparse')
    monkeypatch.setattr(c,'_not_link',guard)
    with pytest.raises(ValueError,match='reparse'):c.normalized(source)
    assert folder in checked


@pytest.fixture
def authority(workspace,monkeypatch):
    clock={'monotonic':100.,'utc':1000.,'monotonic_ns':100_000_000_000,'boot_id':'synthetic'}
    monkeypatch.setattr(co,'clock',lambda:deepcopy(clock));monkeypatch.setattr(co,'boot_id',lambda:'synthetic')
    monkeypatch.setattr(lane.time,'time',lambda:clock['utc']);monkeypatch.setattr(lane.time,'monotonic',lambda:clock['monotonic'])
    state={'state':{'terminal':False},'n':0}
    coord=co.Coordinator.create(workspace/'coordinator.sqlite',lanes={0:dict(game_id='g',state=state,lease={'id':'g'})},
        model_deadline_utc=5000.,total_deadline_utc=6000.,decision_seconds=120.,internal_seconds=119.,provenance={'test':'excluded'})
    return coord,clock,state


def dispatch(authority):
    coord,clock,before=authority
    return coord.try_dispatch(0,epoch=0,game_id='g',ply=0,before_sha256=c.digest(before),owner={'identity':{'pid':1,'created':2.}})


def descriptor(name):return dict(path='outputs/'+name,bytes=10,sha256='a'*64)


def test_slow_dispatch_retains_original_token_and_single_commit(authority):
    coord,clock,before=authority;token=dispatch(authority);clock.update(monotonic=105.,utc=1005.)
    result={'action':'a'};row=dict(before=before,after={'state':{'terminal':True},'n':1},ply=0,source=descriptor('response.json'),failure=None)
    receipt=dict(result=result,received_perf_counter_ns=104_000_000_000,received_utc=1004.)
    lane.commit_move(coord,token,row,receipt,descriptor('move.json'))
    saved=coord.decision_snapshot(token['token_id'])
    assert saved['dispatch_monotonic']==100. and saved['deadline_monotonic']==220. and saved['status']=='COMMITTED'
    with pytest.raises(ValueError):lane.commit_move(coord,token,row,receipt,descriptor('move.json'))
    assert coord.lane_snapshot(0)['next_ply']==1


def test_pause_blocks_new_dispatch_but_current_timely_move_can_finish(authority):
    coord,clock,before=authority;token=dispatch(authority);coord.request_pause('user','pause')
    clock.update(monotonic=105.,utc=1005.)
    row=dict(before=before,after={'state':{'terminal':False},'n':1},ply=0,source=descriptor('response.json'),failure=None)
    lane.commit_move(coord,token,row,dict(result={'a':1},received_perf_counter_ns=104_000_000_000,received_utc=1004.),descriptor('move.json'))
    snapshot=coord.lane_snapshot(0)
    refused=coord.try_dispatch(0,epoch=0,game_id='g',ply=1,before_sha256=snapshot['state_sha256'],owner={'a':1})
    assert refused['granted'] is False and snapshot['active_token'] is None
    cp=coord.checkpoint_lane(0,epoch=0,expected_head=snapshot['head'],custody=descriptor('custody.json'))
    assert cp['body']['next_ply']==1


@pytest.mark.parametrize('kind,elapsed',[('internal_119_second_guard',119.),('external_120_second_guard',120.),('service_120_second_watchdog',120.)])
def test_deadline_forfeit_consumes_only_original_full_allowance(authority,kind,elapsed):
    coord,clock,before=authority;token=dispatch(authority);clock.update(monotonic=100.+elapsed,utc=1000.+elapsed)
    row=dict(source=descriptor('response.json'),failure=kind,actor=0)
    lane.commit_move(coord,token,row,{},descriptor('move.json'))
    decision=coord.decision_snapshot(token['token_id']);state=coord.lane_snapshot(0)
    assert decision['status']=='COMMITTED_FORFEIT' and state['terminal'] is True and state['state']==before
    assert audit.move_item(decision)==descriptor('move.json')
    with pytest.raises(ValueError):lane.commit_move(coord,token,row,{},descriptor('move.json'))


@pytest.mark.parametrize('kind,elapsed',[('internal_119_second_guard',118.99),('external_120_second_guard',119.99)])
def test_early_error_cannot_become_deadline_loss(authority,kind,elapsed):
    coord,clock,before=authority;token=dispatch(authority);clock.update(monotonic=100.+elapsed,utc=1000.+elapsed)
    with pytest.raises(ValueError):lane.commit_move(coord,token,dict(source=descriptor('r'),failure=kind,actor=0),{},descriptor('m'))
    assert coord.decision_snapshot(token['token_id'])['status']=='ACTIVE'


def test_unknown_interruption_cannot_be_retried_or_cleanly_checkpointed(authority):
    coord,_,_=authority;token=dispatch(authority);coord.mark_unknown(token['token_id'],{'preserved':True})
    row=coord.lane_snapshot(0)
    assert dispatch(authority)['granted'] is False
    with pytest.raises(ValueError):coord.checkpoint_lane(0,epoch=0,expected_head=row['head'],custody={'a':1})


def test_fixed_whole_game_replay_selection():
    from tools.splendorust_cycle2_live_20261125_v2 import schedule
    from tools.splendorust_cycle2_20261125 import reservation
    for block in range(9):
        specs=[x for p in reservation.live_pairs() if p['stage']=='main' and p['block']==block for x in schedule.expand(p)]
        chosen=replay.selected_games(dict(stage='main',specs=specs))
        assert len(chosen)==4 and [x['pair_index'] for x in chosen]==[block*200]*2+[block*200+1]*2
    specs=[x for p in reservation.live_pairs() if p['stage']=='operational' for x in schedule.expand(p)]
    assert replay.selected_games(dict(stage='operational',specs=specs))==specs and len(specs)==8


def test_cleanup_classifier_no_normal_or_arbitrary_nonzero_exception(monkeypatch):
    class Custody:
        def empty_proof(self,*,forced):assert forced is False;raise ValueError('nonzero actual member')
    with pytest.raises(ValueError,match='nonzero'):control.retirement_proof(Custody(),{'services':[]},None,0,0)


def test_expected_retirement_never_depends_on_mutable_current_epoch():
    tree=ast.parse(Path(owner.__file__).read_text());fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='expected_retirement_identities')
    text=ast.unparse(fn)
    assert 'reuse_guard' not in text and 'SavedCoordinator' in text and 'verify_cleanup' in text
    assert 'kernel.verify_observations' in text and 'identity != result' in text


def test_no_historical_loader_or_implicit_model_ids_in_live_worker():
    text=Path(lane.__file__).read_text()
    assert 'verify_runtime_sources()' in text and text.count('verify_runtime_sources()')==1
    assert 'manager.start()' in text and text.index('manager.start()')<text.index('coord.try_dispatch(')
    assert 'mark_unknown' in text and 'failed_decision_retried' not in text


def test_inventory_rejects_unfinished_publication(workspace):
    folder=workspace/'outputs';folder.mkdir();(folder/'x.pending').write_text('unfinished')
    with pytest.raises(ValueError,match='incomplete'):closure.Inventory().folder(folder)


def test_exact_source_copy_for_lossless_record_codec():
    from tools.splendorust_cycle2_live_20261125_v2 import runtime_bridge
    root=Path(__file__).resolve().parents[3]
    original=(root/'tools/splendorust_live4096_resume3_20261123/live/shared_records.py').read_text()
    current=(root/'tools/splendorust_cycle2_live_20261125_v2/shared_records.py').read_text()
    expected=original.replace('from .. import common as c','from . import common as c')
    for before,after in runtime_bridge.CHANGES['shared_records.py']:
        assert before in expected
        expected=expected.replace(before,after)
    assert current==expected


def test_complete_spool_and_clock_source_bridges():
    from tools.splendorust_cycle2_live_20261125_v2 import protocol_bridge
    result=protocol_bridge.verify()
    assert result['status']=='passed' and result['models']==result['games']==0


def test_ready_receipt_required_before_polling_sqlite(workspace,monkeypatch):
    folder=workspace/'outputs';folder.mkdir();(folder/'coordinator.sqlite').write_bytes(b'not-committed')
    monkeypatch.setattr(control,'Coordinator',lambda *args:pytest.fail('Never open partially initialized authority'))
    assert control.qualification_pause_ready(folder) is False


def test_exact_rss_race_helper_matches_collector_v3():
    root=Path(__file__).resolve().parents[3]
    def function(path):
        tree=ast.parse(path.read_text());return ast.dump(next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='read_owned_rss'),include_attributes=False)
    assert function(Path(control.__file__))==function(root/'tools/splendorust_cycle2_collection_20261125_v3/control.py')


@pytest.mark.parametrize('case',['before_open','during_read','reused_pid'])
@pytest.mark.parametrize('actually_exited',[True,False])
def test_rss_race_requires_original_retained_handle_exit(case,actually_exited):
    import psutil
    calls=[]
    def alive(handle):calls.append(handle);return True if len(calls)==1 else not actually_exited
    custody=SimpleNamespace(api=SimpleNamespace(alive=alive));item=dict(handle=7,identity=dict(pid=123,created=456.))
    def factory(pid):
        assert pid==123
        if case=='before_open':raise psutil.NoSuchProcess(pid)
        def memory():raise psutil.NoSuchProcess(pid)
        return SimpleNamespace(create_time=lambda:999. if case=='reused_pid' else 456.,memory_info=memory)
    if actually_exited:assert control.read_owned_rss(item,custody,process_factory=factory)==0
    else:
        with pytest.raises(ValueError):control.read_owned_rss(item,custody,process_factory=factory)


def test_rss_access_denied_is_not_hidden():
    import psutil
    custody=SimpleNamespace(api=SimpleNamespace(alive=lambda _:True))
    def factory(pid):raise psutil.AccessDenied(pid)
    with pytest.raises(psutil.AccessDenied):control.read_owned_rss(dict(handle=7,identity=dict(pid=123,created=456.)),custody,process_factory=factory)


def inherited_runtime():
    root=Path(__file__).resolve().parents[3]
    plan=json.loads((root/'outputs/splendorust_live4096_resume3_20261123_01/freeze.json').read_text())
    return next(item for item in plan['worker_inputs'] if Path(item['path']).name=='gzip.py')


def test_exact_inherited_external_runtime_has_separate_frozen_route():
    item=inherited_runtime()
    with pytest.raises(ValueError):c.resolve(item)
    proof=c.verify([item],external_inputs=[item])
    assert proof['files_hashed']==1
    inventory=closure.Inventory([item]);inventory.add(item)
    assert inventory.value()['artifacts']==[item]


@pytest.mark.parametrize('mutation',['digest','bytes','alien_path','case_alias'])
def test_frozen_external_runtime_route_rejects_changes(mutation):
    item=inherited_runtime();bad=deepcopy(item)
    if mutation=='digest':bad['sha256']='0'*64
    elif mutation=='bytes':bad['bytes']+=1
    elif mutation=='alien_path':bad['path']=str(Path(item['path']).with_name('json.py'))
    else:bad['path']=item['path'].replace('gzip.py','GZIP.py')
    with pytest.raises(ValueError):c.verify([bad],external_inputs=[item])
    with pytest.raises(ValueError):closure.Inventory([item]).add(bad)


def test_duplicate_runtime_allowlist_only_deduplicates_identical_obligations():
    item=inherited_runtime()
    assert c.runtime_allowlist([item,item])==[item]
    for changed in (dict(item,sha256='0'*64),dict(item,path=item['path'].replace('gzip.py','GZIP.py'))):
        with pytest.raises(ValueError):c.runtime_allowlist([item,changed])


def test_cache_epoch_keeps_spec_but_deduplicates_runtime_allowlist():
    from tools.splendorust_cycle2_live_20261125_v2 import cache
    item=inherited_runtime();spec=dict(original_plan=item,checker_sources=[item],inputs=[item])
    saved=deepcopy(spec);epoch=cache.epoch_for(spec)
    assert len(epoch._external)==1 and spec==saved
    epoch.verify_artifact(item);assert epoch.finish()['files_hashed']==1
