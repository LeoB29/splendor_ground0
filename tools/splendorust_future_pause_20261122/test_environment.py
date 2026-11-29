"""Small exact-environment qualification; no model or active evidence writes."""
from copy import deepcopy
import hashlib
from pathlib import Path
import json
import pytest
from tools.splendorust_future_pause_20261122 import environment as e
from tools.splendorust_future_pause_20261122 import receipts as r


def ext(path):
    return dict(path=str(path),bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest())


@pytest.fixture
def f(tmp_path,monkeypatch):
    env=tmp_path/'anaconda3';env.mkdir();(env/'python.exe').write_bytes(b'exact executable')
    windows=tmp_path/'Windows';windows.mkdir();(windows/'conhost.exe').write_bytes(b'exact console')
    root=tmp_path/'run';root.mkdir();(root/'checker.py').write_bytes(b'qualified checker')
    (root/'authority.json').write_bytes(b'frozen expected environment authority')
    monkeypatch.setattr(e,'ANACONDA_ROOT',env.as_posix())
    monkeypatch.setattr(e,'CONHOST',(windows/'conhost.exe').as_posix())
    monkeypatch.setattr(e,'__file__',str(root/'checker.py'))
    items=[ext(env/'python.exe'),ext(windows/'conhost.exe')]
    kwargs=dict(expected_items=items,authority=[r.artifact(root,'authority.json')],checker_source=r.artifact(root,'checker.py'))
    item=e.write_manifest(root,'environment.json',**kwargs)
    return dict(root=root,env=env,windows=windows,kwargs=kwargs,item=item)


def check(f,**changes):
    kwargs=deepcopy(f['kwargs']);kwargs.update(changes)
    return e.verify_environment(f['root'],f['item'],**kwargs)


def test_full_roundtrip_and_honest_scope(f):
    result=check(f)
    assert result['status']=='passed_external_environment'
    assert result['files']==2 and result['external_files_rehashed']
    assert result['historical_raw_archive_rehashed'] is False


def test_manifest_does_not_self_authorize(f):
    data=json.loads((f['root']/'environment.json').read_text())
    data['items']=data['items'][:1];data['inventory_sha256']=r.digest(data['items'])
    (f['root']/'environment.json').write_bytes((r.canonical(data)+'\n').encode())
    f['item']=r.artifact(f['root'],'environment.json')
    with pytest.raises(ValueError):check(f)


def test_same_size_external_corruption(f):
    path=f['env']/'python.exe';data=path.read_bytes();path.write_bytes(b'X'+data[1:])
    with pytest.raises(ValueError,match='External bytes changed'):check(f)


def test_external_size_change(f):
    (f['env']/'python.exe').write_bytes(b'changed')
    with pytest.raises(ValueError,match='External size changed'):check(f)


def test_missing_external(f):
    (f['env']/'python.exe').unlink()
    with pytest.raises((ValueError,FileNotFoundError)):check(f)


@pytest.mark.parametrize('name',['authority.json','checker.py','environment.json'])
def test_changed_binding(f,name):
    path=f['root']/name;path.write_bytes(path.read_bytes()+b'changed')
    with pytest.raises(ValueError):check(f)


def test_foreign_checker_even_rebound(f):
    (f['root']/'foreign.py').write_bytes(b'qualified checker')
    kwargs=dict(f['kwargs'],checker_source=r.artifact(f['root'],'foreign.py'))
    with pytest.raises(ValueError,match='Exact environment checker'):e.write_manifest(f['root'],'foreign.json',**kwargs)


def test_one_shot_publication(f):
    with pytest.raises(FileExistsError):e.write_manifest(f['root'],'environment.json',**f['kwargs'])


def test_manifest_cannot_escape(f):
    with pytest.raises(ValueError):e.write_manifest(f['root'],'../escape.json',**f['kwargs'])


@pytest.mark.parametrize('path',[
    'C:/Users/leoba/anaconda3/../outside.dll','C:/Users/leoba/anaconda3//python.exe',
    'C:/Users/leoba/anaconda3/python.exe:stream','//server/share/python.exe',
    '//?/C:/Users/leoba/anaconda3/python.exe','C:python.exe',
    'C:/Windows/System32/cmd.exe','C:/Users/leoba/anaconda3_extra/python.exe',
    'D:/Users/leoba/anaconda3/python.exe','C:/Users/leoba/anaconda3/NUL',
    'C:/Users/leoba/anaconda3/python.exe.','C:/Users/leoba/anaconda3/./python.exe'])
def test_fixed_allowlist_and_aliases(path):
    with pytest.raises(ValueError):e.external_path(path)


def test_valid_fixed_paths():
    assert e.external_path('C:\\Users\\leoba\\anaconda3\\python.exe')=='C:/Users/leoba/anaconda3/python.exe'
    assert e.external_path('C:/Windows/System32/conhost.exe')==e.CONHOST


def test_duplicate_case_alias(f):
    items=deepcopy(f['kwargs']['expected_items']);items.append(dict(items[0],path=items[0]['path'].upper()))
    with pytest.raises(ValueError,match='Duplicate'):e.normalize_items(items)


def test_count_bound(f,monkeypatch):
    monkeypatch.setattr(e,'MAX_FILES',1)
    with pytest.raises(ValueError,match='Bounded external'):check(f)


def test_byte_bound(f,monkeypatch):
    monkeypatch.setattr(e,'MAX_TOTAL_BYTES',1)
    with pytest.raises(ValueError,match='Bounded total'):check(f)


def test_boundary_checked_during_hash(f):
    calls=[]
    def boundary():
        calls.append(1)
        if len(calls)==6:raise TimeoutError('original deadline')
    with pytest.raises(TimeoutError):check(f,boundary=boundary)
    assert len(calls)==6


def test_partition_does_not_relax_containment(f):
    relative=r.artifact(f['root'],'authority.json')
    contained,external=e.partition([relative,*f['kwargs']['expected_items']])
    assert contained==[relative] and len(external)==2
    with pytest.raises(ValueError):e.partition([dict(relative,path='../escape')])


def test_reparse_component_rejected(f,monkeypatch):
    original=r._not_link
    def detect(path):
        if path==f['env']:raise ValueError('No junction')
        return original(path)
    monkeypatch.setattr(r,'_not_link',detect)
    with pytest.raises(ValueError,match='junction'):check(f)


def test_actual_inherited_inventory_is_exactly_supported():
    root=Path(__file__).resolve().parents[2]
    original=json.loads((root/'outputs/splendorust_live4096_resume2_20261122_01/freeze.json').read_text())
    contained,external=e.partition(original['worker_inputs'])
    assert len(contained)+len(external)==2289
    assert len(external)==1278 and sum(i['bytes'] for i in external)==321560385
    assert sum(i['path'].casefold()==e.CONHOST.casefold() for i in external)==1
