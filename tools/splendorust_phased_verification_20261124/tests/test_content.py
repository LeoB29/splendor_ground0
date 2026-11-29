import hashlib, os
from pathlib import Path
import pytest
from tools.splendorust_phased_verification_20261124.content import FreshContentEpoch, EvidenceClosure

def item(root,name,data=b'abc'):
    path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
    return dict(path=name,bytes=len(data),sha256=hashlib.sha256(data).hexdigest())

def test_real_file_fresh_hash_and_deduplicated_read(tmp_path):
    row=item(tmp_path,'e/a');e=FreshContentEpoch(tmp_path)
    assert e.read_verified(row)==b'abc';assert e.read_verified(row)==b'abc'
    receipt=e.verify_closure([row],[dict(root='e',paths=['a'])],['e/missing'])
    assert e.assert_receipt(receipt,[row],[dict(root='e',paths=['a'])],['e/missing'])
    out=e.finish();assert out['files_hashed']==1 and out['physical_bytes_read']==3 and out['cache_hits']==1
    with pytest.raises(ValueError):e.read_verified(row)

def test_new_epoch_rehashes_same_length_restored_mtime(tmp_path):
    row=item(tmp_path,'a');e=FreshContentEpoch(tmp_path);e.verify_artifact(row);e.finish()
    path=tmp_path/'a';before=path.stat();path.write_bytes(b'xyz');os.utime(path,ns=(before.st_atime_ns,before.st_mtime_ns))
    with pytest.raises(ValueError,match='digest'):FreshContentEpoch(tmp_path).verify_artifact(row)

def test_file_identity_swap_rejected(tmp_path):
    row=item(tmp_path,'a');e=FreshContentEpoch(tmp_path);e.verify_artifact(row)
    (tmp_path/'b').write_bytes(b'abc');os.replace(tmp_path/'b',tmp_path/'a')
    with pytest.raises(ValueError):e.finish()

@pytest.mark.parametrize('mutation',['extra','missing','absence'])
def test_complete_directory_and_negative_dependencies(tmp_path,mutation):
    row=item(tmp_path,'e/a');e=FreshContentEpoch(tmp_path)
    e.verify_closure([row],[dict(root='e',paths=['a'])],['e/failure.json'])
    if mutation=='extra':(tmp_path/'e/b').write_bytes(b'x')
    elif mutation=='missing':(tmp_path/'e/a').unlink()
    else:(tmp_path/'e/failure.json').write_bytes(b'failure')
    with pytest.raises((ValueError,FileNotFoundError)):e.finish()

def test_prior_epoch_receipt_has_no_authority(tmp_path):
    row=item(tmp_path,'a');a=FreshContentEpoch(tmp_path);r=a.verify_closure([row],[],[])
    b=FreshContentEpoch(tmp_path)
    with pytest.raises(ValueError):b.assert_receipt(r,[row],[],[])

def test_strict_receipt_no_bool_int_confusion(tmp_path):
    row=item(tmp_path,'a');e=FreshContentEpoch(tmp_path);r=e.verify_closure([row],[],[])
    r['files']=True
    with pytest.raises(ValueError):e.assert_receipt(r,[row],[],[])

@pytest.mark.parametrize('name',['../a','e/../a','e/a:stream','e/NUL','e/a.','e/a ','e//a','e/./a'])
def test_bad_paths_rejected(tmp_path,name):
    row=item(tmp_path,'e/a');row['path']=name
    with pytest.raises(ValueError):FreshContentEpoch(tmp_path).verify_artifact(row)

def test_alias_closure_rejected(tmp_path):
    row=item(tmp_path,'e/a');alias=dict(row,path='e/A')
    with pytest.raises(ValueError):FreshContentEpoch(tmp_path).verify_closure([row,alias],[],[])

def test_cache_eviction_still_reads_authenticated_bytes(tmp_path):
    a=item(tmp_path,'a',b'abc');b=item(tmp_path,'b',b'def')
    e=FreshContentEpoch(tmp_path,max_cache_bytes=3)
    for row in [a,b,a]:assert e.read_verified(row) in (b'abc',b'def')
    result=e.finish();assert result['files_hashed']==2 and result['physical_bytes_read']==9

def test_external_requires_exact_explicit_binding(tmp_path):
    workspace=tmp_path/'workspace';workspace.mkdir();p=tmp_path/'runtime.dll';p.write_bytes(b'abc')
    row=dict(path=str(p),bytes=3,sha256=hashlib.sha256(b'abc').hexdigest())
    with pytest.raises(ValueError):FreshContentEpoch(workspace).verify_artifact(row)
    e=FreshContentEpoch(workspace,external_inputs=[row]);assert e.read_verified(row)==b'abc';e.finish()
    with pytest.raises(ValueError):FreshContentEpoch(workspace,external_inputs=[row,row])

@pytest.mark.skipif(os.name!='nt',reason='Windows external pathname aliases')
@pytest.mark.parametrize('name',[r'C:\Windows\..\System32\conhost.exe',r'C:\Windows\x:ads',
 r'C:\Windows\NUL',r'C:\Windows\x.',r'C:\Windows\x ',r'\\?\C:\Windows\x',r'\\server\share\x'])
def test_external_windows_alias_rejected(tmp_path,name):
    row=dict(path=name,bytes=0,sha256=hashlib.sha256(b'').hexdigest())
    with pytest.raises(ValueError):FreshContentEpoch(tmp_path,external_inputs=[row])

def test_mutation_while_hashing_cannot_pass(tmp_path):
    row=item(tmp_path,'a',b'a'*(2*1024**2));ticks=0
    def boundary():
        nonlocal ticks
        ticks+=1
        if ticks==4:
            with (tmp_path/'a').open('r+b') as f:f.write(b'b')
    with pytest.raises(ValueError):FreshContentEpoch(tmp_path,boundary=boundary).verify_artifact(row)

def test_collector_deduplicates_exact_and_rejects_conflicts():
    e=EvidenceClosure();row=dict(path='a',bytes=1,sha256='a'*64)
    e.observe_artifact(row);e.observe_artifact(row);e.observe_path_set('e',['b','a']);e.observe_absence('e/failure')
    assert e.result()==dict(artifacts=[row],path_sets=[dict(root='e',paths=['a','b'])],absences=['e/failure'])
    with pytest.raises(ValueError):e.observe_artifact(dict(row,sha256='b'*64))

def test_added_empty_directory_rejects_reuse(tmp_path):
    row=item(tmp_path,'e/a');e=FreshContentEpoch(tmp_path)
    e.verify_closure([row],[dict(root='e',paths=['a'])],[])
    (tmp_path/'e/extra').mkdir()
    with pytest.raises(ValueError,match='extra evidence directory'):e.finish()
