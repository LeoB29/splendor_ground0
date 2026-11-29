import ast,threading,time
from pathlib import Path
import pytest
from tools.splendorust_live4096_resume3_20261123 import common as c,owner,schedule

@pytest.fixture
def area(tmp_path,monkeypatch):
 monkeypatch.setattr(c,'PREP',tmp_path);return tmp_path

def test_readers_wait_before_atomic_release(area):
 path=area/'release.json';result=[];errors=[]
 def reader():
  try:result.append(c.wait_json(path,timeout=2))
  except BaseException as exc:errors.append(exc)
 threads=[threading.Thread(target=reader) for _ in range(4)]
 for t in threads:t.start()
 time.sleep(.04)
 # New publication never makes a partial public pathname visible.
 c.save(path,{'started':True})
 for t in threads:t.join(2)
 assert result==[{'started':True}]*4 and not errors
 assert not path.with_name(path.name+'.pending').exists()

def test_reader_retries_saved_empty_publication_counterexample(area):
 path=area/'legacy_release.json';path.write_bytes(b'');result=[]
 thread=threading.Thread(target=lambda:result.append(c.wait_json(path,timeout=2)))
 thread.start();time.sleep(.04)
 # Simulate the old writer's eventual completion. Windows readers may briefly
 # hold the file, so this test writer has its own bounded sharing retry.
 end=time.monotonic()+1
 while True:
  try:path.write_bytes(b'{"started":true}');break
  except PermissionError:
   assert time.monotonic()<end;time.sleep(.005)
 thread.join(2);assert result==[{'started':True}]

def test_atomic_publish_hides_in_progress_bytes(area):
 path=area/'owner.json';path.with_name(path.name+'.pending').write_text('{')
 assert not path.exists()
 with pytest.raises(FileExistsError):c.save(path,{'x':1})
 assert not path.exists()

def test_wait_has_original_bounded_clock(area):
 started=time.monotonic()
 with pytest.raises(ValueError,match='Bounded JSON'):c.wait_json(area/'never.json',timeout=.05)
 assert time.monotonic()-started<1

def test_duplicate_and_nonfinite_receipts_rejected(area):
 for data in (b'{"a":1,"a":2}',b'{"x":NaN}',b''):
  with pytest.raises(ValueError):c.decode_bytes(data)

def test_new_gzip_is_lossless_and_corruption_rejected(area):
 path=area/'value.json.gz';value={'values':list(range(1000))}
 c.save_gzip(path,value);assert c.read(path)==value
 path.write_bytes(path.read_bytes()[:-4])
 with pytest.raises((EOFError,OSError,ValueError)):c.read(path)

def test_schedule_balances_every_block_and_never_reuses_setup():
 pairs=[]
 for block in range(9):
  specs=schedule.stage_specs('main',block);schedule.validate_block(specs)
  assert len(specs)==400
  for candidate in c.CANDIDATES:
   assert sum(s['candidate']==candidate for s in specs)==200
   for seat in (0,1):assert sum(s['candidate']==candidate and s['candidate_seat']==seat for s in specs)==100
  for i in range(0,400,2):
   a,b=specs[i:i+2];assert a['seed_decimal']==b['seed_decimal']
   assert a['candidate']==b['candidate'] and a['candidate_seat']!=b['candidate_seat']
   pairs.append(a['seed_decimal'])
 assert len(set(pairs))==1800
 assert not set(pairs)&{s['seed_decimal'] for s in schedule.stage_specs('operational')}

def test_main_admission_needs_explicit_matching_authorization():
 from tools.splendorust_live4096_resume3_20261123.preparation import design
 plan=dict(design=design(),phase='main',**c.IDENTITY)
 for authorization in (None,{},dict(explicit_user_launch=True),dict(machine_quiet_confirmed=True)):
  with pytest.raises(ValueError):owner.launch_admission(plan,authorization)

def test_no_unaccepted_pilot_imports_or_recursive_process_kills():
 package=Path(c.__file__).parent
 for path in package.rglob('*.py'):
  if 'tests' in path.parts:continue
  tree=ast.parse(path.read_text())
  for node in ast.walk(tree):
   if isinstance(node,ast.ImportFrom):assert 'parallel_throughput' not in (node.module or '')
   if isinstance(node,ast.Import):assert not any('parallel_throughput' in n.name for n in node.names)
   if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='children':
    assert not any(k.arg=='recursive' and isinstance(k.value,ast.Constant) and k.value.value for k in node.keywords)

def test_exact_package_boundary_does_not_hide_sibling_run():
 assert owner.OWN_PACKAGE.search(c.PACKAGE+'.owner')
 assert not owner.OWN_PACKAGE.search(c.PACKAGE+'_02.owner')

def test_deadlines_never_reset():
 now=time.monotonic();wall=time.time()
 with pytest.raises(ValueError):c.check_deadlines(dict(monotonic_origin=now-2,unix_origin=wall-2,monotonic_deadline=now-1,unix_deadline=wall+100))
 with pytest.raises(ValueError):c.check_deadlines(dict(monotonic_origin=now-2,unix_origin=wall-2,monotonic_deadline=now+100,unix_deadline=wall-1))
