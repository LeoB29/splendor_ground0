"""New namespace, immutable records, authenticated reads and actual limits."""
from pathlib import Path
import hashlib
import json
import math
import os
import shutil
import time
import uuid

ROOT = Path(__file__).resolve().parents[2]
PREP = ROOT/'outputs/splendorust_cycle2_preparation_20261125_01/collection'
OUT = ROOT/'outputs/splendorust_cycle2_collection_20261125_01'
SCHEMA = 'splendorust_cycle2_collection_v1'
TEACHER = 'larger_r0'
WEIGHTS = '1965afb0043dfb5a49d2e18aa3f4417c3d147331336af739b3c4051c69125aeb'
INTERNAL_SECONDS, COMPLETE_SECONDS = 119., 120.

def require(value, message):
    if not value: raise ValueError('CYCLE2_COLLECTION: '+message)

def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)

def digest(value): return hashlib.sha256(canonical(value).encode()).hexdigest()

def safe_path(path, *, output=False):
    from tools.splendorust_future_pause_20261122.receipts import _path_parts,_not_link
    if type(path) is str and not Path(path).is_absolute():_path_parts(path)
    value = Path(path)
    if value.is_absolute():
        require(value.is_relative_to(ROOT), 'Workspace path required')
        value = value.relative_to(ROOT)
    parts=_path_parts(value.as_posix());result=ROOT.joinpath(*parts)
    for ancestor in reversed([ROOT,*ROOT.parents]):_not_link(ancestor)
    cursor=ROOT
    for part in parts:
        cursor=cursor/part
        if cursor.exists() or cursor.is_symlink():_not_link(cursor)
        else:require(output, 'Existing input required')
    if output:
        require(result.is_relative_to(PREP) or result.is_relative_to(OUT), 'New collection destinations only')
    return result

def artifact(path):
    path = safe_path(path)
    require(path.is_file(), 'Regular artifact file required')
    before = path.stat();sha=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):sha.update(block)
    after = path.stat()
    require((before.st_size,before.st_mtime_ns,before.st_ino)==(after.st_size,after.st_mtime_ns,after.st_ino), 'Stable artifact')
    return dict(path=path.relative_to(ROOT).as_posix(), bytes=before.st_size, sha256=sha.hexdigest())

def read(path):
    from tools.splendorust_collection4096_resume_20261118_v2.collection.storage import parse_bytes
    path=safe_path(path);require(path.is_file(), 'Regular JSON file required')
    return parse_bytes(path.read_bytes())

def read_artifact(item, boundary=lambda:None):
    require(type(item) is dict and set(item)=={'path','bytes','sha256'}, 'Exact artifact descriptor')
    require(type(item['bytes']) is int and item['bytes']>=0 and type(item['sha256']) is str and
        len(item['sha256'])==64 and set(item['sha256'])<=set('0123456789abcdef'), 'Strict artifact fields')
    boundary(); path=safe_path(item['path']); before=path.stat(); raw=path.read_bytes(); after=path.stat()
    require((before.st_size,before.st_mtime_ns,before.st_ino)==(after.st_size,after.st_mtime_ns,after.st_ino)
        and len(raw)==item['bytes'] and hashlib.sha256(raw).hexdigest()==item['sha256'], 'Fresh exact artifact bytes')
    from tools.splendorust_collection4096_resume_20261118_v2.collection.storage import parse_bytes
    boundary(); return parse_bytes(raw)

def verify(items, boundary=lambda:None):
    from tools.splendorust_phased_verification_20261124.content import FreshContentEpoch
    external=[]
    for item in items:
        boundary()
        if Path(item['path']).is_absolute(): external.append(item)
        else: require(artifact(item['path'])==item, 'Bound input bytes: '+item['path'])
    if external:
        epoch=FreshContentEpoch(ROOT,boundary=boundary,external_inputs=external)
        epoch.verify_closure(external,[],[]);epoch.finish()
    boundary()

def save(path,value):
    path=safe_path(path,output=True)
    cursor=ROOT
    from tools.splendorust_future_pause_20261122.receipts import _not_link
    for part in path.parent.relative_to(ROOT).parts:
        cursor=cursor/part;cursor.mkdir(exist_ok=True);_not_link(cursor)
    require(not path.exists(), 'Immutable publication already exists')
    payload=(canonical(value)+'\n').encode()
    if path.parent.name in ('moves','responses','replays','captures','forensic','inference'):
        from tools.splendorust_collection4096_resume_20261118_v2.collection.storage import encode_bytes
        payload=encode_bytes(payload)
    pending=path.with_name(path.name+'.pending.'+uuid.uuid4().hex)
    with pending.open('xb') as stream:
        stream.write(payload);stream.flush();os.fsync(stream.fileno())
    # A complete, flushed file becomes visible atomically; never replace a receipt.
    if os.name=='nt':os.rename(pending,path)
    else:os.link(pending,path);pending.unlink()
    return artifact(path)

def save_once(path,value):
    path=safe_path(path,output=True)
    if path.exists():
        require(read(path)==value, 'Existing immutable publication differs')
        return artifact(path)
    return save(path,value)

def save_inventory(path,items):
    """Bounded-memory lossless final inventory; metadata result stays compact."""
    import gzip
    path=safe_path(path,output=True);path.parent.mkdir(parents=True,exist_ok=True)
    safe_path(path.parent,output=True);require(not path.exists(), 'Unique immutable inventory')
    pending=path.with_name(path.name+'.pending.'+uuid.uuid4().hex)
    raw_sha=hashlib.sha256();raw_bytes=count=0
    with pending.open('xb') as stream:
        with gzip.GzipFile(fileobj=stream,mode='wb',filename='',mtime=0,compresslevel=1) as compressed:
            for item in items:
                raw=(canonical(item)+'\n').encode();compressed.write(raw);raw_sha.update(raw);raw_bytes+=len(raw);count+=1
        stream.flush();os.fsync(stream.fileno())
    if os.name=='nt':os.rename(pending,path)
    else:os.link(pending,path);pending.unlink()
    return dict(artifact=artifact(path),records=count,raw_bytes=raw_bytes,raw_sha256=raw_sha.hexdigest(),
        codec='gzip_single_member_utf8_canonical_json_lines_v1',lossless=True)

def boundary(plan,release,*,model=False):
    import psutil
    mono,wall=time.monotonic(),time.time()
    require(release['unix_origin']<=wall<release['unix_deadline'], 'Original total UTC deadline')
    # A resumed epoch receives a verified wall-to-monotonic mapping; never new UTC time.
    require(release['monotonic_origin']<=mono<release['monotonic_deadline'], 'Original total monotonic deadline')
    if model:
        require(wall<release['model_unix_deadline'] and mono<release['model_monotonic_deadline'], 'Original model cutoff')
    limits=plan['limits']
    require(psutil.Process().memory_info().rss<=limits['process_rss'], 'Actual process RSS cap')
    require(shutil.disk_usage(ROOT).free>=limits['disk_floor'], 'Actual disk floor')

def validate_plan(plan):
    from tools import future_training_rules_20261021 as guard
    from . import schedule
    require(plan['collector_schema']==SCHEMA and plan['teacher']['model_id']==TEACHER and plan['teacher']['weights_sha256']==WEIGHTS,
        'Explicit adopted r0 teacher')
    require(plan['rules']==dict(ruleset_id=guard.RULESET_ID,catalogue_sha256=guard.CATALOGUE_SHA256,turn_contract=guard.TURN_CONTRACT), 'Corrected identity')
    require(plan['science']==dict(training_games=4096,validation_games=128,offline_games=128,
        lanes=4,cell_games=16,quota=512,world_pool=3,cpuct=.4,depth=64,internal_seconds=119.,complete_seconds=120.,
        replacements=0,retries=0,training_updates=0), 'Exact prospective science')
    require(read_artifact(plan['schedule'])==schedule.build(), 'Exact fresh schedule')
    for key in ('total_seconds','model_seconds','process_rss','aggregate_rss','disk_floor','evidence_bytes'):
        require(type(plan['limits'][key]) in (int,float) and math.isfinite(plan['limits'][key]) and plan['limits'][key]>0, 'Finite positive limit')
    require(plan['limits']['model_seconds']<=plan['limits']['total_seconds'], 'Nested original deadlines')
    require(type(plan['worker_inputs']) is list and plan['worker_inputs'], 'Complete frozen worker sources')
    from tools.splendorust_live4096_resume3_20261123 import topology
    topology.validate_placement(plan['placement'],plan['topology'])
    require(plan['cpus']==plan['placement']['model_cpus'], 'Exact frozen physical-core model placement')
    global_plan=read_artifact(plan['global_plan'])
    # Root validates the same additive effective-plan bridge at admission. Bind science locally too.
    require(all(plan['teacher'][key]==value for key,value in global_plan['teacher'].items()) and
        plan['limits']==global_plan['limits'] and plan['source_inputs']==plan['worker_inputs'], 'Global teacher/limits and complete source bridge')
    return plan

def service_options(plan,cpu):
    require(cpu in plan['cpus'], 'Service uses one declared physical model core')
    return dict(teacher=plan['teacher'],worker_inputs=plan['worker_inputs'],topology=plan['topology'],placement=plan['placement'],cpu=cpu)
