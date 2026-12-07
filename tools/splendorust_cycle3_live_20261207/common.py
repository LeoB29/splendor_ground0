"""Cycle-3 live namespace (copy of the accepted R2 route, 7 Dec 2026); exact descriptors and exclusive output publication."""
from pathlib import Path
import gzip
import hashlib
import json
import os
import psutil
import shutil
import sys
import time
from tools.splendorust_cycle3_20261206 import common as root  # cycle 3: the frozen R3 root (PLAN, publish)
from tools.splendorust_checks_v2_20261205 import reads as a0  # cycle 3: A0, bound below as a source edit
from tools.splendorust_future_pause_20261122.receipts import safe_path as _safe_path,_path_parts,_not_link

ROOT=root.ROOT
PREP=root.PREP/'live'
OUT=PREP/'live01'
SHAKEDOWN_OUT=PREP/'shakedown01'
MODEL_IDS=('cycle2_r0','cycle3_r0','cycle3_r1')
PACKAGE='tools.splendorust_cycle3_live_20261207'
GiB,MiB=1024**3,1024**2
MAX_PLIES,GAMES_PER_BLOCK=2000,400
MODEL_RSS=4*GiB
IDENTITY=root.IDENTITY
require,canonical,digest,now=root.require,root.canonical,root.digest,root.now


def allowed_output(path):
    path=Path(path)
    if not path.is_absolute():path=ROOT/path
    return path.is_relative_to(OUT) or path.is_relative_to(PREP)


def destination(path):
    path=Path(path).absolute();require(allowed_output(path),'New cycle2 live output only')
    parts=_path_parts(path.relative_to(ROOT).as_posix());parent=ROOT
    for part in parts[:-1]:
        parent=parent/part;parent.mkdir(exist_ok=True);_not_link(parent)
    return _safe_path(ROOT,path.relative_to(ROOT).as_posix(),existing=False)


def safe_path(path,*,output=False):
    path=Path(path)
    if not path.is_absolute():path=ROOT/path
    require(path.is_relative_to(ROOT),'Exact workspace evidence path')
    relative=path.relative_to(ROOT).as_posix()
    if relative!='.':_path_parts(relative)
    if output:require(allowed_output(path),'New cycle2 live output only')
    for ancestor in reversed([path,*path.parents]):
        if ancestor.exists() or ancestor.is_symlink():_not_link(ancestor)
    return path


def normalized(path):
    path=Path(path)
    if not path.is_absolute():path=ROOT/path
    if path.is_relative_to(ROOT):return safe_path(path)
    allowed={Path(sys.executable),Path(os.environ.get('SystemRoot','C:/Windows'))/'System32/conhost.exe'}
    require(path in allowed,'Only exact Python or console runtime external paths')
    require(not any(part in ('.','..') or part.endswith((' ','.')) for part in path.parts),'No external runtime alias')
    for ancestor in reversed([path,*path.parents]):_not_link(ancestor)
    require(path.is_file(),'Exact external runtime file')
    return path
def resolve(item):
    require(type(item) is dict and set(item)=={'path','bytes','sha256'} and type(item['bytes']) is int and item['bytes']>=0
        and type(item['sha256']) is str and len(item['sha256'])==64 and all(x in '0123456789abcdef' for x in item['sha256']),
        'Canonical exact descriptor')
    if Path(item['path']).is_absolute():
        path=normalized(item['path']);require(not path.is_relative_to(ROOT),'Workspace descriptors must use canonical relative POSIX paths')
        require(item['path']==str(path),'Exact external runtime spelling');return path
    return root.resolve(item)
def artifact(path):
    path=normalized(path)
    if path.is_relative_to(ROOT):return root.artifact(path)
    with path.open('rb') as stream:sha=hashlib.file_digest(stream,'sha256').hexdigest()
    return dict(path=str(path),bytes=path.stat().st_size,sha256=sha)
def _unique(pairs):
    result={}
    for key,value in pairs:require(key not in result,'Duplicate JSON key');result[key]=value
    return result
def decode_bytes(raw):
    require(type(raw) is bytes and 0<len(raw)<=256*MiB,'Bounded exact JSON bytes')
    return json.loads(raw,object_pairs_hook=_unique,
        parse_constant=lambda _:(_ for _ in ()).throw(ValueError('Nonfinite JSON')))
def read(path):
    # Cycle 3, A0 (docs/engineering/splendorust_check_overhead_brief_20261205.md): the qualified equivalent of the
    # R2 body. Same path checks, gzip detection, 256 MiB cap and refusal, strict JSON; no 256 MiB read request.
    return a0.read(sys.modules[__name__],path)
def save(path,value):destination(path);return root.publish(path,value)


def runtime_allowlist(items):
    """Deduplicate identical frozen runtime obligations, never aliases or conflicts."""
    exact={};folded={}
    for item in items:
        if not Path(item['path']).is_absolute():continue
        from tools.splendorust_phased_verification_20261124.content import descriptor,external_path
        descriptor(item);external_path(item['path'],ROOT)
        name=item['path'];require(folded.setdefault(name.casefold(),name)==name,'No case-aliased runtime path')
        require(exact.setdefault(name,item)==item,'No conflicting frozen runtime bytes')
    return [exact[k] for k in sorted(exact)]


def verify(items,boundary=lambda:None,*,external_inputs=None):
    if external_inputs is not None:
        from tools.splendorust_phased_verification_20261124.content import FreshContentEpoch
        epoch=FreshContentEpoch(ROOT,boundary=boundary,external_inputs=runtime_allowlist(external_inputs),max_cache_bytes=0)
        for item in items:epoch.verify_artifact(item)
        return epoch.finish()
    for item in items:
        boundary();require(type(item) is dict and set(item)=={'path','bytes','sha256'}
            and type(item['bytes']) is int and item['bytes']>=0,'Exact descriptor')
        require(artifact(resolve(item))==item,'Exact unchanged bound artifact')


def verify_worker_inputs(plan,boundary=lambda:None):
    # The caller has already bound this complete list to its independently
    # reviewed stage. It does not admit any external file not on that exact list.
    return verify(plan['worker_inputs'],boundary,external_inputs=plan['worker_inputs'])


def read_bound(item,boundary=lambda:None):verify([item],boundary);return read(resolve(item))


def sha(path):return artifact(path)['sha256']
def identity(pid=None):
    p=psutil.Process(pid);return dict(pid=p.pid,created=p.create_time())
def exact_alive(item):
    try:return psutil.Process(item['pid']).create_time()==item['created'] and psutil.Process(item['pid']).is_running()
    except psutil.NoSuchProcess:return False
def save_gzip(path,value):
    path=destination(path);require(path.suffix=='.gz' and not path.exists(),'Exclusive gzip evidence')
    pending=path.with_name(path.name+'.pending')
    with pending.open('xb') as stream:
        with gzip.GzipFile(filename='',mode='wb',fileobj=stream,mtime=0,compresslevel=3) as zipped:
            zipped.write((canonical(value)+'\n').encode())
        stream.flush();os.fsync(stream.fileno())
    require(read(pending)==value,'Exact complete gzip roundtrip');os.rename(pending,path);return artifact(path)
def plan_path(owner=None):
    if owner is not None:
        require('plan' in owner,'Explicit frozen live implementation descriptor');path=resolve(owner['plan'])
    else:
        require('CYCLE2_LIVE_PLAN_PATH' in os.environ,'No implicit historical plan fallback')
        path=normalized(os.environ['CYCLE2_LIVE_PLAN_PATH'])
    require(allowed_output(path),'Only separately frozen new live implementation plan')
    return path


def save_once(path,value):
    path=safe_path(path,output=True)
    if path.exists():require(read(path)==value,'Existing immutable evidence cannot be replaced');return artifact(path)
    return save(path,value)


def validate_plan(plan,*,qualification=False):
    require(plan['live_implementation_schema']=='cycle2_live_implementation_v1' and plan['identity']==IDENTITY,
        'New corrected prospective live implementation')
    scientific=read_bound(plan['global_plan'])
    require(scientific['live']['candidates']==['cycle3_r0','cycle3_r1'] and scientific['live']['designated_candidate']=='cycle3_r0' and
        scientific['live']['reference']=='cycle2_r0' and scientific['live']['max_games']==3600 and
        scientific['live']['operational_games']==8 and scientific['live']['games_per_look']==400 and
        scientific['live']['timeouts']=='loss' and plan['limits']==scientific['limits'],
        'Same complete frozen scientific design and original resource limits')
    require(plan['qualification_only'] is False and plan['commitment'] is not None or
        qualification is True and plan['qualification_only'] is True and plan['commitment'] is None,
        'Actual games require both committed endpoints; clones are excluded qualification only')
    from .service import validate_bindings
    validate_bindings(plan,'qualification' if qualification else 'main')
    from .provenance import validate_plan as validate_model_closure
    validate_model_closure(plan)
    require(len(plan['cpus'])==4 and len(set(plan['cpus']))==4 and
        len(plan['placement']['controller_cpus'])>=4 and
        not set(plan['cpus']).intersection(plan['placement']['controller_cpus']),
        'Four explicitly separate model and supervisor cores')
    from .route import of_plan
    of_plan(plan)  # cycle 3: R2's scientific geometry, or the exactly bound shakedown geometry
    return plan


_last_resource_check={}
def boundary(plan,release,*,model):
    """Every-call original clocks; five-second actual local resource observations."""
    prefix='model_' if model else ''
    require(release['unix_origin']<=time.time()<release[prefix+'unix_deadline'] and
        release['monotonic_origin']<=time.monotonic()<release[prefix+'monotonic_deadline'],'Original cycle cutoff; never a move loss')
    key=(os.getpid(),digest(release));current=time.monotonic()
    if current-_last_resource_check.get(key,float('-inf'))>=5.:
        require(psutil.Process().memory_info().rss<=plan['limits']['process_rss'],'Actual process RSS cap')
        require(shutil.disk_usage(ROOT).free>=plan['limits']['disk_floor'],'Actual disk floor')
        _last_resource_check[key]=time.monotonic()
    require(release['unix_origin']<=time.time()<release[prefix+'unix_deadline'] and
        release['monotonic_origin']<=time.monotonic()<release[prefix+'monotonic_deadline'],'Original cutoff after resource checks')
