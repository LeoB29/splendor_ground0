"""Separate live4096 evidence, atomic publication and fixed scientific identity."""
from datetime import datetime,timezone
from pathlib import Path
import gzip,hashlib,json,os,time
ROOT=Path(__file__).resolve().parents[2]
PACKAGE='tools.splendorust_live4096_resume3_20261123'
STUDY='splendorust_live4096_resume3_20261123'
OUT=ROOT/'outputs/splendorust_live4096_resume3_20261123_01'
ORIGINAL_OUT=ROOT/'outputs/splendorust_live4096_resume2_20261122_01'
FIRST_OUT=ROOT/'outputs/splendorust_live4096_20261120_02'
ORIGINAL_PREP=ROOT/'outputs/splendorust_live4096_pause_resume_preparation_20261122_01'
FIRST_PREP=ROOT/'outputs/splendorust_live4096_preparation_20261120_02'
PREVIOUS_PACKAGE='tools.splendorust_live4096_resume2_20261122'
PREP=ROOT/'outputs/splendorust_live4096_reboot_recovery_20261123_01'
PLAN=OUT/'freeze.json'
QUAL_PLAN=PREP/'qualification_freeze.json'
BRIEF=ROOT/'docs/engineering/splendorust_live4096_brief_20261120.md'
PROTOCOL=ROOT/'docs/engineering/splendorust_live4096_storage_execution_20261120.md'
RECOVERY_PROTOCOL=ROOT/'docs/engineering/splendorust_live4096_third_recovery_20261123.md'
HISTORICAL_ROOTS=(ORIGINAL_OUT,ORIGINAL_PREP,FIRST_OUT,FIRST_PREP,
    ROOT/'outputs/splendorust_live4096_resume_20261121_01',
    ROOT/'outputs/splendorust_live4096_recovery_preparation_20261121_01')
TRAINING_OUT=ROOT/'outputs/splendorust_training4096_20261120_01'
TRAINING_FREEZE_SHA='c1a143967dfa1bd4a169c6e408c0c050a8a48e951b9390a05cf5d56c7ee0f1d5'
COMMITMENT=TRAINING_OUT/'all_checkpoints_committed.json'
PARENT_CHECKPOINT=ROOT/'outputs/external_opponent_search_20261018_02/splendorust_model.pt'
PARENT_CHECKPOINT_SHA='ef8a4521cd6c03c7075f15efee23f4cde6ec94d1b5398765cf0c24a09ad745cb'
ACTIVE_OUT=ROOT/'outputs/splendorust_collection4096_20261115_01'
IDENTITY=dict(ruleset_id='splendor_base_qualified_rules_20261018_v1',catalogue_sha256='db4776918e612eee5a6f2617719c85ec5f413d592bbab0a64058babc83a70312',turn_contract='atomic_prereveal_completed_turn_v1',origin='generated_under_declared_rules')
GiB,MiB=1024**3,1024**2
TOTAL_SECONDS,MODEL_SECONDS=192*3600,144*3600
QUAL_TOTAL_SECONDS,QUAL_MODEL_SECONDS=6*3600,5*3600
MODEL_RSS=AUDIT_RSS=PROCESS_RSS=4*GiB
AGGREGATE_RSS=12*GiB
MAX_OUTPUT=MAX_EVIDENCE_BYTES=90*GiB
MIN_DISK=5*GiB
SECONDS_PER_MOVE,INTERNAL_SECONDS=120.,119.
MAX_PLIES=2000
GAMES_PER_BLOCK=400
CANDIDATES=('larger_r0','larger_r1')
MODEL_IDS=('parent',*CANDIDATES)
OUTCOME_RULE='sequential_superiority'
DESIGNATED_CANDIDATE='larger_r0'

def require(value,message):
    if not value:raise ValueError('LIVE4096: '+message)
def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)
def digest(value):return hashlib.sha256(canonical(value).encode()).hexdigest()
def now():return datetime.now(timezone.utc).isoformat()
def _unique(pairs):
    out={}
    for key,value in pairs:require(key not in out,'Duplicate JSON key');out[key]=value
    return out
def decode_bytes(raw):
    require(0<len(raw)<=256*MiB,'Bounded nonempty JSON bytes')
    return json.loads(raw,object_pairs_hook=_unique,parse_constant=lambda s:(_ for _ in ()).throw(ValueError('Nonfinite JSON')))
def read(path):
    path=Path(path)
    with path.open('rb') as stream:compressed=stream.read(2)==b'\x1f\x8b'
    with (gzip.open(path,'rb') if compressed else path.open('rb')) as stream:raw=stream.read(256*MiB+1)
    return decode_bytes(raw)
def wait_json(path,timeout=30.,boundary=lambda:None):
    """A finite original waiting clock; parsed partial publication never escapes."""
    end=time.monotonic()+timeout;last=None
    while True:
        boundary()
        try:return read(path)
        except (OSError,ValueError,UnicodeError) as exc:last=exc
        require(time.monotonic()<end,'Bounded JSON publication wait: '+str(last))
        time.sleep(.025)
read_polled=wait_json
def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
file_hash=sha
def normalized(path):
    raw=str(Path(path).resolve())
    if raw.startswith('\\\\?\\UNC\\'):raw='\\\\'+raw[8:]
    elif raw.startswith('\\\\?\\'):raw=raw[4:]
    return Path(raw)
def artifact(path):
    path=normalized(path);return dict(path=path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path),bytes=path.stat().st_size,sha256=sha(path))
def resolve(item):return normalized(ROOT/item['path'])
def verify(items,boundary=lambda:None):
    for item in items:
        boundary();require(set(item)=={'path','bytes','sha256'},'Exact artifact descriptor')
        require(type(item['bytes']) is int and item['bytes']>=0 and artifact(resolve(item))==item,'Changed bound input: '+item['path'])
def allowed_output(path):
    path=normalized(path);return path.is_relative_to(normalized(OUT)) or path.is_relative_to(normalized(PREP))
def allowed_evidence(path):
    """Read-only provenance allowance; never expands the write destination guard."""
    path=normalized(path)
    return allowed_output(path) or any(path.is_relative_to(normalized(root)) for root in HISTORICAL_ROOTS)
def _destination(path):
    path=normalized(path);require(allowed_output(path),'Exclusive separate study/preparation output');path.parent.mkdir(parents=True,exist_ok=True);return path
def save(path,value):
    """Every JSON receipt is atomically published, including release/ready/owner."""
    path=_destination(path);require(not path.exists(),'Exclusive receipt')
    temporary=path.with_name(path.name+'.pending')
    with temporary.open('xb') as stream:
        stream.write((canonical(value)+'\n').encode());stream.flush();os.fsync(stream.fileno())
    os.rename(temporary,path);return artifact(path)
atomic_save=save
def save_gzip(path,value):
    path=_destination(path);require(path.suffix=='.gz' and not path.exists(),'Exclusive gzip evidence')
    temporary=path.with_name(path.name+'.pending')
    with temporary.open('xb') as stream:
        with gzip.GzipFile(filename='',mode='wb',fileobj=stream,mtime=0,compresslevel=3) as z:z.write((canonical(value)+'\n').encode())
        stream.flush();os.fsync(stream.fileno())
    require(read(temporary)==value,'Exact lossless gzip roundtrip before publication');os.rename(temporary,path);return artifact(path)
def status(path,value):
    path=_destination(path);require(path.name in ('stage.json','progress.json'),'Mutable status allowlist')
    temporary=path.with_suffix('.tmp')
    with temporary.open('wb') as stream:stream.write((canonical(value)+'\n').encode());stream.flush();os.fsync(stream.fileno())
    from tools.splendorust_gpu_live_20261105_03.status_io import atomic_replace_status
    atomic_replace_status(temporary,path)
def identity():
    import psutil
    p=psutil.Process();return dict(pid=p.pid,created=p.create_time())
def exact_alive(ident):
    import psutil
    try:
        p=psutil.Process(ident['pid']);return p.create_time()==ident['created'] and p.is_running()
    except psutil.NoSuchProcess:return False
def nested_artifacts(value):
    if isinstance(value,dict):
        if set(value)=={'path','bytes','sha256'}:yield value
        else:
            for item in value.values():yield from nested_artifacts(item)
    elif isinstance(value,list):
        for item in value:yield from nested_artifacts(item)
def check_deadlines(limits):
    require(limits['monotonic_origin']<=time.monotonic()<limits['monotonic_deadline'],'Original monotonic allowance expired')
    require(limits['unix_origin']<=time.time()<limits['unix_deadline'],'Original UTC allowance expired')
def plan_path(owner=None):
    if owner is not None and 'plan' in owner:path=resolve(owner['plan'])
    else:path=normalized(os.environ.get('LIVE4096_PLAN_PATH',str(PLAN)))
    require(path in (normalized(PLAN),normalized(QUAL_PLAN)),'Only separate qualification or final execution plan');return path
