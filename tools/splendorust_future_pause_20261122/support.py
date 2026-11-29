"""Small durable records; this package never writes older experiment folders."""
import hashlib,json,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False,ensure_ascii=False)
def digest(value):return hashlib.sha256(canonical(value).encode()).hexdigest()
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def artifact(path):
    p=Path(path).resolve();return dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=sha(p))
def save(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('xb') as f:f.write((canonical(value)+'\n').encode());f.flush();os.fsync(f.fileno())
    return artifact(p)
def read(path):return json.loads(Path(path).read_text(encoding='utf8'))
def verify(item):
    p=(ROOT/item['path']).resolve()
    if not p.is_relative_to(ROOT) or artifact(p)!=item:raise ValueError('Artifact mismatch')
    return p
