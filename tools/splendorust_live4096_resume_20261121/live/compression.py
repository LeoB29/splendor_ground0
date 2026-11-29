"""Archive only fresh, closed, unbound working files, with exact byte receipts."""
from pathlib import Path
import gzip,hashlib,os
from . import common as c

def archive(path):
    path=Path(path).resolve();c.require(c.allowed_output(path),'Only this attempt owns the fresh working file')
    target=path.with_name(path.name+'.gz');temporary=target.with_name(target.name+'.pending')
    c.require(path.is_file() and not target.exists(),'Fresh exclusive closed-log archive')
    before=c.artifact(path)
    with path.open('rb') as source,temporary.open('xb') as destination:
        with gzip.GzipFile(filename='',mode='wb',fileobj=destination,mtime=0,compresslevel=3) as zipped:
            while block:=source.read(1024**2):zipped.write(block)
        destination.flush();os.fsync(destination.fileno())
    digest=hashlib.sha256();length=0
    with gzip.open(temporary,'rb') as stream:
        while block:=stream.read(1024**2):digest.update(block);length+=len(block)
    c.require(length==before['bytes'] and digest.hexdigest()==before['sha256'] and c.artifact(path)==before,'Exact original bytes survive compression')
    os.rename(temporary,target)
    # The caller has not published any descriptor referring to this working path.
    path.unlink()
    return c.artifact(target),dict(original=before,compressed=c.artifact(target),lossless=True)

def verify(item,proof,boundary=lambda:None):
    c.verify([item],boundary);c.require(proof['compressed']==item and proof['lossless'] is True,'Exact compressed archive binding')
    digest=hashlib.sha256();length=0
    with gzip.open(c.resolve(item),'rb') as stream:
        while block:=stream.read(1024**2):boundary();digest.update(block);length+=len(block)
    c.require(length==proof['original']['bytes'] and digest.hexdigest()==proof['original']['sha256'],'Independent byte-exact decompression')
    return dict(status='passed',original_bytes=length,compressed_bytes=item['bytes'])
