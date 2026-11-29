"""Fresh content authority for semantic checkpoint reuse; never trust timestamps alone.

Every new epoch reads and hashes each admitted physical file. Within that epoch,
identical requests share the completed hash, with identity/metadata checks before
reuse and at closure. The metadata checks retain the original verifier's mutation
checks; they never replace the first content hash of a new epoch.
"""
from collections import OrderedDict
from copy import deepcopy
import hashlib, hmac, json, os, stat, uuid
from pathlib import Path, PureWindowsPath
from tools.splendorust_future_pause_20261122.receipts import safe_path, _not_link, _path_parts

def require(ok,message):
    if not ok:raise ValueError('PHASE_CONTENT: '+message)

def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()

def digest(value):return hashlib.sha256(canonical(value)).hexdigest()

def descriptor(item):
    require(type(item) is dict and set(item)=={'path','bytes','sha256'},'Exact physical artifact descriptor')
    require(type(item['path']) is str and type(item['bytes']) is int and item['bytes']>=0 and
        type(item['sha256']) is str and len(item['sha256'])==64 and
        all(x in '0123456789abcdef' for x in item['sha256']),'Strict physical descriptor fields')
    return item

def stamp(info):
    return (info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns)

def external_path(name,root):
    require(type(name) is str,'Exact external pathname')
    if os.name=='nt':
        parsed=PureWindowsPath(name)
        require(len(parsed.drive)==2 and parsed.drive[1]==':' and parsed.drive[0].isalpha() and
            parsed.root=='\\' and not name.startswith(('\\\\','//')) and str(parsed)==name,
            'Canonical local drive runtime pathname')
        _path_parts('/'.join(parsed.parts[1:]))
    else:
        require(name.startswith('/') and not name.startswith('//'),'Canonical absolute runtime pathname')
        _path_parts(name[1:])
    path=Path(name)
    require(path.is_absolute() and str(path.absolute())==name and not path.is_relative_to(root),
        'External runtime input outside workspace')
    return path

class FreshContentEpoch:
    def __init__(self,root,*,boundary=lambda:None,max_cache_bytes=64*1024**2,external_inputs=()):
        self.root=Path(root).absolute();self.boundary=boundary
        require(type(max_cache_bytes) is int and max_cache_bytes>=0,'Bounded optional byte cache')
        self.max_cache_bytes=max_cache_bytes;self._cache=OrderedDict();self._cached_bytes=0
        self.epoch_id=uuid.uuid4().hex;self._key=os.urandom(32);self._receipts={}
        self._files={};self._sets={};self._absent=set();self._finished=False
        self._external={};external_names=set()
        for item in external_inputs:
            descriptor(item);path=external_path(item['path'],self.root)
            require(item['path'].casefold() not in external_names,'No duplicate or aliased external runtime input')
            external_names.add(item['path'].casefold())
            require(self._external.setdefault(item['path'],deepcopy(item))==item,'Consistent external runtime binding')
        self.bytes_hashed=0;self.files_hashed=0;self.bytes_read=0;self.cache_hits=0

    def _active(self):require(not self._finished,'Closed content epoch cannot admit more evidence')

    def _path(self,item):
        descriptor(item)
        if Path(item['path']).is_absolute():
            require(self._external.get(item['path'])==item,'Exact trusted external-runtime allowlist')
            path=Path(item['path'])
            for ancestor in reversed([path,*path.parents]):_not_link(ancestor)
            require(path.is_file(),'External runtime input is a regular file')
            return path
        return safe_path(self.root,item['path'])

    def _stable(self,path,expected):
        self.boundary();require(stamp(path.stat())==expected,'Evidence changed within content epoch: '+str(path))

    def _remember_bytes(self,key,data):
        if len(data)>self.max_cache_bytes:return
        if key in self._cache:self._cached_bytes-=len(self._cache.pop(key))
        self._cache[key]=data;self._cached_bytes+=len(data)
        while self._cached_bytes>self.max_cache_bytes:
            _,old=self._cache.popitem(last=False);self._cached_bytes-=len(old)

    def _hash(self,item,*,return_bytes):
        self._active();path=self._path(item);name=item['path'];self.boundary()
        if name in self._files:
            previous,identity=self._files[name]
            require(previous==item,'One path cannot bind conflicting content')
            self._stable(path,identity)
            if not return_bytes:return None
            if name in self._cache:
                self.cache_hits+=1;data=self._cache.pop(name);self._cache[name]=data;return data
        before=path.stat();require(stat.S_ISREG(before.st_mode) and before.st_size==item['bytes'],'Exact regular file length')
        value=hashlib.sha256();parts=[];length=0
        with path.open('rb') as stream:
            opened=stamp(os.fstat(stream.fileno()))
            # Windows CRT fstat reports legacy ctime differently from Path.stat.
            # Device, file identity, size and mtime are common to both APIs.
            require(opened[:4]==stamp(before)[:4],'Opened exact inspected file identity')
            while True:
                self.boundary();chunk=stream.read(1024**2)
                if not chunk:break
                value.update(chunk);length+=len(chunk)
                if return_bytes:parts.append(chunk)
            require(stamp(os.fstat(stream.fileno()))==opened,'Evidence stable while hashing')
        self._stable(path,stamp(before))
        require(length==item['bytes'] and value.hexdigest()==item['sha256'],'Fresh byte digest mismatch: '+name)
        self.bytes_read+=length
        if name not in self._files:self.files_hashed+=1;self.bytes_hashed+=length
        self._files[name]=(deepcopy(item),stamp(before))
        if return_bytes:
            data=b''.join(parts);self._remember_bytes(name,data);return data

    def read_verified(self,item):
        require(descriptor(item)['bytes']<=256*1024**2,'Bounded parsed artifact')
        return self._hash(item,return_bytes=True)

    def verify_artifact(self,item):self._hash(item,return_bytes=False)

    def _inventory(self,root_name):
        root=safe_path(self.root,root_name,existing=False);require(root.is_dir(),'Inventory root is a real directory')
        result=[];directories=[]
        for parent,dirs,files in os.walk(root,followlinks=False):
            self.boundary()
            for name in [*dirs,*files]:
                path=Path(parent)/name;info=path.lstat()
                require(not stat.S_ISLNK(info.st_mode) and not(getattr(info,'st_file_attributes',0)&0x400),
                    'No link or reparse point in complete inventory')
            result.extend((Path(parent)/name).relative_to(root).as_posix() for name in files)
            directories.extend((Path(parent)/name).relative_to(root).as_posix() for name in dirs)
        require(len(result)==len({x.casefold() for x in result}),'No case-aliased inventory entries')
        require(len(directories)==len({x.casefold() for x in directories}),'No case-aliased directories')
        return sorted(result),sorted(directories)

    def _path_set(self,item):
        require(type(item) is dict and set(item)=={'root','paths'} and type(item['paths']) is list,
            'Exact directory-set obligation')
        expected=item['paths'];require(expected==sorted(set(expected)),'Canonical unique expected path set')
        _path_parts(item['root'])
        for path in expected:_path_parts(path)
        require(len(expected)==len({p.casefold() for p in expected}),'No case-aliased expected paths')
        actual,directories=self._inventory(item['root']);require(actual==expected,'Complete path-set mismatch: '+item['root'])
        implied=sorted({'/'.join(path.split('/')[:i]) for path in expected for i in range(1,len(path.split('/')))})
        require(directories==implied,'No unbound empty or extra evidence directory')
        old=self._sets.setdefault(item['root'],deepcopy(item));require(old==item,'Conflicting directory obligations')

    def _absence(self,name):
        path=safe_path(self.root,name,existing=False)
        require(not path.exists(),'Required absence changed: '+name);self._absent.add(name)

    def verify_closure(self,inputs,path_sets,absences):
        self._active();names=[descriptor(x)['path'] for x in inputs]
        require(len(names)==len(set(names)) and len(names)==len({n.casefold() for n in names}),
            'Exclusive complete closure paths')
        for item in path_sets:self._path_set(item)
        for name in absences:self._absence(name)
        for item in inputs:self.verify_artifact(item)
        for item in path_sets:self._path_set(item)
        for name in absences:self._absence(name)
        body=dict(status='passed_fresh_content',epoch_id=self.epoch_id,inputs_digest=digest(inputs),
            path_sets_digest=digest(path_sets),absences_digest=digest(absences),files=len(inputs),
            bytes=sum(x['bytes'] for x in inputs))
        seal=hmac.new(self._key,canonical(body),hashlib.sha256).hexdigest();body['epoch_seal']=seal
        self._receipts[seal]=deepcopy(body);return body

    def assert_receipt(self,receipt,inputs,path_sets,absences):
        self._active();seal=receipt.get('epoch_seal')
        require(seal in self._receipts and canonical(self._receipts[seal])==canonical(receipt) and receipt['epoch_id']==self.epoch_id,
            'Receipt must originate in this live content epoch')
        require(receipt['inputs_digest']==digest(inputs) and receipt['path_sets_digest']==digest(path_sets) and
            receipt['absences_digest']==digest(absences),'Receipt covers the exact phase closure')
        return True

    def finish(self):
        self._active()
        for name,(item,identity) in self._files.items():self._stable(self._path(item),identity)
        for item in list(self._sets.values()):self._path_set(item)
        for name in list(self._absent):self._absence(name)
        self._finished=True
        return dict(status='passed',epoch_id=self.epoch_id,files_hashed=self.files_hashed,
            physical_bytes_hashed=self.bytes_hashed,physical_bytes_read=self.bytes_read,cache_hits=self.cache_hits,
            file_identity_and_metadata_stable=True,exact_path_sets=True,required_absences_retained=True)

class EvidenceClosure:
    """Explicit dependency inventory; producer code must include implicit reads."""
    def __init__(self):self.artifacts={};self.path_sets={};self.absences=set()
    def observe_artifact(self,item):
        descriptor(item);require(self.artifacts.setdefault(item['path'],deepcopy(item))==item,'Conflicting evidence descriptor')
    def observe_path_set(self,root,paths):
        item=dict(root=root,paths=sorted(paths));require(self.path_sets.setdefault(root,item)==item,'Conflicting evidence inventory')
    def observe_absence(self,path):self.absences.add(path)
    def result(self):
        return dict(artifacts=sorted(self.artifacts.values(),key=lambda x:x['path']),
            path_sets=sorted(self.path_sets.values(),key=lambda x:x['root']),absences=sorted(self.absences))
