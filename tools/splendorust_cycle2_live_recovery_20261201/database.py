"""Future-only cooperative pause coordinator; no player or process control.

Clock-domain recovery copy (1 Dec 2026): every move clock (dispatch, deadline, receipt,
forfeit observation, pause snapshot) uses time.perf_counter, the trusted receipt clock.

SQLite IMMEDIATE transactions linearize pause against dispatch and game leases.
Callers own corrected-rule validation, durable raw evidence and actual service
exit checks. This module binds those receipts, never retries a decision, and
cannot resume the existing frozen experiment.
"""
from contextlib import contextmanager
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import time
import uuid

SCHEMA='cooperative_pause_coordinator_perf_counter_v1'
# 90 s rides out every disk stall seen so far (17-46 s) while keeping a stalled move well inside its
# 120 s decision allowance; a longer stall still stops the run fail-closed instead of forfeiting a game.
BUSY_SECONDS = 90


def _connect(path):
    # sqlite3 installs the busy handler on open, before even the WAL/FULL pragmas.
    return sqlite3.connect(path, isolation_level=None, timeout=BUSY_SECONDS)


def require(value,message):
    if not value:raise ValueError('COOPERATIVE_PAUSE: '+message)


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False,ensure_ascii=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def _number(value):
    return type(value) in (int,float) and math.isfinite(value)


def _sha(value):
    return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)


def _artifact(value):
    require(isinstance(value,dict) and set(value)=={'path','bytes','sha256'} and
        isinstance(value['path'],str) and value['path'] and type(value['bytes']) is int and
        value['bytes']>=0 and _sha(value['sha256']),'Exact durable evidence descriptor')


def _key(lane):
    require(type(lane) is int and lane>=0 or isinstance(lane,str) and lane.isdigit() and str(int(lane))==lane,
        'Canonical nonnegative lane identity')
    return str(lane)


def boot_id():
    """Stable across processes; a changed boot cannot inherit an active clock."""
    if os.name=='nt':
        buffer=ctypes.create_string_buffer(64);length=ctypes.c_ulong()
        fn=ctypes.WinDLL('ntdll').NtQuerySystemInformation
        fn.argtypes=[ctypes.c_ulong,ctypes.c_void_p,ctypes.c_ulong,ctypes.POINTER(ctypes.c_ulong)]
        fn.restype=ctypes.c_long
        require(fn(90,buffer,len(buffer),ctypes.byref(length))>=0,'Read kernel boot identity')
        return 'windows:'+buffer.raw[:16].hex()
    path=Path('/proc/sys/kernel/random/boot_id')
    require(path.is_file(),'A stable kernel boot identifier is required')
    return 'linux:'+path.read_text().strip()


def clock():
    mono=time.perf_counter();utc=time.time()
    return dict(utc=utc,monotonic=mono,monotonic_ns=time.perf_counter_ns(),boot_id=boot_id())


class Coordinator:
    def __init__(self,path):
        self.path=Path(path).resolve()
        require(self.path.is_file(),'Existing separate coordinator database')
        with self._db() as db:require(self._meta(db)['schema']==SCHEMA,'Exact coordinator schema')

    @classmethod
    def create(cls,path,*,lanes,model_deadline_utc,total_deadline_utc,
               decision_seconds=120,internal_seconds=119,provenance):
        require(isinstance(lanes,dict) and lanes and isinstance(provenance,dict) and provenance,
            'Declared lanes and immutable study provenance')
        now=clock()
        require(all(_number(x) for x in (model_deadline_utc,total_deadline_utc,decision_seconds,internal_seconds))
            and now['utc']<model_deadline_utc<=total_deadline_utc and 0<internal_seconds<=decision_seconds,
            'Original finite future cutoffs and unchanged move allowances')
        path=Path(path).resolve();path.parent.mkdir(parents=True,exist_ok=True)
        fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
        db=_connect(path)
        try:
            db.execute('PRAGMA journal_mode=WAL');db.execute('PRAGMA synchronous=FULL')
            db.executescript('''CREATE TABLE meta(id INTEGER PRIMARY KEY CHECK(id=1),body TEXT NOT NULL);
                CREATE TABLE lanes(lane TEXT PRIMARY KEY,body TEXT NOT NULL);
                CREATE TABLE leases(game_id TEXT PRIMARY KEY,lane TEXT NOT NULL,epoch INTEGER NOT NULL,body TEXT NOT NULL);
                CREATE TABLE decisions(token TEXT PRIMARY KEY,lane TEXT NOT NULL,game_id TEXT NOT NULL,
                    ply INTEGER NOT NULL,epoch INTEGER NOT NULL,status TEXT NOT NULL,body TEXT NOT NULL,
                    UNIQUE(game_id,ply));
                CREATE TABLE checkpoints(checkpoint_id TEXT PRIMARY KEY,epoch INTEGER NOT NULL,
                    status TEXT NOT NULL,body TEXT NOT NULL);
                CREATE TABLE handoffs(handoff_id TEXT PRIMARY KEY,checkpoint_id TEXT UNIQUE NOT NULL,body TEXT NOT NULL);
                CREATE TABLE semantic_seals(epoch INTEGER PRIMARY KEY,checkpoint_id TEXT UNIQUE NOT NULL,body TEXT NOT NULL);
                CREATE TABLE events(seq INTEGER PRIMARY KEY AUTOINCREMENT,body TEXT NOT NULL,sha256 TEXT NOT NULL);''')
            db.execute('BEGIN IMMEDIATE')
            meta=dict(schema=SCHEMA,phase='RUNNING',epoch=0,created=now,clock_domain=now['boot_id'],
                model_deadline_utc=model_deadline_utc,total_deadline_utc=total_deadline_utc,
                model_deadline_monotonic=now['monotonic']+model_deadline_utc-now['utc'],
                total_deadline_monotonic=now['monotonic']+total_deadline_utc-now['utc'],
                decision_seconds=decision_seconds,internal_seconds=internal_seconds,provenance=provenance,
                provenance_sha256=digest(provenance),pause_request=None,checkpoint_id=None)
            db.execute('INSERT INTO meta VALUES(1,?)',(canonical(meta),))
            for lane,initial in lanes.items():
                key=_key(lane);require(isinstance(initial,dict),'Initial lane record')
                game=initial.get('game_id');ply=initial.get('next_ply',0);state=initial.get('state');lease=initial.get('lease',{})
                require(game is None or isinstance(game,str) and game,'Exact initial game identifier')
                require(type(ply) is int and ply>=0 and isinstance(lease,dict),'Initial durable cursor and lease')
                if game is not None:require(state is not None and lease,'A game needs its full state and bound lease')
                body=dict(lane=int(key),epoch=0,game_id=game,next_ply=ply,state=state,state_sha256=digest(state),
                    lease=lease,terminal=False,status='READY',active_token=None,checkpoint=None,cleanup=None)
                body['head']=digest(dict(initial=body,provenance_sha256=meta['provenance_sha256']))
                db.execute('INSERT INTO lanes VALUES(?,?)',(key,canonical(body)))
                if game is not None:db.execute('INSERT INTO leases VALUES(?,?,?,?)',(game,key,0,canonical(lease)))
            cls._event(db,'created',dict(provenance_sha256=meta['provenance_sha256'],lanes=sorted(map(_key,lanes))))
            db.commit()
        except BaseException:
            if db.in_transaction:db.rollback()
            raise
        finally:db.close()
        return cls(path)

    @contextmanager
    def _db(self,write=False):
        db=_connect(self.path)
        try:
            db.execute('PRAGMA synchronous=FULL')
            db.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
            yield db
            db.commit()
        except BaseException:
            if db.in_transaction:db.rollback()
            raise
        finally:db.close()

    @staticmethod
    def _meta(db):return json.loads(db.execute('SELECT body FROM meta WHERE id=1').fetchone()[0])
    @staticmethod
    def _put_meta(db,value):db.execute('UPDATE meta SET body=? WHERE id=1',(canonical(value),))
    @staticmethod
    def _lane(db,lane):
        row=db.execute('SELECT body FROM lanes WHERE lane=?',(_key(lane),)).fetchone()
        require(row is not None,'Registered lane');return json.loads(row[0])
    @staticmethod
    def _put_lane(db,lane):db.execute('UPDATE lanes SET body=? WHERE lane=?',(canonical(lane),_key(lane['lane'])))
    @staticmethod
    def _decision(db,token):
        row=db.execute('SELECT body FROM decisions WHERE token=?',(token,)).fetchone()
        require(row is not None,'Existing once-only decision token');return json.loads(row[0])
    @staticmethod
    def _put_decision(db,value):
        db.execute('UPDATE decisions SET status=?,body=? WHERE token=?',
            (value['status'],canonical(value),value['token_id']))
    @staticmethod
    def _event(db,kind,data):
        last=db.execute('SELECT seq,sha256 FROM events ORDER BY seq DESC LIMIT 1').fetchone()
        body=dict(sequence=1 if last is None else last[0]+1,previous_sha256=None if last is None else last[1],
            kind=kind,data=data,utc=time.time())
        sha=digest(body);db.execute('INSERT INTO events(body,sha256) VALUES(?,?)',(canonical(body),sha));return sha

    @staticmethod
    def _within(meta,now,model=True):
        prefix='model' if model else 'total'
        return (now['boot_id']==meta['clock_domain'] and now['utc']>=meta['created']['utc']
            and now['utc']<meta[prefix+'_deadline_utc'] and now['monotonic']<meta[prefix+'_deadline_monotonic'])

    def snapshot(self):
        with self._db() as db:
            return dict(meta=self._meta(db),lanes={k:json.loads(v) for k,v in db.execute('SELECT lane,body FROM lanes ORDER BY lane')},
                decisions=[dict(token_id=t,status=s) for t,s in db.execute('SELECT token,status FROM decisions ORDER BY rowid')])

    def lane_snapshot(self,lane):
        with self._db() as db:return self._lane(db,lane)

    def meta_snapshot(self):
        """Constant-size control read; avoid scanning history before each move."""
        with self._db() as db:return self._meta(db)

    def decision_snapshot(self,token_id):
        with self._db() as db:return self._decision(db,token_id)

    def try_dispatch(self,lane,*,epoch,game_id,ply,before_sha256,owner):
        with self._db(True) as db:
            meta=self._meta(db);row=self._lane(db,lane);now=clock()
            if meta['phase']!='RUNNING':return dict(granted=False,phase=meta['phase'],reason='pause_or_block')
            if not self._within(meta,now):return dict(granted=False,phase=meta['phase'],reason='original_deadline_or_clock_domain')
            require(isinstance(owner,dict) and owner,'Actual caller ownership binding')
            require(type(epoch) is int and epoch==meta['epoch']==row['epoch'],'Current single-use execution epoch')
            require(isinstance(game_id,str) and game_id and type(ply) is int and ply>=0 and _sha(before_sha256)
                and row['status']=='READY' and row['active_token'] is None and not row['terminal']
                and row['game_id']==game_id and row['next_ply']==ply and row['state_sha256']==before_sha256,
                'Exact next unexecuted ply, current state and game lease')
            require(db.execute('SELECT 1 FROM decisions WHERE game_id=? AND ply=?',(game_id,ply)).fetchone() is None,
                'A decision token is never recreated or retried')
            token=uuid.uuid4().hex
            value=dict(granted=True,token_id=token,lane=row['lane'],epoch=epoch,game_id=game_id,ply=ply,
                before_sha256=before_sha256,owner=owner,status='ACTIVE',clock_domain=now['boot_id'],move_clock='perf_counter',
                dispatch_utc=now['utc'],dispatch_monotonic=now['monotonic'],dispatch_monotonic_ns=now['monotonic_ns'],
                deadline_utc=min(now['utc']+meta['decision_seconds'],meta['model_deadline_utc']),
                deadline_monotonic=min(now['monotonic']+meta['decision_seconds'],meta['model_deadline_monotonic']),
                model_deadline_utc=meta['model_deadline_utc'],total_deadline_utc=meta['total_deadline_utc'],
                decision_seconds=meta['decision_seconds'],internal_seconds=meta['internal_seconds'],
                provenance_sha256=meta['provenance_sha256'],response=None,transition=None)
            db.execute('INSERT INTO decisions VALUES(?,?,?,?,?,?,?)',
                (token,_key(lane),game_id,ply,epoch,'ACTIVE',canonical(value)))
            row.update(status='ACTIVE',active_token=token);self._put_lane(db,row)
            self._event(db,'dispatch',dict(token_id=token,lane=row['lane'],epoch=epoch,game_id=game_id,ply=ply,
                before_sha256=before_sha256,deadline_utc=value['deadline_utc'],deadline_monotonic=value['deadline_monotonic']))
            return value

    def record_response(self,token_id,*,response_sha256,receipt):
        with self._db(True) as db:
            meta=self._meta(db);decision=self._decision(db,token_id);now=clock()
            require(decision['status']=='ACTIVE' and decision['response'] is None,'Response binds a unique active decision')
            require(self._within(meta,now,False) and now['boot_id']==decision['clock_domain'],'Original total clock and dispatch boot domain')
            _artifact(receipt['source'])
            require(_sha(response_sha256) and receipt['response_sha256']==response_sha256
                and receipt['token_id']==token_id and receipt['status']=='ok' and receipt['accepted'] is True,
                'Actual accepted response, exact token and full-result binding')
            require(_number(receipt['received_utc']) and _number(receipt['received_monotonic'])
                and decision['dispatch_utc']<=receipt['received_utc']<=decision['deadline_utc']
                and decision['dispatch_monotonic']<=receipt['received_monotonic']<=decision['deadline_monotonic']
                and receipt['received_utc']<=now['utc'] and receipt['received_monotonic']<=now['monotonic'],
                'Trusted receipt is within the original active-move clock, never a fresh allowance')
            binding=dict(sha256=digest(receipt),receipt=receipt,response_sha256=response_sha256)
            decision.update(status='RESPONDED',response=binding);self._put_decision(db,decision)
            self._event(db,'accepted_response',dict(token_id=token_id,receipt_sha256=binding['sha256']))
            return binding

    def commit_transition(self,token_id,*,receipt_sha256,state,transition,terminal=False):
        with self._db(True) as db:
            meta=self._meta(db);d=self._decision(db,token_id);row=self._lane(db,d['lane'])
            require(self._within(meta,clock(),False),'Original total verification deadline')
            require(d['status']=='RESPONDED' and d['response']['sha256']==receipt_sha256
                and row['active_token']==token_id and row['state_sha256']==d['before_sha256'],
                'Exactly one durable accepted response precedes its transition')
            _artifact(transition['source']);after=digest(state)
            require(type(terminal) is bool and transition['token_id']==token_id
                and transition['before_sha256']==d['before_sha256'] and transition['after_sha256']==after
                and transition['response_sha256']==d['response']['response_sha256']
                and type(transition['next_ply']) is int and transition['next_ply']==d['ply']+1,
                'Exact response-to-transition and next-ply binding')
            d.update(status='COMMITTED',transition=dict(sha256=digest(transition),receipt=transition,terminal=terminal))
            self._put_decision(db,d)
            row.update(state=state,state_sha256=after,next_ply=d['ply']+1,terminal=terminal,status='READY',active_token=None)
            row['head']=digest(dict(previous=row['head'],token_id=token_id,response_sha256=receipt_sha256,transition=d['transition']))
            self._put_lane(db,row);self._event(db,'transition_committed',dict(token_id=token_id,head=row['head'],next_ply=row['next_ply']))
            return row

    def record_forfeit(self,token_id,*,receipt,outcome):
        """A caller-proved true deadline closes the game; it cannot be retried."""
        with self._db(True) as db:
            meta=self._meta(db);d=self._decision(db,token_id);row=self._lane(db,d['lane']);now=clock()
            require(d['status']=='ACTIVE' and row['active_token']==token_id and self._within(meta,now,False),
                'Only an unanswered active decision can have a proved deadline forfeit')
            _artifact(receipt['source'])
            kind=receipt['kind'];require(kind in ('external_deadline','internal_deadline'),'Only declared deadline outcomes, not technical failure')
            allowance=d['decision_seconds'] if kind=='external_deadline' else d['internal_seconds']
            require(receipt['token_id']==token_id and receipt['accepted'] is False and receipt['status']=='timeout'
                and receipt['deadline_proved'] is True and now['boot_id']==d['clock_domain']
                and _number(receipt['observed_utc']) and _number(receipt['observed_monotonic'])
                and d['dispatch_utc']+allowance<=receipt['observed_utc']<=now['utc']
                and d['dispatch_monotonic']+allowance<=receipt['observed_monotonic']<=now['monotonic'],
                'Actual complete unchanged deadline must elapse; early errors are not losses')
            require(isinstance(outcome,dict) and outcome.get('reason')=='timeout_forfeit' and outcome.get('no_retry') is True,
                'Durable terminal forfeit outcome without retry')
            d.update(status='COMMITTED_FORFEIT',transition=dict(receipt=receipt,outcome=outcome,sha256=digest(dict(receipt=receipt,outcome=outcome))))
            self._put_decision(db,d);row.update(next_ply=d['ply']+1,terminal=True,status='READY',active_token=None)
            row['head']=digest(dict(previous=row['head'],token_id=token_id,forfeit=d['transition']))
            self._put_lane(db,row);self._event(db,'deadline_forfeit_committed',dict(token_id=token_id,head=row['head']))
            return row

    def _block(self,token_id,evidence,status):
        with self._db(True) as db:
            d=self._decision(db,token_id);require(d['status'] in ('ACTIVE','RESPONDED'),'Only an unresolved decision may become blocked')
            require(isinstance(evidence,dict) and evidence,'Preserved explicit failure evidence')
            d.update(status=status,failure=evidence);self._put_decision(db,d)
            row=self._lane(db,d['lane']);row['status']='BLOCKED';self._put_lane(db,row)
            meta=self._meta(db);meta.update(phase='BLOCKED',block=dict(token_id=token_id,status=status,evidence=evidence));self._put_meta(db,meta)
            self._event(db,status.lower(),dict(token_id=token_id,evidence=evidence));return meta['block']

    def mark_unknown(self,token_id,evidence):return self._block(token_id,evidence,'UNKNOWN')
    def mark_failed(self,token_id,evidence):return self._block(token_id,evidence,'FAILED')

    def request_pause(self,request_id,reason):
        require(isinstance(request_id,str) and request_id and isinstance(reason,str),'Explicit pause request')
        with self._db(True) as db:
            meta=self._meta(db)
            if meta['phase']=='RUNNING':
                meta.update(phase='DRAINING',pause_request=dict(request_id=request_id,reason=reason,epoch=meta['epoch'],utc=time.time()))
                self._put_meta(db,meta);self._event(db,'pause_requested',meta['pause_request'])
            return dict(phase=meta['phase'],epoch=meta['epoch'],pause_request=meta['pause_request'])

    def checkpoint_lane(self,lane,*,epoch,expected_head,custody):
        with self._db(True) as db:
            meta=self._meta(db);row=self._lane(db,lane)
            require(meta['phase']=='DRAINING' and epoch==meta['epoch']==row['epoch'],'Draining current epoch only')
            require(row['status'] in ('READY','CHECKPOINTED') and row['active_token'] is None and row['head']==expected_head,
                'No pending, failed or unknown move at a lane checkpoint')
            require(isinstance(custody,dict) and custody,'Actual lane custody binding')
            value=dict(epoch=epoch,lane=row['lane'],game_id=row['game_id'],next_ply=row['next_ply'],state=row['state'],
                state_sha256=row['state_sha256'],lease=row['lease'],terminal=row['terminal'],head=row['head'],custody=custody)
            checkpoint=dict(sha256=digest(value),body=value)
            require(row['checkpoint'] is None or row['checkpoint']==checkpoint,'Idempotent checkpoint cannot change its next state')
            if row['checkpoint'] is None:
                row.update(status='CHECKPOINTED',checkpoint=checkpoint);self._put_lane(db,row)
                self._event(db,'lane_checkpoint',dict(lane=row['lane'],checkpoint_sha256=checkpoint['sha256']))
            return checkpoint

    def acknowledge_cleanup(self,lane,*,epoch,checkpoint_sha256,cleanup_receipt):
        """Caller must observe actual exits first; this does not infer or kill them."""
        with self._db(True) as db:
            meta=self._meta(db);row=self._lane(db,lane)
            require(meta['phase']=='DRAINING' and epoch==meta['epoch']==row['epoch'] and row['status']=='CHECKPOINTED'
                and row['checkpoint']['sha256']==checkpoint_sha256,'Cleanup binds the exact drained lane checkpoint')
            r=cleanup_receipt;identities=r['identities'];codes=r['exit_codes']
            require(r['status'] in ('passed','passed_expected_deadline_retirement')
                and r['actual_exit_confirmed'] is True and r['all_identities_absent'] is True
                and r['cleanup_errors']==[] and isinstance(identities,list) and isinstance(codes,list)
                and len(identities)==len(codes) and all(type(x) is int for x in codes),
                'Actual service exit codes and absence acknowledged by owning caller')
            require(all(type(x.get('pid')) is int and x['pid']>0 and _number(x.get('created')) for x in identities)
                and len({(x['pid'],x['created']) for x in identities})==len(identities),'Exact unique service identities')
            require(identities or r.get('no_service_started') is True,'Empty cleanup only for an explicitly unused service')
            if r['status']=='passed':
                require(all(x==0 for x in codes),'Normal cleanup requires successful actual service exits')
            else:
                last=db.execute('SELECT token FROM decisions WHERE lane=? ORDER BY rowid DESC LIMIT 1',(_key(lane),)).fetchone()
                require(identities and row['terminal'] is True and last is not None
                    and r.get('deadline_token_id')==last[0] and r.get('clean_exit_claimed') is False,
                    'Forced deadline retirement belongs only to the latest terminal forfeit, never a clean-exit claim')
                decision=self._decision(db,last[0])
                require(decision['status']=='COMMITTED_FORFEIT' and decision['epoch']==epoch
                    and decision['game_id']==row['game_id']
                    and decision['ply']+1==row['next_ply'] and r.get('deadline_receipt_sha256')==digest(decision['transition']['receipt']),
                    'Actual expected retirement binds the already-proved unchanged deadline receipt')
            value=dict(sha256=digest(r),receipt=r)
            require(row['cleanup'] is None or row['cleanup']==value,'Cleanup acknowledgment cannot be replaced')
            if row['cleanup'] is None:
                row['cleanup']=value;self._put_lane(db,row);self._event(db,'actual_cleanup',dict(lane=row['lane'],sha256=value['sha256']))
            return value

    def finalize_pause(self):
        with self._db(True) as db:
            meta=self._meta(db);require(meta['phase'] in ('DRAINING','PAUSED'),'Failed or unknown state blocks a clean pause')
            if meta['phase']=='PAUSED':return json.loads(db.execute('SELECT body FROM checkpoints WHERE checkpoint_id=?',(meta['checkpoint_id'],)).fetchone()[0])
            lanes=[json.loads(x[0]) for x in db.execute('SELECT body FROM lanes ORDER BY lane')]
            pending=[x['lane'] for x in lanes if x['status']!='CHECKPOINTED' or x['cleanup'] is None]
            if pending:return dict(paused=False,phase='DRAINING',pending_lanes=pending)
            require(db.execute("SELECT COUNT(*) FROM decisions WHERE status NOT IN ('COMMITTED','COMMITTED_FORFEIT')").fetchone()[0]==0,
                'Every dispatched decision has one durable disposition; no queued retry')
            body=dict(schema=SCHEMA,epoch=meta['epoch'],lanes=lanes,pause_request=meta['pause_request'],
                original_model_deadline_utc=meta['model_deadline_utc'],original_total_deadline_utc=meta['total_deadline_utc'],
                decision_seconds=meta['decision_seconds'],internal_seconds=meta['internal_seconds'],
                clock_domain=meta['clock_domain'],model_deadline_monotonic=meta['model_deadline_monotonic'],
                total_deadline_monotonic=meta['total_deadline_monotonic'],created=meta['created'],
                provenance=meta['provenance'],provenance_sha256=meta['provenance_sha256'],paused_clock=clock())
            checkpoint=dict(paused=True,phase='PAUSED',checkpoint_id=uuid.uuid4().hex,checkpoint_sha256=digest(body),body=body)
            db.execute('INSERT INTO checkpoints VALUES(?,?,?,?)',(checkpoint['checkpoint_id'],meta['epoch'],'AVAILABLE',canonical(checkpoint)))
            meta.update(phase='PAUSED',checkpoint_id=checkpoint['checkpoint_id']);self._put_meta(db,meta)
            self._event(db,'paused',dict(checkpoint_id=checkpoint['checkpoint_id'],sha256=checkpoint['checkpoint_sha256']))
            return checkpoint

    def seal_checkpoint(self,checkpoint_id,checkpoint_sha256,anchor):
        """Trust enters here only after the caller verified the semantic capsule.

        The SQLite transaction is the authority for a sealed tip, not the
        auxiliary anchor file. This does not protect against rewriting the
        entire trusted database and its history outside the coordinator API.
        """
        with self._db(True) as db:
            meta=self._meta(db)
            require(meta['phase']=='PAUSED' and meta['checkpoint_id']==checkpoint_id,'Seal only the current clean paused checkpoint')
            saved=db.execute('SELECT status,body FROM checkpoints WHERE checkpoint_id=?',(checkpoint_id,)).fetchone()
            require(saved is not None and saved[0]=='AVAILABLE','Only an unconsumed checkpoint can receive a seal')
            cp=json.loads(saved[1])
            require(cp['checkpoint_sha256']==checkpoint_sha256==digest(cp['body']),'Exact semantic checkpoint commitment')
            require(isinstance(anchor,dict) and type(anchor.get('epoch')) is int and anchor['epoch']==meta['epoch']
                and anchor.get('checkpoint_id')==checkpoint_id and anchor.get('checkpoint_sha256')==checkpoint_sha256
                and _sha(anchor.get('tip_sha256')),'Caller-verified anchor binds this exact checkpoint and epoch')
            _artifact(anchor['capsule'])
            previous=db.execute('SELECT body FROM semantic_seals WHERE epoch=?',(meta['epoch']-1,)).fetchone()
            expected_previous=None if meta['epoch']==0 else json.loads(previous[0])['anchor']['tip_sha256'] if previous is not None else False
            require(expected_previous is not False and anchor.get('previous_sha256')==expected_previous,
                'Semantic capsule extends the preceding authoritative sealed tip, without rollback or omission')
            value=dict(epoch=meta['epoch'],checkpoint_id=checkpoint_id,checkpoint_sha256=checkpoint_sha256,anchor=anchor)
            value['seal_sha256']=digest(value)
            existing=db.execute('SELECT body FROM semantic_seals WHERE epoch=?',(meta['epoch'],)).fetchone()
            if existing is not None:
                require(json.loads(existing[0])==value,'An existing semantic seal is immutable; only exact idempotent repeat')
                return value
            db.execute('INSERT INTO semantic_seals VALUES(?,?,?)',(meta['epoch'],checkpoint_id,canonical(value)))
            self._event(db,'semantic_checkpoint_sealed',dict(epoch=meta['epoch'],checkpoint_id=checkpoint_id,seal_sha256=value['seal_sha256']))
            return value

    def read_checkpoint_seal(self,epoch):
        require(type(epoch) is int and epoch>=0,'Exact checkpoint epoch')
        with self._db() as db:
            saved=db.execute('SELECT body FROM semantic_seals WHERE epoch=?',(epoch,)).fetchone()
            if saved is None:return None
            value=json.loads(saved[0]);body={k:v for k,v in value.items() if k!='seal_sha256'}
            require(value['epoch']==epoch and value['seal_sha256']==digest(body),'Authoritative semantic seal integrity')
            return value

    def read_checkpoint(self,checkpoint_id):
        with self._db() as db:
            saved=db.execute('SELECT body FROM checkpoints WHERE checkpoint_id=?',(checkpoint_id,)).fetchone()
            require(saved is not None,'Known durable checkpoint')
            cp=json.loads(saved[0]);require(cp['checkpoint_id']==checkpoint_id and
                cp['checkpoint_sha256']==digest(cp['body']),'Authoritative checkpoint commitment')
            return cp

    def resume(self,*,checkpoint_id,checkpoint_sha256,handoff_id,requester,model_work=True,seal_sha256=None):
        require(isinstance(handoff_id,str) and handoff_id and isinstance(requester,dict)
            and requester.get('explicit_resume') is True,'Explicit separately authorized resume handoff')
        with self._db(True) as db:
            meta=self._meta(db);now=clock()
            require(meta['phase']=='PAUSED' and meta['checkpoint_id']==checkpoint_id,'Only a fully drained clean checkpoint resumes')
            saved=db.execute('SELECT status,body FROM checkpoints WHERE checkpoint_id=?',(checkpoint_id,)).fetchone()
            require(saved is not None and saved[0]=='AVAILABLE','A checkpoint handoff is single-use')
            cp=json.loads(saved[1]);require(cp['checkpoint_sha256']==checkpoint_sha256==digest(cp['body']),'Exact checkpoint state and provenance')
            body=cp['body']
            require(meta['epoch']==body['epoch'] and meta['pause_request']==body['pause_request'] and
                meta['model_deadline_utc']==body['original_model_deadline_utc'] and
                meta['total_deadline_utc']==body['original_total_deadline_utc'] and
                all(meta[key]==body[key] for key in ('decision_seconds','internal_seconds','clock_domain',
                    'model_deadline_monotonic','total_deadline_monotonic','created','provenance','provenance_sha256'))
                and digest(meta['provenance'])==body['provenance_sha256'],
                'Checkpoint binds unchanged original clocks, move allowances and study provenance')
            if meta['provenance'].get('require_semantic_seal') is True:
                sealed=db.execute('SELECT body FROM semantic_seals WHERE epoch=?',(meta['epoch'],)).fetchone()
                require(sealed is not None,'Qualified semantic seal is mandatory before resume')
                seal=json.loads(sealed[0]);seal_body={k:v for k,v in seal.items() if k!='seal_sha256'}
                require(seal_sha256==seal['seal_sha256']==digest(seal_body)
                    and seal['checkpoint_id']==checkpoint_id and seal['checkpoint_sha256']==checkpoint_sha256
                    and seal['anchor']['checkpoint_id']==checkpoint_id and seal['anchor']['checkpoint_sha256']==checkpoint_sha256,
                    'Resume atomically consumes the exact semantic seal independently verified by its caller')
            require(now['utc']>=cp['body']['paused_clock']['utc'] and now['utc']<(meta['model_deadline_utc'] if model_work else meta['total_deadline_utc']),
                'Pause consumes original remaining UTC allowance; no clock reset')
            same_boot=now['boot_id']==meta['clock_domain']
            for prefix in ('model','total'):
                mapped=now['monotonic']+meta[prefix+'_deadline_utc']-now['utc']
                if same_boot:mapped=min(mapped,meta[prefix+'_deadline_monotonic'])
                meta[prefix+'_deadline_monotonic']=mapped
            require(now['monotonic']<meta[('model' if model_work else 'total')+'_deadline_monotonic'],'Original monotonic allowance cannot be renewed')
            require(db.execute("SELECT COUNT(*) FROM decisions WHERE status NOT IN ('COMMITTED','COMMITTED_FORFEIT')").fetchone()[0]==0,'Unknown or failed decisions block resume')
            require(db.execute('SELECT 1 FROM handoffs WHERE handoff_id=?',(handoff_id,)).fetchone() is None,'Unique consumed handoff identity')
            epoch=meta['epoch']+1
            for saved_lane in cp['body']['lanes']:
                row=self._lane(db,saved_lane['lane']);require(row==saved_lane,'No changed cursor, state, lease or cleanup after checkpoint')
                row.update(epoch=epoch,status='READY',checkpoint=None,cleanup=None);self._put_lane(db,row)
                if row['game_id'] is not None:db.execute('UPDATE leases SET epoch=? WHERE game_id=?',(epoch,row['game_id']))
            result=dict(epoch=epoch,checkpoint_id=checkpoint_id,checkpoint_sha256=checkpoint_sha256,handoff_id=handoff_id,
                requester=requester,original_model_deadline_utc=meta['model_deadline_utc'],original_total_deadline_utc=meta['total_deadline_utc'],
                no_move_retry=True,clock_domain=now['boot_id'],semantic_seal_sha256=seal_sha256)
            db.execute('INSERT INTO handoffs VALUES(?,?,?)',(handoff_id,checkpoint_id,canonical(result)))
            db.execute("UPDATE checkpoints SET status='CONSUMED' WHERE checkpoint_id=?",(checkpoint_id,))
            meta.update(phase='RUNNING',epoch=epoch,clock_domain=now['boot_id'],pause_request=None,checkpoint_id=None);self._put_meta(db,meta)
            self._event(db,'resumed',result);return result

    def claim_game(self,lane,*,epoch,game_id,state,lease):
        with self._db(True) as db:
            meta=self._meta(db);row=self._lane(db,lane)
            if meta['phase']!='RUNNING':return dict(granted=False,phase=meta['phase'],reason='pause_or_block')
            if not self._within(meta,clock()):return dict(granted=False,phase=meta['phase'],reason='original_deadline_or_clock_domain')
            require(type(epoch) is int and epoch==meta['epoch']==row['epoch'] and row['status']=='READY' and row['active_token'] is None
                and (row['game_id'] is None or row['terminal']),'Only an idle current lane may lease a fresh game')
            require(isinstance(game_id,str) and game_id and isinstance(lease,dict) and lease,'Fresh game and exact lease provenance')
            require(db.execute('SELECT 1 FROM leases WHERE game_id=?',(game_id,)).fetchone() is None,'No game lease is reclaimed or replaced')
            db.execute('INSERT INTO leases VALUES(?,?,?,?)',(game_id,_key(lane),epoch,canonical(lease)))
            row.update(game_id=game_id,state=state,state_sha256=digest(state),next_ply=0,lease=lease,terminal=False)
            row['head']=digest(dict(previous=row['head'],game_id=game_id,state_sha256=row['state_sha256'],lease=lease))
            self._put_lane(db,row);self._event(db,'new_game_lease',dict(lane=row['lane'],epoch=epoch,game_id=game_id,head=row['head']))
            return dict(granted=True,lane=row)

    def verify_log(self):
        with self._db() as db:
            previous=None;count=0
            for seq,raw,sha in db.execute('SELECT seq,body,sha256 FROM events ORDER BY seq'):
                body=json.loads(raw);count+=1
                require(seq==count==body['sequence'] and body['previous_sha256']==previous and digest(body)==sha,'Complete coordinator event hash chain')
                previous=sha
            return dict(events=count,head=previous)
