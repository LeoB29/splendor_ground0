"""Derived qualified pause service; explicit r0 capture and immutable full responses.

Process custody, bounded receive/send, complete-response clocks and actual exits
retain the original implementation. Every changed block is source-mapped.
"""
import multiprocessing as mp
from pathlib import Path
import json,time,traceback,psutil,queue,threading,ctypes,math
from .common import canonical,digest,save
from . import common as c
from tools.splendorust_collection4096_resume_20261118_v2 import ownership as ownership

def identity(pid=None):
    p=psutil.Process(pid);return dict(pid=p.pid,created=p.create_time())
def absent(item):
    try:return psutil.Process(item['pid']).create_time()!=item['created']
    except psutil.NoSuchProcess:return True

class DeadlineExceeded(TimeoutError):
    def __init__(self,receipt,cleanup):
        super().__init__('Proved complete-response deadline; no retry')
        self.receipt=receipt;self.cleanup=cleanup

class OriginalCutoffReached(TimeoutError):
    """An original study cutoff is not an exhausted full move allowance."""


class JobKernel(ownership.Kernel):
    def accounting(self,handle):
        class Accounting(ctypes.Structure):
            _fields_=[('user',ctypes.c_longlong),('kernel',ctypes.c_longlong),
                ('period_user',ctypes.c_longlong),('period_kernel',ctypes.c_longlong),
                ('page_faults',self.w.DWORD),('total',self.w.DWORD),
                ('active',self.w.DWORD),('terminated',self.w.DWORD)]
        value=Accounting();length=self.w.DWORD()
        if not self.api.QueryInformationJobObject(handle,1,ctypes.byref(value),ctypes.sizeof(value),ctypes.byref(length)):
            raise ctypes.WinError(ctypes.get_last_error())
        return dict(total=int(value.total),active=int(value.active),terminated=int(value.terminated))

    def exit_code(self,handle):
        value=self.w.DWORD();fn=self.api.GetExitCodeProcess
        fn.argtypes=[self.w.HANDLE,ctypes.POINTER(self.w.DWORD)];fn.restype=self.w.BOOL
        if not fn(handle,ctypes.byref(value)):raise ctypes.WinError(ctypes.get_last_error())
        return int(value.value)

    def terminate_job(self,handle):
        fn=self.api.TerminateJobObject;fn.argtypes=[self.w.HANDLE,self.w.UINT];fn.restype=self.w.BOOL
        if not fn(handle,125):raise ctypes.WinError(ctypes.get_last_error())


class JobCustody:
    """Retain exact handles for all witnessed members, including helpers.

    Total-process accounting detects a vanished member never witnessed. That
    fails verification rather than claiming an incomplete ownership inventory.
    """
    def __init__(self,job,*,api=None,process_factory=psutil.Process):
        self.job=job;self.api=JobKernel() if api is None else api
        self.process_factory=process_factory;self.retained={};self.observe()

    def observe(self):
        handle=ownership.handle_value(self.job.handle)
        for pid in self.api.members(handle):
            process_handle=self.api.open(pid)
            if process_handle is None:continue
            keep=False
            try:
                if not self.api.belongs(process_handle,handle) or not self.api.alive(process_handle):continue
                if self.api.pid(process_handle)!=pid:raise ValueError('Exact Job handle PID changed')
                ticks=self.api.creation(process_handle)
                try:created=self.process_factory(pid).create_time()
                except psutil.NoSuchProcess:continue
                ownership.corroborate_birth(created,ticks)
                if not self.api.belongs(process_handle,handle) or not self.api.alive(process_handle):continue
                key=(pid,created)
                if key not in self.retained:
                    ident=dict(pid=pid,created=created)
                    proof=dict(identity=ident,method=ownership.METHOD,creation_filetime=ticks,
                        retained_job_handle=handle,kernel_membership=True,live_handle_checked=True)
                    self.retained[key]=dict(handle=process_handle,identity=ident,proof=proof);keep=True
            finally:
                if not keep:self.api.close(process_handle)

    def verify_declared(self,identities):
        self.observe()
        if not {(x['pid'],x['created']) for x in identities}.issubset(self.retained):
            raise ValueError('Every declared service/native belongs to this retained Job')

    def empty_proof(self,*,forced,timeout=5):
        end=time.monotonic()+timeout;handle=ownership.handle_value(self.job.handle)
        while True:
            self.observe();members=self.api.members(handle);counts=self.api.accounting(handle)
            if not members and counts['active']==0:break
            if time.monotonic()>=end:raise RuntimeError('Service Job still owns live members; no clean closure claimed')
            time.sleep(.01)
        if counts['total']!=len(self.retained):
            raise RuntimeError('Job process accounting includes an untracked member; complete custody cannot be claimed')
        rows=[self.retained[key] for key in sorted(self.retained)]
        if any(self.api.alive(row['handle']) for row in rows):raise RuntimeError('Exact retained member has not actually exited')
        codes=[self.api.exit_code(row['handle']) for row in rows]
        if not forced and any(code!=0 for code in codes):raise RuntimeError('Nonzero actual Job-member exit is not clean cleanup')
        return dict(status='retired' if forced else 'passed',actual_exit_confirmed=True,all_identities_absent=True,
            identities=[row['identity'] for row in rows],exit_codes=codes,cleanup_errors=[],
            ownership_method=ownership.METHOD,job_membership_observations=[row['proof'] for row in rows],
            observed_owned_identities=[row['identity'] for row in rows],actual_job_empty=True,
            job_accounting=counts,all_job_members_accounted=True,forced_retirement=forced,
            clean_exit_claimed=not forced)

    def terminate(self):
        self.observe();self.api.terminate_job(ownership.handle_value(self.job.handle))

    def close(self):
        for row in self.retained.values():self.api.close(row['handle'])
        self.retained.clear()


def serve(conn,folder,backend,options,deadlines):
    # No model/native starts until parent has retained OS ownership of this service.
    adapter=None;folder=Path(folder);native=[]
    try:
        startup=json.loads(conn.recv_bytes())
        c.require(startup==startup_request(identity(),backend,options,deadlines),
            'Exact source-bound parent startup request before native initialization')
        if time.time()>=min(deadlines.values()):raise OriginalCutoffReached('Original cutoff before service initialization')
        from tools.future_training_rules_20261021 import verify_runtime_sources,decode_training_snapshot
        from tools.external_strength_screen_20261018 import rules
        source_receipt=verify_runtime_sources()
        save(folder/'runtime_sources.json',dict(identity=identity(),sources=source_receipt))
        from tools.splendorust_live4096_resume3_20261123 import topology
        topology.verify_startup(options['topology'],options['placement'])
        psutil.Process().cpu_affinity([options['cpu']])
        c.verify(options['worker_inputs'])
        if backend in ('r0_capture','r0_reference'):
            if time.time()>=min(deadlines.values()):raise OriginalCutoffReached('Original cutoff before Torch/native initialization')
            from .adapters import initialize,initialize_reference
            def native_ready(pid):
                announce_startup_native(conn,startup,pid)
            adapter=(initialize if backend=='r0_capture' else initialize_reference)(options['teacher'],folder,native_ready=native_ready)
            native=[identity(adapter.proc.pid)]
        elif backend!='legal_fixture':raise ValueError('Unqualified backend')
        conn.send_bytes(canonical(dict(status='ready',identity=identity(),native=native,backend=backend)).encode())
        while True:
            request=json.loads(conn.recv_bytes())
            if request['operation']=='close':break
            if request['operation']!='decision':raise ValueError('Unknown operation')
            if time.monotonic()>=request['deadline_monotonic'] or time.time()>=deadlines['model_deadline_utc']:
                raise OriginalCutoffReached('Expired request cannot execute a model')
            before=request['state'];state=decode_training_snapshot(before)
            legal=rules.CorrectedEnv().legal_actions(state)
            if state.terminal or not legal:raise ValueError('No decision from terminal/invalid state')
            # Explicit test synchronization holds an actual outstanding request.
            hold=options.get('hold_first_request_until') if request['sequence']==0 else None
            if hold:
                save(folder/'held_request.json',dict(token_id=request['token_id'],time=time.time()))
                while not Path(hold).exists():
                    if time.perf_counter()>=request['deadline_monotonic']:raise TimeoutError('Held fixture deadline')
                    time.sleep(.005)
            if options.get('crash'):raise RuntimeError('Injected service crash')
            if options.get('delay_seconds'):time.sleep(options['delay_seconds'])
            if adapter is None:
                action=legal[0];trace=dict(backend='deterministic_legal_fixture')
            else:
                adapter.request_deadline=request['internal_deadline_monotonic']
                if backend=='r0_capture':adapter.request_token=request['token_id'];adapter.last_journal=[]
                try:
                    action,trace=adapter.choose(rules.observation_payload(state),diagnostic_capture=True)
                    if time.monotonic()>=request['internal_deadline_monotonic']:
                        raise TimeoutError('VARIABILITY_INTERNAL_DEADLINE: complete result exceeded original allowance')
                except TimeoutError as error:
                    if not str(error).startswith('VARIABILITY_INTERNAL_DEADLINE:'):raise
                    conn.send_bytes(canonical(dict(status='internal_deadline',token_id=request['token_id'],
                        marker='VARIABILITY_INTERNAL_DEADLINE',detail=str(error),
                        observed_monotonic=time.monotonic(),observed_utc=time.time())).encode())
                    continue
            if action not in legal:raise ValueError('Action outside corrected legal list')
            result=dict(action=rules.serialize_action(action),diagnostics=trace,
                training_capture=getattr(adapter,'last_training_capture',None),teacher=options.get('teacher'),
                before_sha256=digest(before),
                legal_sha256=digest([rules.serialize_action(a) for a in legal]))
            if backend=='r0_reference':result['research']=adapter.last_research_phases
            if backend=='r0_capture':
                save(folder/'inference'/f"{request['sequence']:08d}.json",dict(token_id=request['token_id'],
                    request=request,callbacks=adapter.last_journal,all_callbacks_complete=True))
            save(folder/'forensic'/f"{request['sequence']:08d}.json",dict(event='complete_result_before_worker_send',token_id=request['token_id'],request=request,result=result,
                placement=dict(service=identity(),service_cpus=psutil.Process().cpu_affinity(),
                    native=[dict(identity=item,cpus=psutil.Process(item['pid']).cpu_affinity()) for item in native])))
            packet=canonical(dict(status='ok',token_id=request['token_id'],result=result)).encode()
            if time.monotonic()>=request['internal_deadline_monotonic']:
                conn.send_bytes(canonical(dict(status='internal_deadline',token_id=request['token_id'],
                    marker='VARIABILITY_INTERNAL_DEADLINE',detail='VARIABILITY_INTERNAL_DEADLINE: complete capture serialization exceeded original allowance',
                    observed_monotonic=time.monotonic(),observed_utc=time.time())).encode())
                continue
            conn.send_bytes(packet)
        native_exits=[]
        if adapter is not None:
            from tools.splendorust_selfplay_pilot_resume2_20261103 import training as architecture
            final_weights=architecture.state_digest(adapter.model)
            c.require(final_weights==c.WEIGHTS and not adapter.model.training and
                all(not part.training for part in adapter.model.modules()), 'Final exact teacher weights and eval mode unchanged')
            save(folder/'runtime_final.json',dict(status='passed',model_id=c.TEACHER,weights_sha256=final_weights,
                all_modules_eval=True,optimizer_created=False,model_updates=0))
            # EOF shutdown is exercised in qualification; forceful retirement is not a clean pause.
            adapter.proc.stdin.close();code=adapter.proc.wait(timeout=10)
            if code!=0:raise RuntimeError('Native did not exit cleanly')
            native_exits.append(dict(identity=native[0],exit_code=code))
        conn.send_bytes(canonical(dict(status='closed',native_exits=native_exits)).encode())
    except BaseException:
        save(folder/'failure.json',dict(error=traceback.format_exc(),identity=identity(),
            partial_inference_callbacks=[] if adapter is None else getattr(adapter,'last_journal',[])))
        raise
    finally:
        if adapter is not None:adapter.close()
        conn.close()

def startup_request(service_identity,backend,options,deadlines):
    return dict(operation='initialize',identity=service_identity,backend=backend,
        options_sha256=digest(options),deadlines=deadlines)


def native_acknowledgement(announcement):
    c.require(set(announcement)=={'status','identity','native','backend','startup_sha256'} and announcement['status']=='native_started' and
        type(announcement['native']) is list and len(announcement['native'])==1,
        'One exact initialized native startup announcement')
    return dict(operation='native_retained',identity=announcement['identity'],native=announcement['native'],
        backend=announcement['backend'],startup_sha256=announcement['startup_sha256'])


def announce_startup_native(conn,startup,pid):
    announced=dict(status='native_started',identity=identity(),native=[identity(pid)],
        backend=startup['backend'],startup_sha256=digest(startup))
    conn.send_bytes(canonical(announced).encode())
    acknowledgement=json.loads(conn.recv_bytes())
    c.require(acknowledgement==native_acknowledgement(announced),
        'Exact retained native startup acknowledgement before graph qualification')
    return announced


def retain_startup_native(announcement,startup,custody,folder):
    acknowledgement=native_acknowledgement(announcement)
    c.require(announcement['identity']==startup['identity'] and announcement['backend']==startup['backend'] and
        announcement['startup_sha256']==digest(startup), 'Exact service/backend/request in native startup handshake')
    custody.verify_declared([startup['identity'],*announcement['native']])
    save(folder/'native_owned.json',dict(announcement=announcement,acknowledgement=acknowledgement,
        job_membership_observations=[row['proof'] for row in custody.retained.values()],
        native_initialization_may_continue=True))
    return acknowledgement


def preserve_startup_failure(service,primary):
    """Retain both failures without replacing the original startup exception."""
    cleanup=None
    try:service.abort()
    except BaseException:cleanup=traceback.format_exc()
    failure=service.folder/'failure.json'
    return save(service.folder/'startup_failure.json',dict(primary_error=primary,cleanup_error=cleanup,
        service_failure=c.artifact(failure) if failure.exists() else None,
        startup=getattr(service,'startup',None),status='failed',clean_startup_claimed=False))


def validate_startup_ready(ready,startup,announced):
    c.require(ready['status']=='ready' and ready['identity']==startup['identity'] and
        ready['backend']==startup['backend'], 'Exact service readiness')
    if startup['backend'] in ('r0_capture','r0_reference'):
        c.require(announced is not None and ready['native']==announced['native'],
            'Every model native was retained before graph/runtime qualification')


class Service:
    def __init__(self,folder,backend='r0_capture',options=None,*,model_deadline_utc,total_deadline_utc):
        from tools.local_player_qualification_128.clock import _WindowsJob
        self.model_deadline_utc=model_deadline_utc;self.total_deadline_utc=total_deadline_utc
        if not all(type(x) in (int,float) and math.isfinite(x) for x in (model_deadline_utc,total_deadline_utc)) or not time.time()<model_deadline_utc<=total_deadline_utc:
            raise OriginalCutoffReached('Original cutoffs forbid starting a service')
        self.folder=c.safe_path(folder,output=True);self.folder.mkdir(parents=True,exist_ok=False)
        self.conn,child=mp.get_context('spawn').Pipe();self.proc=mp.get_context('spawn').Process(
            target=serve,args=(child,str(folder),backend,options or {},dict(model_deadline_utc=model_deadline_utc,total_deadline_utc=total_deadline_utc)))
        from tools.splendorust_live4096_resume3_20261123.topology import service_launch_affinity
        with service_launch_affinity(options['placement']['original_allowed'],psutil.Process().cpu_affinity(),[options['cpu']]):
            self.proc.start()
        child.close()
        self.identity=identity(self.proc.pid);self.job=None;self.custody=None;self.sequence=0;self.closed=False
        self.messages=queue.Queue();self.ready=None
        try:
            self.job=_WindowsJob(self.proc.pid)
            self.custody=JobCustody(self.job)
            self.reader=threading.Thread(target=self._read_complete,daemon=True);self.reader.start()
            remaining=min(90,model_deadline_utc-time.time(),total_deadline_utc-time.time())
            if remaining<=0:raise OriginalCutoffReached('Original cutoff before initialization release')
            startup_deadline=time.monotonic()+remaining;announced=None
            self.startup=startup_request(self.identity,backend,options or {},
                dict(model_deadline_utc=model_deadline_utc,total_deadline_utc=total_deadline_utc))
            self.conn.send_bytes(canonical(self.startup).encode())
            raw,_,_=self._receive(remaining);self.ready=json.loads(raw)
            if self.ready.get('status')=='native_started':
                announced=self.ready
                acknowledgement=retain_startup_native(announced,self.startup,self.custody,self.folder)
                self.conn.send_bytes(canonical(acknowledgement).encode())
                remaining=startup_deadline-time.monotonic()
                if remaining<=0:raise TimeoutError('Original initialization deadline expired during native retention')
                raw,_,_=self._receive(remaining);self.ready=json.loads(raw)
            if time.time()>=min(model_deadline_utc,total_deadline_utc):raise OriginalCutoffReached('Initialization exceeded original cutoff')
            validate_startup_ready(self.ready,self.startup,announced)
            self.custody.verify_declared([self.identity,*self.ready['native']])
            save(self.folder/'ready.json',self.ready)
        except BaseException:
            preserve_startup_failure(self,traceback.format_exc())
            raise
    def _read_complete(self):
        try:
            while True:
                raw=self.conn.recv_bytes(32*1024*1024)
                self.messages.put((raw,time.monotonic(),time.time()))
        except BaseException as error:self.messages.put((error,time.monotonic(),time.time()))
    def _receive(self,timeout):
        raw,mono,utc=self.messages.get(timeout=max(0,timeout))
        if isinstance(raw,BaseException):raise RuntimeError('Incomplete service response') from raw
        return raw,mono,utc
    def _deadline(self,token,late_packet=None,late_source=None,*,kind='external_deadline'):
        mono,utc=time.monotonic(),time.time()
        if kind not in ('external_deadline','internal_deadline'):raise ValueError('Unknown deadline classification')
        seconds=token['decision_seconds'] if kind=='external_deadline' else token['internal_seconds']
        full=(token['deadline_monotonic']>=token['dispatch_monotonic']+seconds
            and token['deadline_utc']>=token['dispatch_utc']+seconds
            and mono>=token['dispatch_monotonic']+seconds and utc>=token['dispatch_utc']+seconds)
        if not full:
            save(self.folder/'original_cutoff.json',dict(token=token,observed_monotonic=mono,observed_utc=utc,
                kind='original_cutoff_or_incomplete_move_allowance',late_packet=late_packet,late_source=late_source,
                genuine_deadline_forfeit=False,no_retry=True))
            self.abort()
            raise OriginalCutoffReached('An original/global or incomplete clock is not a full move timeout loss')
        if kind=='internal_deadline':
            if late_packet is None or late_source is None or late_packet.get('status')!='internal_deadline' or late_packet.get('marker')!='VARIABILITY_INTERNAL_DEADLINE' or late_packet.get('token_id')!=token['token_id']:
                raise ValueError('Internal deadline requires its complete exact native marker packet')
            if not (token['dispatch_monotonic']+seconds<=late_packet['observed_monotonic']<=mono and
                    token['dispatch_utc']+seconds<=late_packet['observed_utc']<=utc):
                raise ValueError('Internal marker did not actually consume its original allowance')
        source=save(self.folder/('deadline.json' if kind=='external_deadline' else 'internal_deadline.json'),dict(token=token,observed_monotonic=mono,observed_utc=utc,
            kind=kind,late_packet=late_packet,late_source=late_source,no_retry=True))
        cleanup=self.abort(expected_deadline=True)
        cleanup.update(status='passed_expected_deadline_retirement',deadline_token_id=token['token_id'],clean_exit_claimed=False)
        receipt=dict(token_id=token['token_id'],kind=kind,status='timeout',accepted=False,
            deadline_proved=True,observed_utc=utc,observed_monotonic=mono,source=source)
        cleanup['deadline_receipt_sha256']=digest(receipt)
        save(self.folder/'actual_exit.json',cleanup)
        raise DeadlineExceeded(receipt,cleanup)
    def call(self,token,state,internal_seconds=119):
        self.custody.observe()
        request=dict(operation='decision',sequence=self.sequence,token_id=token['token_id'],state=state,
            deadline_monotonic=token['deadline_monotonic'],
            internal_deadline_monotonic=min(token['deadline_monotonic'],token['dispatch_monotonic']+internal_seconds))
        self.sequence+=1
        remaining=min(token['deadline_monotonic']-time.monotonic(),token['deadline_utc']-time.time())
        if remaining<=0:self._deadline(token)
        encoded=canonical(request).encode()
        def send_request():
            try:
                if time.monotonic()>=token['deadline_monotonic'] or time.time()>=token['deadline_utc']:return
                self.conn.send_bytes(encoded)
            except BaseException as error:self.messages.put((error,time.monotonic(),time.time()))
        self.sender=threading.Thread(target=send_request,daemon=True);self.sender.start()
        remaining=min(token['deadline_monotonic']-time.monotonic(),token['deadline_utc']-time.time())
        try:raw,received,utc=self._receive(remaining)
        except queue.Empty:self._deadline(token)
        packet=json.loads(raw)
        item=save(self.folder/'responses'/f'{self.sequence:08d}.json',dict(packet=packet,received_monotonic=received,received_utc=utc))
        if received>token['deadline_monotonic'] or utc>token['deadline_utc']:self._deadline(token,late_packet=packet,late_source=item)
        if packet.get('status')=='internal_deadline':self._deadline(token,late_packet=packet,late_source=item,kind='internal_deadline')
        if packet['status']!='ok' or packet['token_id']!=token['token_id']:raise ValueError('Invalid response')
        self.custody.observe()
        return packet['result'],dict(token_id=token['token_id'],status='ok',accepted=True,received_utc=utc,
            received_monotonic=received,response_sha256=digest(packet['result']),source=item)
    def close(self):
        if self.closed:raise ValueError('Service closed twice')
        self.custody.observe()
        remaining=min(15,self.total_deadline_utc-time.time())
        if remaining<=0:self.abort();raise OriginalCutoffReached('Original total cutoff before cleanup')
        self.conn.send_bytes(canonical(dict(operation='close')).encode())
        raw,_,_=self._receive(remaining);result=json.loads(raw);self.proc.join(min(15,max(0,self.total_deadline_utc-time.time())))
        if self.proc.is_alive() or self.proc.exitcode!=0 or result['status']!='closed':self.abort();raise ValueError('Service actual exit')
        expected=[self.identity,*self.ready['native']]
        if not all(absent(x) for x in expected):self.abort();raise ValueError('Service descendant remains')
        proof=self.custody.empty_proof(forced=False,timeout=min(5,max(0,self.total_deadline_utc-time.time())))
        self.job.close();self.conn.close();self.closed=True;self.custody.close()
        save(self.folder/'actual_exit.json',proof);return proof
    def abort(self,expected_deadline=False):
        if self.closed:return
        proof=None;error=None
        try:
            if self.job is not None and self.custody is not None:
                # Keep the Job handle open: enumerate, terminate the entire Job,
                # then prove emptiness and collect every retained actual exit.
                self.custody.terminate()
                proof=self.custody.empty_proof(forced=True,timeout=10)
            elif self.job is not None:self.job.close()
            elif self.proc.is_alive():self.proc.terminate()
        except BaseException as caught:error=caught
        finally:
            if self.job is not None:self.job.close()
            self.proc.join(10);self.conn.close();self.closed=True
            if self.custody is not None:self.custody.close()
            for name in ('sender','reader'):
                thread=getattr(self,name,None)
                if thread is not None:thread.join(.25)
        if self.proc.is_alive():raise RuntimeError('Exact service failed to exit')
        if error is not None:raise error
        if expected_deadline:
            if proof is None:raise RuntimeError('No full retained Job evidence for expected deadline cleanup')
            return proof
