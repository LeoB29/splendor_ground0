"""Original trusted clock; lossless response envelopes and explicit owned lives."""
from copy import deepcopy
from pathlib import Path
import gzip,json,os,sys,time,traceback
import psutil
from . import common as c,control,ownership,compression
from tools.splendorust_live4096_resume3_20261123.topology import service_launch_affinity

# The owner supplies the original permitted mask for every live and fresh replay
# service; reading an already narrowed controller mask would reject its model.
class Services:
 def __init__(self,folder,plan,owner,boundary,role,max_services,*,model_cpu,controller_cpus,original_allowed):
  self.folder=Path(folder);self.plan=plan;self.owner=owner;self.boundary=boundary;self.role=role
  self.plan_path=c.plan_path(owner);self.freeze_sha=c.sha(self.plan_path)
  self.max_services=max_services;self.child=None;self.lives=[];self.active=None
  self.launch_affinity=list(original_allowed)
  self.model_affinity=[model_cpu]
  self.controller_affinity=list(controller_cpus)
  c.require(type(model_cpu) is int and model_cpu in self.launch_affinity and
   self.controller_affinity and set(self.controller_affinity)<=set(self.launch_affinity) and
   not set(self.controller_affinity).intersection(self.model_affinity),'Explicit separate model and controller pins')
  psutil.Process().cpu_affinity(self.controller_affinity)
 def start(self):
  from .ownership import OwnedPersistentWorker as PersistentWorker
  from . import qualification
  self.boundary();c.require(self.child is None,'No duplicate resident model service')
  c.require(len(self.lives)<self.max_services,'Prospective service lifetime bound')
  folder=self.folder/'services'/f'life_{len(self.lives):04d}'
  env=control.environment();env.update(CYCLE2_LIVE_SERVICE_FOLDER=str(folder/'service'),
   CYCLE2_LIVE_FREEZE_SHA256=self.freeze_sha,CYCLE2_LIVE_ROLE=self.role,CYCLE2_LIVE_PLAN_PATH=str(self.plan_path))
  controller=psutil.Process();child=None
  c.require(controller.cpu_affinity()==self.controller_affinity,'Controller remains separated before service construction')
  try:
   # The trusted constructor validates its model CPU against the parent's mask.
   # Restore only the original permitted set during construction, then separate
   # the controller again before graph checks or any playing decision.
   with service_launch_affinity(self.launch_affinity,self.controller_affinity,self.model_affinity,process=controller):
    child=PersistentWorker(c.PACKAGE+'.service',folder/'transport',affinity=self.model_affinity,initialization_timeout=240,
     env=env,max_message_bytes=16*c.MiB,max_log_bytes=8*c.GiB,max_rss_bytes=self.plan.get('limits',{}).get('process_rss',c.MODEL_RSS),
     absolute_deadline=self.owner['limits']['monotonic_deadline'],resource_guard=self.boundary)
  finally:
   try:controller.cpu_affinity(self.controller_affinity)
   except BaseException:
    if child is not None:child.close()
    raise
  self.child=child;self.active=dict(folder=folder,child=child,requests=[],initialization=c.artifact(folder/'transport/initialization.json'))
  self.lives.append(self.active)
  initial=child.initialization['result']
  c.require(initial['identity']==child.identity and initial['role']==self.role and initial['freeze_sha256']==self.freeze_sha,
   'Exact frozen service readiness')
  runtime=c.read(folder/'service/live_adapter_identity.json')
  expected={}
  for name in runtime['native_pids']:
   model,role=name.split(':')
   item=self.plan['control_profiles'][model]['legacy_p3_q16'] if role=='control' else self.plan['research_profiles'][model]['legacy_p3_q16' if role=='reference' else 'legacy_p3_q512']
   doc=c.read(c.resolve(item));expected[name]=c.artifact(c.ROOT/doc['native_binary'])
   c.require(expected[name]['sha256']==doc['native_binary_sha256'],'Exact original native role')
  startup=ownership.inspect_service_tree(child.identity,runtime['native_pids'],expected,self.plan['console_executable'],affinity=self.model_affinity,job=child._job)
  self.active.update(runtime=runtime,expected=expected,startup=startup)
  c.save(folder/'native_startup.json',dict(identity=child.identity,rows=startup,model_affinity=self.model_affinity,
   controller_affinity=self.controller_affinity,runtime=c.artifact(folder/'service/live_adapter_identity.json'),
   job_membership_observations=ownership.kernel.ownership_proofs(child._job)))
  fixtures=c.read(c.resolve(self.plan['graph_parity_plan']))['fixtures']
  result=self.request(dict(operation='graph_parity',fixtures=fixtures),300,start=False)
  c.require(result['clock']['status']=='ok' and result['clock']['result']['passed'],'Fresh exact graph admission')
  qualification.verify_graph_evidence(folder/'service',fixtures,self.plan)
  return folder/'service'
 @property
 def service_folder(self):
  c.require(self.active is not None,'An admitted service is required')
  return self.active['folder']/'service'
 def request(self,payload,timeout=120,*,start=True,admission=None):
  from .adapters import unpack_result
  self.boundary()
  if self.child is None:
   c.require(start,'No nested service initialization');self.start()
  child=self.child;folder=self.active['folder']
  c.require(self.owner['limits']['monotonic_deadline']-time.monotonic()>timeout+1,'Full original request allowance remains')
  request_id=f'request-{child._counter+1:08d}'
  # This durable input/identity receipt precedes the trusted clock's dispatch.
  input_item=c.save_gzip(folder/'inputs'/f'{request_id}.json.gz',dict(payload=payload,request_id=request_id,
   identity=child.identity,freeze_sha256=self.freeze_sha,admission=admission,time=c.now()))
  raw=child.request(payload,timeout,admission=admission)
  raw_path=folder/'transport'/f'{request_id}.json'
  source,archive=(compression.archive(raw_path) if raw['status']=='ok' else (c.artifact(raw_path),None))
  c.require(raw['request_id']==request_id,'Contiguous original request sequence')
  decoded=deepcopy(raw)
  if raw['status']=='ok':decoded['result']=unpack_result(raw['result'])
  item=c.save(folder/'links'/f'{request_id}.json',dict(source=source,input=input_item,
   decoded_sha256=c.digest(decoded),result_sha256=None if decoded['result'] is None else c.digest(decoded['result']),
   identity=child.identity,request_id=request_id,timeout=timeout,archive=archive))
  self.active['requests'].append(item)
  result=dict(clock=decoded,source=source,input=input_item,link=item)
  timeout_path=folder/'service/decision_timeout.json'
  if timeout_path.exists():result['timeout_evidence']=c.artifact(timeout_path)
  if raw['status']!='ok':
   # Closure never retries the request. A subsequent game may get a fresh life.
   self.close(failed_clock=source)
  return result
 def decision(self,observer,pool,*,context):
  return self.request(dict(model_id=context['model_id'],player='search',observer=observer,quota=512,pool=pool,mode='legacy',
   world_seed_label='A',encoding_seed_label='A',telemetry=True),120,admission=context['admission'])
 def close(self,failed_clock=None):
  if self.child is None:return None
  child=self.child;live=self.active;folder=live['folder'];error=None;book=None;code=None
  owned=[dict(pid=r['pid'],created=r['created']) for r in live.get('startup',[])]
  try:
   if failed_clock is None:
    end=ownership.inspect_service_tree(child.identity,live['runtime']['native_pids'],live['expected'],self.plan['console_executable'],affinity=self.model_affinity,job=child._job)
    book=ownership.make_book(child.identity,live['runtime']['native_pids'],live['startup'],end,live['expected'],self.plan['console_executable'],affinity=self.model_affinity)
    child.process.stdin.close();code=child.process.wait(timeout=20)
    exit_receipt=c.read(folder/'service/service_exit.json')
    c.require(code==0 and exit_receipt['status']=='passed' and exit_receipt['error'] is None,'Clean service exit0')
   else:code=child.process.poll()
  except BaseException:error=traceback.format_exc()
  finally:
   child.close()
   if code is None:code=child.process.poll()
  owned=[p['identity'] for p in child.closed_job_proofs if p['identity']!=child.identity]
  grace=control.observe_absence([child.identity,*owned],self.owner['limits'])
  wire_path=folder/'transport/stdout.log';wire=c.artifact(wire_path);wire_archive=None;shared=None
  if failed_clock is None and error is None and grace['exact_owned_absence']:
   try:
    # The scientific service has exited and all owned identities are absent.
    # Only these fresh successful closed streams may be replaced by exact,
    # independently reconstructible references to retained decision records.
    from . import shared_records
    wire,wire_archive=compression.archive(wire_path)
    shared=shared_records.compact(folder/'service',wire,wire_archive,live['requests'],live['initialization'],boundary=self.boundary)
    wire=None;wire_archive=None
   except BaseException:error=(error or '')+traceback.format_exc()
  item=c.save(folder/'actual_exit.json',dict(status='passed' if error is None and failed_clock is None else 'closed_after_failed_request',
   identity=child.identity,exit_code=code,exact_owned_absence=grace['exact_owned_absence'],cleanup_grace=grace,
   error=error,failed_clock=failed_clock,book=book,owned_identities=owned,requests=live['requests'],model_affinity=self.model_affinity,
   wire=wire,wire_archive=wire_archive,shared_records=shared,freeze_sha256=self.freeze_sha,plan=c.artifact(self.plan_path),
   job_membership_observations=child.closed_job_proofs,initialization=live['initialization'],runtime=c.artifact(folder/'service/live_adapter_identity.json'),role=self.role,time=c.now()))
  live['actual_exit']=item;self.child=None;self.active=None
  c.require(error is None and grace['exact_owned_absence'],'Service exit/cleanup failed; preserved')
  return item
 def finish(self):
  self.close()
  return [life['actual_exit'] for life in self.lives]

def verify_services(receipts,plan,boundary=lambda:None):
 """Rebind every raw packed response to decoded evidence and native ownership."""
 from .adapters import unpack_result,LIVE_SCHEMA,PACK_SCHEMA
 from .qualification import verify_service_forensics
 from .verifier import classify_deadline
 from . import qualification
 proofs=[]
 for item in receipts:
  boundary();c.verify([item],boundary);exit=c.read(c.resolve(item));folder=c.resolve(item).parent
  c.require(exit['error'] is None and exit['exact_owned_absence'],'Actual service cleanup')
  c.require(all(not c.exact_alive(i) for i in [exit['identity'],*exit['owned_identities']]),'All exact owned identities absent')
  c.verify([exit['runtime'],exit['initialization'],exit['plan']],boundary)
  c.require(c.read(c.resolve(exit['plan']))==plan and exit['plan']['sha256']==exit['freeze_sha256'],'Explicit unchanged qualification or execution plan')
  c.require(c.resolve(exit['runtime'])==folder/'service/live_adapter_identity.json' and
   c.resolve(exit['initialization'])==folder/'transport/initialization.json','Canonical service lifecycle artifacts')
  readiness=c.read(c.resolve(exit['initialization']))['result'];runtime=c.read(c.resolve(exit['runtime']))
  verify_native_exit(folder,exit,runtime)
  c.require(readiness==dict(identity=exit['identity'],role=exit['role'],freeze_sha256=exit['freeze_sha256'],
   live_schema=LIVE_SCHEMA,result_encoding=PACK_SCHEMA,native_pids=runtime['native_pids'],graph_identity=runtime['graph_identity']),
   'Exact ready owner, frozen role, three networks and encoding')
  expected={}
  for name in runtime['native_pids']:
   model,role=name.split(':')
   profile=plan['control_profiles'][model]['legacy_p3_q16'] if role=='control' else plan['research_profiles'][model]['legacy_p3_q16' if role=='reference' else 'legacy_p3_q512']
   doc=c.read(c.resolve(profile));expected[name]=c.artifact(c.ROOT/doc['native_binary'])
   c.require(expected[name]['sha256']==doc['native_binary_sha256'],'Frozen native executable')
  startup=c.read(folder/'native_startup.json')
  affinity=exit['model_affinity']
  c.require(affinity==startup['model_affinity'] and affinity[0] in plan['placement']['model_cpus'], 'Frozen model pin retained')
  ownership.validate_snapshot(exit['identity'],runtime['native_pids'],startup['rows'],expected,plan['console_executable'],affinity=affinity)
  c.require({(i['pid'],i['created']) for i in exit['owned_identities']}>=
   {(i['pid'],i['created']) for i in startup['rows']},'Complete owned absence inventory')
  ownership.kernel.verify_observations(dict(status='passed',identity=exit['identity'],ownership_method=ownership.kernel.METHOD,
   observed_owned_identities=[exit['identity'],*exit['owned_identities']],job_membership_observations=exit['job_membership_observations']))
  startup_proofs={(p['identity']['pid'],p['identity']['created']) for p in startup['job_membership_observations']}
  c.require(startup_proofs>={(r['pid'],r['created']) for r in startup['rows']}|{(exit['identity']['pid'],exit['identity']['created'])},'Every startup native has exact kernel membership proof')
  shared=None;shared_context=None
  if exit['failed_clock'] is None:
   c.require(exit['status']=='passed' and exit['exit_code']==0,'Actual service exit0')
   from . import shared_records
   c.require(exit['shared_records'] is not None and exit['wire'] is None and exit['wire_archive'] is None,
    'Every successful v2 service uses explicit physical shared evidence, never a fake raw artifact')
   shared_context=shared_records.verified_context(exit['shared_records'],boundary=boundary)
   shared=shared_records.inspect_context(shared_context,exit['shared_records'],boundary=boundary)
   c.require(shared['initialization']==exit['initialization'] and shared['links']==exit['requests'] and
    c.resolve(exit['shared_records'])==folder/'shared_records.json','Exact service and original ordered request inventory')
   book=exit['book'];ownership.validate_book(book,expected,plan['console_executable'],affinity=affinity)
   c.require(book['service']==exit['identity'] and book['startup']==startup['rows'],'Bound actual service ownership')
  else:
   c.require(exit['shared_records'] is None and exit['wire'] is not None,'Failed service keeps all original streams')
   c.verify([exit['failed_clock']],boundary)
   failed=c.read(c.resolve(exit['failed_clock']))
   timeout=folder/'service/decision_timeout.json'
   classify_deadline(failed,source=exit['failed_clock'],timeout_evidence=c.artifact(timeout) if timeout.exists() else None)
  sources=c.read(folder/'service/runtime_sources.json')
  c.require(sources['sources']==plan['corrected_source_receipt'],'Actual corrected service guard')
  c.verify([exit['runtime'],exit['initialization']],boundary)
  fixtures=c.read(c.resolve(plan['graph_parity_plan']))['fixtures']
  qualification.verify_graph_evidence(folder/'service',fixtures,plan)
  indexed={};accepted={};failed_request=None
  for ordinal,link_item in enumerate(exit['requests'],1):
   boundary();c.verify([link_item],boundary);link=c.read(c.resolve(link_item));c.verify([link['source'],link['input']],boundary)
   raw=c.read(c.resolve(link['source']));inp=c.read(c.resolve(link['input']));request=f'request-{ordinal:08d}'
   if link['archive'] is not None:compression.verify(link['source'],link['archive'],boundary)
   c.require(c.resolve(link_item)==folder/'links'/f'{request}.json' and
    c.resolve(link['source'])==folder/'transport'/(f'{request}.json.gz' if link['archive'] is not None else f'{request}.json') and
    c.resolve(link['input'])==folder/'inputs'/f'{request}.json.gz','Canonical life-local raw/input/link custody')
   expected_timeout=300 if ordinal==1 else 6000 if inp['payload'].get('operation')=='entrypoint_checks' else 120
   if ordinal==1:c.require(inp['payload']==dict(operation='graph_parity',fixtures=fixtures),'Only exact frozen graph admission is first')
   else:c.require(inp['payload'].get('operation')!='graph_parity','No repeated graph admission or hidden request')
   c.require(link['timeout']==expected_timeout,'Only prospective complete clock allowance')
   if inp.get('admission') is not None:
    c.require(raw.get('admission')==inp['admission'] and raw['admission']['decision_seconds']==120.,'Complete original admission binding')
    if raw['status']=='ok':
     c.require(raw['received_perf_counter_ns']/1e9<=inp['admission']['deadline_monotonic'] and
      raw['received_utc']<=inp['admission']['deadline_utc'],'Both original admitted complete clocks retained')
   else:c.require(exit['role']=='qualification' or ordinal==1,'Every actual game/replay decision carries original admission')
   qualification.check_clock(raw,limit=expected_timeout)
   c.require(raw['request_id']==link['request_id']==inp['request_id']==request and inp['identity']==exit['identity']
    and inp['freeze_sha256']==exit['freeze_sha256'],'Every input and raw clock binds exact request/owner/freeze')
   decoded=deepcopy(raw)
   if raw['status']=='ok':decoded['result']=unpack_result(raw['result'])
   c.require(c.digest(decoded)==link['decoded_sha256'],'Complete clock/result lossless binding')
   c.require(link['identity']==exit['identity'],'Link owner matches actual process')
   indexed[request]=raw['status']
   if raw['status']=='ok':accepted[request]=c.digest(raw['result'])
   else:
    c.require(ordinal==len(exit['requests']) and link['source']==exit['failed_clock'],'Only final request can fail')
    failed_request=dict(request_id=request,payload=inp['payload'])
  c.require(len(list((folder/'links').glob('*.json')))==len(indexed) and
   len(list((folder/'inputs').glob('*.json.gz')))==len(indexed),'No unaccounted request input/link')
  # The response wire must agree with every accepted packed clock packet.
  packets=set();ready=0;partial_tail=None
  if shared is None:
   c.verify([exit['wire']],boundary)
   if exit['wire_archive'] is not None:compression.verify(exit['wire'],exit['wire_archive'],boundary)
   wire_stream=gzip.open(c.resolve(exit['wire']),'rb') if exit['wire_archive'] is not None else c.resolve(exit['wire']).open('rb')
  else:wire_stream=shared_records.open_wire(exit['shared_records'],boundary=boundary,context=shared_context)
  with wire_stream as stream:
   while True:
    line=stream.readline(16*c.MiB+1)
    if not line:break
    boundary();c.require(len(line)<=16*c.MiB,'Bounded protocol frame')
    if not line.endswith(b'\n'):
     c.require(failed_request is not None and not stream.read(1),'Only unaccepted failed final wire tail may be partial')
     partial_tail=dict(bytes=len(line),sha256=__import__('hashlib').sha256(line).hexdigest(),
      failed_request_id=failed_request['request_id'],accepted=False);break
    p=json.loads(line,object_pairs_hook=c._unique)
    if p.get('type')=='response':
     request=p['request_id'];c.require(request in indexed and request not in packets,'Only one solicited response')
     packets.add(request)
     if request in accepted:c.require(c.digest(p['result'])==accepted[request],'Exact original packed wire result')
    elif p.get('type')=='ready':
     ready+=1;c.require(p['metadata']==c.read(c.resolve(exit['initialization']))['result'],'Exact saved readiness')
    else:c.require(p.get('type')=='error' and failed_request is not None,'Only explicit failed service emits error')
  c.require(ready==1 and set(accepted)<=packets,'Every accepted packet and exact readiness retained')
  def forensic_expected():
   for link_item in exit['requests']:
    boundary();link=c.read(c.resolve(link_item));raw=c.read(c.resolve(link['source']))
    if raw['status']=='ok':
     inp=c.read(c.resolve(link['input']))
     yield dict(request_id=raw['request_id'],payload=inp['payload'],result=unpack_result(raw['result']))
  forensic=verify_service_forensics(folder/'service',forensic_expected(),boundary=boundary,failed_request=failed_request,
   shared_manifest=exit['shared_records'],shared_context=shared_context,model_weights=plan['model_weights'])
  artifacts=[c.artifact(folder/p) for p in ('native_startup.json','service/runtime_sources.json','service/graph_parity.json')]
  artifacts += [exit['shared_records'] if shared is not None else exit['wire']]
  artifacts += [c.artifact(folder/'service'/name) for name in ('forensic_summary.json','service_exit.json','failure.json','decision_timeout.json') if (folder/'service'/name).exists()]
  proofs.append(dict(actual_exit=item,requests=len(indexed),status='passed',forensics=forensic,
   partial_unaccepted_wire_tail=partial_tail,evidence=artifacts))
 return proofs


def verify_native_exit(folder,exit,runtime):
 """Additional explicit native EOF receipt; retained Job accounting remains mandatory."""
 if exit['failed_clock'] is not None:return
 value=c.read(folder/'service/native_clean_exit.json')
 expected=[dict(model_id=model,role=role,pid=runtime['native_pids'][model+':'+role],actual_exit_code=0)
  for model in c.MODEL_IDS for role in ('reference','search','control')]
 c.require(value['status']=='passed' and value['all_nine_actual_exit0'] is True and
  sorted(value['rows'],key=lambda x:(x['model_id'],x['role']))==sorted(expected,key=lambda x:(x['model_id'],x['role'])),
  'Exact nine frozen native EOF exits, corroborated by actual outer Job accounting')
