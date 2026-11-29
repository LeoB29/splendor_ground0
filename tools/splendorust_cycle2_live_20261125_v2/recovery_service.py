"""All original transport/clock/native/wire/forensic checks on failed03 raw evidence.

The only accepted exception is the exact post-exit compaction failure. Original
receipts are never rewritten and no successful original outer exit is claimed.
"""
from copy import deepcopy
import gzip,json,hashlib
from . import common as c,compression,ownership
from .transport import verify_native_exit

ERROR_SHA256='86abe92a77a8f2b98ce79e3662b579b9e95b1a6a56e480f4a1d83215564361a0'


def validate_compaction_failure(value,folder):
    c.require(value['status']=='closed_after_failed_request' and value['exit_code']==0 and
        value['failed_clock'] is None and value['shared_records'] is None and
        value['wire'] is not None and value['wire_archive'] is not None and
        type(value['error']) is str and hashlib.sha256(value['error'].encode()).hexdigest()==ERROR_SHA256,
        'Only exact preserved post-exit logical-path compaction failure; no decision failure')
    c.require(not (folder/'shared_records.json').exists() and not (folder/'transport/stdout.log').exists(),
        'Failed compaction never published a manifest; verified archived raw log stays absent')
    c.require(not (folder/'service/failure.json').exists() and not (folder/'service/decision_timeout.json').exists(),
        'No service or decision failure to recover')
    c.require(value['role']=='qualification' and len(value['requests'])==31,'Only excluded complete clone qualification')


def verify_retained_services(receipts,plan,boundary=lambda:None):
 """Rebind every raw packed response to decoded evidence and native ownership."""
 from .adapters import unpack_result,LIVE_SCHEMA,PACK_SCHEMA
 from .qualification import verify_service_forensics
 from .verifier import classify_deadline
 from . import qualification
 proofs=[]
 for item in receipts:
  boundary();c.verify([item],boundary);exit=c.read(c.resolve(item));folder=c.resolve(item).parent
  validate_compaction_failure(exit,folder)
  c.require(exit['exact_owned_absence'],'Actual service cleanup')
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
   validate_compaction_failure(exit,folder)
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
  proofs.append(dict(actual_exit=item,requests=len(indexed),status='passed_saved_service_recovery',forensics=forensic,
   partial_unaccepted_wire_tail=partial_tail,evidence=artifacts))
 return proofs
