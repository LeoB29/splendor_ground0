"""Exact saved-service checks with one authenticated logical-stream generation.

All scientific predicates below are copied from the frozen verifier and bridged
by tests. Derived spools are never scientific evidence or cross-audit caches.
"""
from contextlib import contextmanager
from copy import deepcopy
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import traceback
import uuid

from . import common as c
from . import (
    transport as original, ownership, compression, qualification, shared_records)
from tools.splendorust_future_pause_20261122.receipts import safe_path, _not_link

SPOOL_BASE = c.PREP / 'spools'
SPOOL_LIMIT = 2 * c.GiB
BUFFER_SIZE = 4 * c.MiB


def _spool_directory():
    """Only a unique directory beneath the separately owned preparation root."""
    base = Path(SPOOL_BASE).absolute()
    c.require(base == c.PREP / 'spools',
              'Exact separate derived-spool destination')
    for ancestor in reversed([base, *base.parents]):
        if ancestor.exists(): _not_link(ancestor)
        else: ancestor.mkdir()
    folder = base / ('service_' + uuid.uuid4().hex)
    folder.mkdir(exist_ok=False)
    _not_link(folder)
    return folder


class _BudgetSink:
    def __init__(self, file, budget):
        self.file, self.budget = file, budget
        self.length, self.hash = 0, hashlib.sha256()

    def write(self, raw):
        c.require(self.budget['bytes'] + len(raw) <= SPOOL_LIMIT, 'Hard two-GiB derived-spool bound')
        self.file.write(raw)
        self.budget['bytes'] += len(raw)
        self.length += len(raw)
        self.hash.update(raw)
        return len(raw)

    def flush(self): self.file.flush()
    def tell(self): return self.length
    def descriptor(self): return dict(bytes=self.length, sha256=self.hash.hexdigest())


class _CheckedReader(io.RawIOBase):
    """Authenticate all bytes delivered, including the mandatory EOF drain."""
    def __init__(self, stream, expected, boundary):
        self.stream, self.expected, self.boundary = stream, expected, boundary
        self.count, self.hash, self.finished = 0, hashlib.sha256(), False

    def readable(self): return True

    def readinto(self, buffer):
        self.boundary()
        raw = self.stream.read(len(buffer))
        if raw:
            self.count += len(raw); self.hash.update(raw); buffer[:len(raw)] = raw
            c.require(self.count <= self.expected['bytes'], 'Derived stream exceeds committed original bytes')
            return len(raw)
        c.require(dict(bytes=self.count, sha256=self.hash.hexdigest()) == self.expected,
                  'Derived stream matches exact original bytes at EOF')
        self.finished = True
        return 0

    def close(self):
        try: self.stream.close()
        finally: super().close()


class _Spool:
    def __init__(self, item, boundary):
        self.item, self.boundary = deepcopy(item), boundary
        self.folder = _spool_directory()
        self.budget = {'bytes': 0}
        self.manifest = self.raw_manifest = None
        self.closed = False

    def build(self):
        self.manifest, self.raw_manifest = shared_records._read_bound(self.item, self.boundary)
        life = shared_records._life(c.ROOT / self.manifest['service_folder'])
        shared_records._path(self.item, life / shared_records.MANIFEST_NAME)
        raw_wire, raw_forensic = shared_records._Sink(), shared_records._Sink()
        with (self.folder/'wire.gz').open('xb', buffering=BUFFER_SIZE) as wirefile, \
             (self.folder/'forensic.gz').open('xb', buffering=BUFFER_SIZE) as forensicfile:
            wire_sink, forensic_sink = _BudgetSink(wirefile, self.budget), _BudgetSink(forensicfile, self.budget)
            with gzip.GzipFile(filename='', mode='wb', fileobj=wire_sink, mtime=0, compresslevel=3) as wirezip, \
                 gzip.GzipFile(filename='', mode='wb', fileobj=forensic_sink, mtime=0, compresslevel=1) as forensiczip:
                for kind, data in shared_records._records(self.manifest, self.boundary):
                    self.boundary()
                    if kind == 'wire': raw_wire.write(data); wirezip.write(data)
                    else: raw_forensic.write(data); forensiczip.write(data); forensiczip.flush()
            wirefile.flush(); forensicfile.flush()
        proof = dict(wire_uncompressed=raw_wire.descriptor(), wire_gzip=wire_sink.descriptor(),
                     forensic_uncompressed=raw_forensic.descriptor(), forensic_gzip=forensic_sink.descriptor(),
                     both_original_gzip_byte_streams_exact=True)
        c.require(proof['wire_uncompressed'] == shared_records._bytes(shared_records.logical_descriptor(self.manifest['logical_wire_archive']['original']))
                  and proof['wire_gzip'] == shared_records._bytes(shared_records.logical_descriptor(self.manifest['logical_wire']))
                  and proof['forensic_gzip'] == shared_records._bytes(shared_records.logical_descriptor(self.manifest['logical_forensic'])),
                  'Both complete original gzip streams and raw wire reconstruct byte exactly')
        c.require(self.manifest['proof'] == proof, 'Exact committed reconstruction proof')
        shared_records._verify_retained(self.manifest, self.boundary)
        self.inspect()
        return self

    def inspect(self):
        c.require(not self.closed and self.raw_manifest is not None, 'Live authenticated derived-spool scope')
        manifest, raw = shared_records._read_bound(self.item, self.boundary)
        c.require(raw == self.raw_manifest and manifest == self.manifest,
                  'Committed manifest unchanged through derived-spool scope')
        return manifest

    @contextmanager
    def reader(self, kind, *, compressed):
        manifest = self.inspect()
        c.require(kind in ('wire', 'forensic'), 'Fixed derived stream')
        path = safe_path(self.folder, kind + '.gz')
        expected = manifest['proof'][kind + ('_gzip' if compressed else '_uncompressed')]
        physical = path.open('rb')
        compressed_reader = None
        if compressed:
            source = physical
        else:
            compressed_reader = io.BufferedReader(_CheckedReader(physical, manifest['proof'][kind+'_gzip'], self.boundary))
            source = gzip.GzipFile(fileobj=compressed_reader, mode='rb')
        try:
            with io.BufferedReader(_CheckedReader(source, expected, self.boundary)) as stream:
                yield stream
                while stream.read(65536): pass
        finally:
            if compressed_reader is not None: compressed_reader.close()
            physical.close()

    def finish(self):
        # Reusing derived bytes never permits an early original record to change.
        shared_records._verify_retained(self.inspect(), self.boundary)
        self.inspect()

    def close(self, failure=None):
        if self.closed: return
        if failure is not None:
            path = safe_path(self.folder, 'failure.json', existing=False)
            with path.open('x', encoding='utf-8') as stream:
                stream.write(c.canonical(dict(status='failed_derived_spool_preserved', error=failure,
                    manifest=self.item, bytes_written=self.budget['bytes'], models=0, games=0))+'\n')
                stream.flush(); os.fsync(stream.fileno())
            self.closed = True
            return
        c.require(self.folder.absolute().parent == Path(SPOOL_BASE).absolute(), 'Exact owned successful spool folder')
        _not_link(self.folder)
        c.require({p.name for p in self.folder.iterdir()} == {'wire.gz', 'forensic.gz'}, 'Only expected successful derived files')
        for name in ('wire.gz', 'forensic.gz'):
            path = safe_path(self.folder, name)
            c.require(path.parent == self.folder, 'Only literal owned derived spool deleted')
            path.unlink()
        self.folder.rmdir()
        self.closed = True


class _Spools:
    def __init__(self): self.values = []
    def create(self, item, boundary):
        value = _Spool(item, boundary); self.values.append(value)
        return value.build()
    def finish(self):
        for value in self.values: value.finish()
    def close(self, failure=None):
        errors = []
        for value in self.values:
            try: value.close(failure)
            except BaseException: errors.append(traceback.format_exc())
        c.require(not errors, 'Derived-spool cleanup/preservation failure: ' + repr(errors))


def verify_services(receipts, plan, boundary=lambda:None, *, evidence=None):
    """Exact original proof; failed lifetimes keep their original verifier route."""
    proofs = []
    for item in receipts:
        closure = service_artifacts([item], plan) if evidence is not None else None
        if evidence is not None:
            for artifact in closure['artifacts']: evidence.observe_artifact(artifact)
            for paths in closure['path_sets']: evidence.observe_path_set(paths['root'], paths['paths'])
            for path in closure['absences']: evidence.observe_absence(path)
        boundary(); c.verify([item], boundary)
        exit = c.read(c.resolve(item))
        if exit['failed_clock'] is not None:
            result = original.verify_services([item], plan, boundary)
            if evidence is not None:
                c.require(service_artifacts([item],plan) == closure, 'Exact service closure unchanged through audit')
            proofs.extend(result)
        else:
            spools = _Spools()
            try:
                result = _verify_successful_services([item], plan, boundary, spools=spools)
                spools.finish()
                if evidence is not None:
                    c.require(service_artifacts([item],plan) == closure, 'Exact service closure unchanged through audit')
                spools.close()
            except BaseException:
                failure = traceback.format_exc()
                spools.close(failure)
                raise
            proofs.extend(result)
    return proofs


def service_artifacts(receipts, plan):
    """Physical dependency closure; logical reconstructed originals stay logical.

    This is an enumerator, not a substitute for verification. A checkpoint owner
    must authenticate the descriptors and directory/absence obligations.
    """
    artifacts, path_sets, absences = {}, {}, set()
    def add(item):
        shared_records._descriptor(item)
        c.require(artifacts.setdefault(item['path'],item) == item, 'Consistent exact service dependency')
        return c.resolve(item)
    def bound(item):
        add(item)
        return c.read(c.resolve(item))
    def physical(path):
        return add(c.artifact(path))
    def relative(path):
        return Path(path).absolute().relative_to(c.ROOT).as_posix()
    def optional(path):
        if path.exists(): physical(path)
        else: absences.add(relative(path))
    for item in receipts:
        exit = bound(item); folder = c.resolve(item).parent
        add(plan['console_executable'])
        for key in ('runtime','initialization','plan'): add(exit[key])
        runtime = c.read(c.resolve(exit['runtime']))
        physical(folder/'native_startup.json')
        for name in runtime['native_pids']:
            model, role = name.split(':')
            profile = plan['control_profiles'][model]['legacy_p3_q16'] if role == 'control' else plan['research_profiles'][model]['legacy_p3_q16' if role == 'reference' else 'legacy_p3_q512']
            doc = bound(profile); physical(c.ROOT/doc['native_binary'])
        add(plan['graph_parity_plan'])
        for name in ('runtime_sources.json','graph_parity.json','live_adapter_identity.json'):
            physical(folder/'service'/name)
        for model in c.MODEL_IDS:
            model_folder = folder/'service/models'/model/plan['model_weights'][model]
            for name in ('graph_parity.json','graph_identity.json','graph_ir.txt'): physical(model_folder/name)
        if exit['shared_records'] is not None:
            manifest = bound(exit['shared_records'])
            for key in ('initialization','service_exit','forensic_summary'): add(manifest[key])
            for link in manifest['links']: add(link)
        else:
            add(exit['wire'])
            physical(folder/'service/ordinary_forensics.jsonl.gz')
        if exit['failed_clock'] is not None: add(exit['failed_clock'])
        for descriptor in exit['requests']:
            link = bound(descriptor)
            add(link['source']); add(link['input'])
            # archive.original describes removed logical bytes, never a new file.
        for name in ('forensic_summary.json','service_exit.json','failure.json','decision_timeout.json','native_clean_exit.json'):
            optional(folder/'service'/name)
        for name in ('links','inputs'):
            directory = folder/name
            root = relative(directory)
            # These inventories are flat in the original checker. Never follow
            # an unreferenced subdirectory or junction while enumerating them.
            _not_link(directory)
            children = list(directory.iterdir())
            for child in children:
                _not_link(child)
                c.require(child.is_file(), 'Flat regular-file service inventory; no nested directories')
            values = sorted(p.name for p in children)
            c.require(path_sets.setdefault(root,values) == values, 'Stable service path inventory')
    return dict(artifacts=sorted(artifacts.values(),key=lambda x:x['path']),
                path_sets=[dict(root=root,paths=path_sets[root]) for root in sorted(path_sets)],
                absences=sorted(absences))


def _verify_successful_services(receipts,plan,boundary=lambda:None,*,spools):
 """Rebind every raw packed response to decoded evidence and native ownership."""
 from .adapters import unpack_result,LIVE_SCHEMA,PACK_SCHEMA

 from .verifier import classify_deadline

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
  original.verify_native_exit(folder,exit,runtime)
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

   c.require(exit['shared_records'] is not None and exit['wire'] is None and exit['wire_archive'] is None,
    'Every successful v2 service uses explicit physical shared evidence, never a fake raw artifact')
   shared_context=spools.create(exit['shared_records'],boundary)
   shared=shared_context.inspect()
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
  else:wire_stream=shared_context.reader('wire',compressed=False)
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
  forensic=_verify_service_forensics(folder/'service',forensic_expected(),boundary=boundary,failed_request=failed_request,
   shared_manifest=exit['shared_records'],shared_context=shared_context,model_weights=plan['model_weights'])
  artifacts=[c.artifact(folder/p) for p in ('native_startup.json','service/runtime_sources.json','service/graph_parity.json')]
  artifacts += [exit['shared_records'] if shared is not None else exit['wire']]
  artifacts += [c.artifact(folder/'service'/name) for name in ('forensic_summary.json','service_exit.json','failure.json','decision_timeout.json') if (folder/'service'/name).exists()]
  proofs.append(dict(actual_exit=item,requests=len(indexed),status='passed',forensics=forensic,
   partial_unaccepted_wire_tail=partial_tail,evidence=artifacts))
 return proofs

def _verify_service_forensics(service_folder,expected,*,boundary=lambda:None,failed_request=None,shared_manifest=None,shared_context=None,model_weights):
    """Stream successful results; preserve and separately label a failed tail."""
    folder=Path(service_folder);summary_path=folder/'forensic_summary.json'
    summary=c.read(summary_path) if summary_path.exists() else None
    shared=None
    if shared_manifest is None:
        c.require(shared_context is None,'A verified shared context requires its exact manifest')
        item=c.artifact(folder/'ordinary_forensics.jsonl.gz');logical=item
    else:

        c.require(failed_request is None,'Failed service retains original forensic bytes; no shared compaction')
        c.require(shared_context is not None,'Successful service owns its authenticated derived-spool context')
        c.require(shared_context.item==shared_manifest,'Derived spool belongs to exact manifest')
        shared=shared_context.inspect()
        c.require(c.resolve(shared['forensic_summary'])==summary_path,'Shared forensic summary remains canonical original physical evidence')
        c.verify([shared['forensic_summary']],boundary)
        logical=shared_records.logical_descriptor(shared['logical_forensic']);item=None
        c.require(Path(logical['path'])==Path(c.artifact(summary_path)['path']).parent/'ordinary_forensics.jsonl.gz',
            'Logical forensic identity retains exact original service pathname')
    if summary is not None:
        c.require(summary['artifact']==logical and summary['lossless'] is True,'Exact lossless original forensic identity')
    else:c.require(failed_request is not None,'Clean service requires final forensic summary')
    if failed_request is not None:
        c.require(set(failed_request)=={'request_id','payload'} and type(failed_request['request_id']) is str,
            'Bound final failed request')
    iterator=iter(r for r in expected if r['payload'].get('operation') in (None,'qualification_decision'))
    previous=None;count=0;accepted=0;tail=[];state={}
    def lines():
        if shared_manifest is None:
            yield from qualification._forensic_lines(folder/'ordinary_forensics.jsonl.gz',state,failed_request is not None,boundary)
        else:
            with shared_context.reader('forensic',compressed=True) as stream:
                yield from qualification._forensic_lines(None,state,False,boundary,stream=stream)
    for line in lines():
        boundary();row=json.loads(line,object_pairs_hook=c._unique,
            parse_constant=lambda v:(_ for _ in ()).throw(ValueError('Nonfinite forensic JSON')))
        c.require(set(row)=={'sequence','previous_sha256','event'} and type(row['sequence']) is int
            and row['sequence']==count and row['previous_sha256']==previous,'Independent forensic sequence/hash chain')
        c.require(c.canonical(row).encode('utf-8')+b'\n'==line,'Canonical full forensic row')
        packet=row['event'];c.require(set(packet)=={'transport_request_id','event'},'Exact forensic packet')
        event=packet['event'];wanted=next(iterator,None)
        if wanted is not None:
            request=wanted['payload'].get('request',wanted['payload']);result=wanted['result']
            c.require(packet['transport_request_id']==wanted['request_id'] and event==dict(
                model_id=request['model_id'],weights_sha256=result['weights_sha256'],event='complete_result_before_worker_validation',arm=request['player'],observer=request['observer'],
                action=result['action'],diagnostics=result['diagnostics'],research=result['research']),
                'Full prevalidation observer/action/callback/world evidence binds returned result')
            accepted+=1
        else:
            c.require(failed_request is not None and len(tail)<2,'No unsolicited forensic row')
            request=failed_request['payload'].get('request',failed_request['payload'])
            kind=event.get('event')
            c.require(packet['transport_request_id']==failed_request['request_id'] and event.get('arm')==request['player']
                and event.get('observer')==request['observer'] and event.get('model_id')==request['model_id'] and event.get('weights_sha256')==model_weights[request['model_id']],'Failed tail belongs only to final failed request')
            c.require(kind in ('complete_result_before_worker_validation','worker_research_decision_failed')
                and kind not in tail and (not tail or kind=='worker_research_decision_failed'),'Known ordered failed forensic tail')
            tail.append(kind)
        previous=c.digest(row);count+=1
    c.require(next(iterator,None) is None,'Every accepted result has complete forensic evidence')
    if summary is not None:
        c.require(state['gzip_complete'] and not state['partial_row_bytes'] and count==summary['events']
            and previous==summary['terminal_sha256'],'Complete terminal forensic chain')
    return dict(status='passed',events=count,accepted_events=accepted,terminal_sha256=previous,artifact=item,
        shared_records=shared_manifest,logical_artifact=None if shared is None else shared['logical_forensic'],
        lossless=True,gzip_complete=state['gzip_complete'],partial_row_bytes=state['partial_row_bytes'],
        failed_tail_events=tail,failed_request_preserved=failed_request is not None,
        failed_tail_is_not_an_accepted_decision=True,summary_present=summary is not None)
