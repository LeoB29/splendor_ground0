"""Losslessly represent CLOSED successful v2 logs using retained original records.

The manifest is a physical artifact. Original wire/forensic descriptors have an
explicit logical storage tag: they are never passed off as existing files. The
original prevalidation summary stays byte-for-byte unchanged. Failed lifetimes
are ineligible. Publication and full independent reconstruction precede either
unlink; a crash can leave redundant files, never an uncommitted representation.
"""
from contextlib import contextmanager
from copy import deepcopy
import gzip
import hashlib
import hmac
import io
import os
from pathlib import Path
import sys
import zlib

from .. import common as c
from .adapters import unpack_result

SCHEMA = 'live4096_lossless_shared_records_20261120_v2'
LOGICAL = 'reconstructed_logical_original'
MAX_RECORDS = c.GAMES_PER_BLOCK*c.MAX_PLIES+4096
MAX_JSON = 256*c.MiB
MANIFEST_NAME = 'shared_records.json'
# A process-local seal is not a record cache. Contexts remain caller-owned and
# must be created anew for each independent audit. They cannot be serialized.
_CONTEXT_ISSUER = object()
_CONTEXT_KEY = os.urandom(32)


def codec_parameters():
    return dict(python_implementation=sys.implementation.name,python_version=list(sys.version_info[:3]),
                zlib_compile_version=zlib.ZLIB_VERSION,zlib_runtime_version=zlib.ZLIB_RUNTIME_VERSION,
                gzip_filename='',gzip_mtime=0,wire_compresslevel=3,wire_flush='close_only',
                forensic_compresslevel=1,forensic_flush='Z_SYNC_FLUSH_after_every_complete_event',
                wire_line_ending='CRLF',forensic_line_ending='LF',text_encoding='utf-8',
                json_encoding='sorted_keys_compact_ascii_nonfinite_rejected')


def logical_descriptor(item):
    """Recover an original descriptor for comparison, never physical verification."""
    c.require(type(item) is dict and set(item)=={'path','bytes','sha256','storage'}
              and item['storage']==LOGICAL, 'Explicit logical original descriptor')
    result = {key:item[key] for key in ('path','bytes','sha256')}
    _descriptor(result)
    return result


def _logical(item):
    _descriptor(item)
    return dict(item, storage=LOGICAL)


def _descriptor(item):
    c.require(type(item) is dict and set(item)=={'path','bytes','sha256'}
              and type(item['path']) is str and type(item['bytes']) is int
              and item['bytes']>=0 and type(item['sha256']) is str
              and len(item['sha256'])==64
              and all(x in '0123456789abcdef' for x in item['sha256']),
              'Exact physical/original byte descriptor')


def _read_bound(item, boundary):
    """Hash the bytes actually decoded, so a verify/read race cannot substitute data."""
    boundary(); _descriptor(item)
    c.require(0<item['bytes']<=MAX_JSON, 'Bounded retained JSON artifact')
    with c.resolve(item).open('rb') as stream:
        physical = stream.read(MAX_JSON+1)
    c.require(len(physical)==item['bytes'] and hashlib.sha256(physical).hexdigest()==item['sha256'],
              'Changed retained shared-record input: '+item['path'])
    if physical.startswith(b'\x1f\x8b'):
        with gzip.GzipFile(fileobj=io.BytesIO(physical), mode='rb') as stream:
            raw = stream.read(MAX_JSON+1)
    else:
        raw = physical
    return c.decode_bytes(raw), raw


def _location(path):
    path = c.normalized(path)
    return path.relative_to(c.ROOT).as_posix() if path.is_relative_to(c.ROOT) else str(path)


def _life(service_folder):
    folder = c.normalized(service_folder)
    c.require(folder.name=='service' and c.allowed_output(folder),
              'Only a fresh separately versioned v2 service folder')
    return folder.parent


def _path(item, expected):
    c.require(c.resolve(item)==c.normalized(expected), 'Canonical life-local shared-record path')


class _Sink:
    def __init__(self, output=None):
        self.hash = hashlib.sha256(); self.length = 0; self.output = output

    def write(self, data):
        self.hash.update(data); self.length += len(data)
        if self.output is not None:
            self.output.write(data)
        return len(data)

    def flush(self):
        if self.output is not None:
            self.output.flush()

    def tell(self):
        return self.length

    def descriptor(self):
        return dict(bytes=self.length, sha256=self.hash.hexdigest())


def _bytes(item):
    return dict(bytes=item['bytes'], sha256=item['sha256'])


def _header(manifest, boundary):
    c.require(type(manifest) is dict and set(manifest)=={
        'schema','storage','service_folder','initialization','links','service_exit','forensic_summary',
        'logical_wire','logical_wire_archive','logical_forensic','proof','requests',
        'forensic_events','forensic_terminal_sha256','wire_line_ending','forensic_line_ending','codec_parameters'},
        'Exact shared-record manifest fields')
    c.require(manifest['schema']==SCHEMA and manifest['storage']=='physical_shared_record_manifest'
              and manifest['wire_line_ending']=='CRLF' and manifest['forensic_line_ending']=='LF',
              'Versioned exact Windows-wire and binary-forensic codec')
    c.require(manifest['codec_parameters']==codec_parameters(), 'Exact qualified compression runtime and parameters')
    life = _life(c.ROOT/manifest['service_folder'])
    c.require(type(manifest['links']) is list and type(manifest['requests']) is int
              and 0<manifest['requests']<=MAX_RECORDS and len(manifest['links'])==manifest['requests'],
              'Finite complete request inventory')
    for key,path in (('initialization','transport/initialization.json'),
                     ('service_exit','service/service_exit.json'),
                     ('forensic_summary','service/forensic_summary.json')):
        _path(manifest[key],life/path)
    initial,_ = _read_bound(manifest['initialization'],boundary)
    closed,_ = _read_bound(manifest['service_exit'],boundary)
    summary,_ = _read_bound(manifest['forensic_summary'],boundary)
    ready = initial['result']
    c.require(closed['status']=='passed' and closed['error'] is None
              and closed['identity']==ready['identity'] and closed['requests']==manifest['requests']
              and not c.exact_alive(closed['identity']), 'Successful closed absent service only')
    c.require(not (life/'service/failure.json').exists() and not (life/'service/decision_timeout.json').exists(),
              'Never compact failure or timeout evidence')
    wire = logical_descriptor(manifest['logical_wire'])
    forensic = logical_descriptor(manifest['logical_forensic'])
    archive = manifest['logical_wire_archive']
    c.require(type(archive) is dict and set(archive)=={'original','compressed','lossless'}
              and archive['lossless'] is True and logical_descriptor(archive['compressed'])==wire,
              'Original lossless wire archive retained as logical provenance')
    _path(wire,life/'transport/stdout.log.gz')
    _path(logical_descriptor(archive['original']),life/'transport/stdout.log')
    _path(forensic,life/'service/ordinary_forensics.jsonl.gz')
    c.require(summary['schema']=='live4096_compressed_forensic_chain_v1' and summary['lossless'] is True
              and summary['artifact']==forensic and summary['events']==manifest['forensic_events']
              and summary['terminal_sha256']==manifest['forensic_terminal_sha256'],
              'Unmodified original prevalidation forensic summary binding')
    return life,ready


def _records(manifest, boundary):
    """Yield original wire frames and prevalidation rows from authenticated records."""
    life,ready = _header(manifest,boundary)
    yield 'wire',(c.canonical(dict(type='ready',metadata=ready))+'\r\n').encode()
    sequence = 0; previous = None
    for ordinal,item in enumerate(manifest['links'],1):
        request_id = f'request-{ordinal:08d}'
        _path(item,life/'links'/f'{request_id}.json')
        link,_ = _read_bound(item,boundary)
        _path(link['source'],life/'transport'/f'{request_id}.json.gz')
        _path(link['input'],life/'inputs'/f'{request_id}.json.gz')
        raw,clock_bytes = _read_bound(link['source'],boundary)
        inp,_ = _read_bound(link['input'],boundary)
        archive = link['archive']
        c.require(type(archive) is dict and archive['lossless'] is True and archive['compressed']==link['source'],
                  'Retained original successful clock archive')
        _descriptor(archive['original']); _path(archive['original'],life/'transport'/f'{request_id}.json')
        c.require(_bytes(archive['original'])==dict(bytes=len(clock_bytes),sha256=hashlib.sha256(clock_bytes).hexdigest()),
                  'Original archived clock bytes remain exact')
        c.require(raw['status']=='ok' and raw['request_id']==link['request_id']==inp['request_id']==request_id
                  and link['identity']==inp['identity']==ready['identity']
                  and inp['freeze_sha256']==ready['freeze_sha256'], 'Complete contiguous successful original requests')
        result = unpack_result(raw['result']); decoded = deepcopy(raw); decoded['result'] = result
        c.require(c.digest(decoded)==link['decoded_sha256'] and c.digest(result)==link['result_sha256'],
                  'Original full accepted clock and result binding')
        payload = inp['payload']; operation = payload.get('operation')
        c.require((operation=='graph_parity')==(ordinal==1), 'One original first graph admission')
        c.require(operation in (None,'graph_parity','qualification_decision','entrypoint_checks'),
                  'Only known successful service requests')
        yield 'wire',(c.canonical(dict(type='response',request_id=request_id,result=raw['result']))+'\r\n').encode()
        if operation not in (None,'qualification_decision'):
            continue
        request = payload.get('request',payload)
        c.require(result['model_id']==request['model_id'], 'Original result model matches request')
        event = dict(model_id=request['model_id'],weights_sha256=result['weights_sha256'],
            event='complete_result_before_worker_validation',arm=request['player'],observer=request['observer'],
            action=result['action'],diagnostics=result['diagnostics'],research=result['research'])
        row = dict(sequence=sequence,previous_sha256=previous,
                   event=dict(transport_request_id=request_id,event=event))
        data = (c.canonical(row)+'\n').encode()
        c.require(len(data)<=16*c.MiB, 'Bounded complete original forensic event')
        yield 'forensic',data
        previous = c.digest(row); sequence += 1
    c.require(sequence==manifest['forensic_events'] and previous==manifest['forensic_terminal_sha256'],
              'Complete original forensic sequence and terminal hash')
    c.require(len(list((life/'links').glob('*.json')))==manifest['requests']
              and len(list((life/'inputs').glob('*.json.gz')))==manifest['requests'],
              'No unaccounted original service input or link')


def _reconstruct(manifest, boundary):
    raw_wire = _Sink(); zipped_wire = _Sink(); raw_forensic = _Sink(); zipped_forensic = _Sink()
    with gzip.GzipFile(filename='',mode='wb',fileobj=zipped_wire,mtime=0,compresslevel=3) as wirezip, \
         gzip.GzipFile(filename='',mode='wb',fileobj=zipped_forensic,mtime=0,compresslevel=1) as forensiczip:
        for kind,data in _records(manifest,boundary):
            boundary()
            if kind=='wire':
                raw_wire.write(data); wirezip.write(data)
            else:
                raw_forensic.write(data); forensiczip.write(data); forensiczip.flush()
    proof = dict(wire_uncompressed=raw_wire.descriptor(),wire_gzip=zipped_wire.descriptor(),
                 forensic_uncompressed=raw_forensic.descriptor(),forensic_gzip=zipped_forensic.descriptor(),
                 both_original_gzip_byte_streams_exact=True)
    c.require(proof['wire_uncompressed']==_bytes(logical_descriptor(manifest['logical_wire_archive']['original']))
              and proof['wire_gzip']==_bytes(logical_descriptor(manifest['logical_wire']))
              and proof['forensic_gzip']==_bytes(logical_descriptor(manifest['logical_forensic'])),
              'Both complete original gzip streams and raw wire reconstruct byte exactly')
    return proof


def verify(manifest_item, boundary=lambda:None):
    """Independently authenticate every retained input and reconstruct both gzip hashes."""
    manifest,_ = _read_bound(manifest_item,boundary)
    life = _life(c.ROOT/manifest['service_folder'])
    _path(manifest_item,life/MANIFEST_NAME)
    proof = _reconstruct(manifest,boundary)
    c.require(manifest['proof']==proof, 'Exact committed reconstruction proof')
    _verify_retained(manifest,boundary)
    # Authenticate the committed manifest again after the potentially long scan.
    after,_ = _read_bound(manifest_item,boundary)
    c.require(after==manifest, 'Committed manifest unchanged through reconstruction')
    return manifest


class _VerifiedContext:
    """Opaque immutable proof of one full verification, scoped to its caller audit."""
    __slots__ = ('_descriptor_bytes','_manifest_bytes','_seal')

    def __init__(self, issuer, descriptor_bytes, manifest_bytes):
        c.require(issuer is _CONTEXT_ISSUER, 'Verified context can only follow full verification')
        object.__setattr__(self,'_descriptor_bytes',descriptor_bytes)
        object.__setattr__(self,'_manifest_bytes',manifest_bytes)
        object.__setattr__(self,'_seal',_context_seal(descriptor_bytes,manifest_bytes))

    def __setattr__(self, name, value):
        raise AttributeError('Verified context is immutable')

    def __delattr__(self, name):
        raise AttributeError('Verified context is immutable')

    def __reduce_ex__(self, protocol):
        raise TypeError('Verified contexts cannot be copied or serialized between audits')


def _context_seal(descriptor_bytes, manifest_bytes):
    seal = hmac.new(_CONTEXT_KEY,digestmod='sha256')
    seal.update(descriptor_bytes); seal.update(b'\0'); seal.update(manifest_bytes)
    return seal.digest()


def verified_context(manifest_item, boundary=lambda:None):
    """Run one full audit and return its opaque, immutable, nonpersistent context.

    Create one context per independent audit; never retain it as a global cache.
    It only avoids repeating the full reconstruction before opening readers.
    Every reader still authenticates physical inputs and the complete EOF hash.
    """
    manifest = verify(manifest_item,boundary)
    current,raw = _read_bound(manifest_item,boundary)
    c.require(current==manifest, 'Verified manifest unchanged before context issuance')
    return _VerifiedContext(_CONTEXT_ISSUER,c.canonical(manifest_item).encode(),raw)


def inspect_context(context, manifest_item, boundary=lambda:None):
    """Return a fresh manifest value after authenticating its current physical bytes."""
    c.require(type(context) is _VerifiedContext, 'Opaque verified context required')
    try:
        descriptor = context._descriptor_bytes; raw = context._manifest_bytes; seal = context._seal
    except AttributeError as error:
        raise ValueError('Incomplete verified context') from error
    c.require(type(descriptor) is bytes and type(raw) is bytes and type(seal) is bytes
              and hmac.compare_digest(seal,_context_seal(descriptor,raw)),
              'Verified context immutable binding and seal')
    _descriptor(manifest_item)
    c.require(c.canonical(manifest_item).encode()==descriptor, 'Context belongs to this exact physical manifest')
    current,current_raw = _read_bound(manifest_item,boundary)
    c.require(current_raw==raw, 'Current physical manifest equals verified context bytes')
    return current


def _verify_retained(manifest, boundary):
    """Post-scan guard also covers an early record changed later during the scan."""
    _header(manifest,boundary)
    for item in manifest['links']:
        link,_ = _read_bound(item,boundary)
        c.verify([link['source'],link['input']],boundary)


def compact(service_folder, wire_item, wire_archive, links, initialization, boundary=lambda:None):
    """Commit and verify a new physical manifest, then remove only its two duplicates."""
    life = _life(service_folder)
    c.require(not (life/'actual_exit.json').exists() and not (life/MANIFEST_NAME).exists(),
              'Only fresh unbound successful service logs may be compacted once')
    _path(wire_item,life/'transport/stdout.log.gz')
    c.require(type(wire_archive) is dict and set(wire_archive)=={'original','compressed','lossless'}
              and wire_archive['compressed']==wire_item and wire_archive['lossless'] is True,
              'Original closed wire archive required')
    summary_item = c.artifact(life/'service/forensic_summary.json')
    summary,_ = _read_bound(summary_item,boundary)
    forensic = summary['artifact']; _path(forensic,life/'service/ordinary_forensics.jsonl.gz')
    originals = [wire_item,forensic]
    c.verify(originals,boundary)
    manifest = dict(schema=SCHEMA,storage='physical_shared_record_manifest',service_folder=_location(service_folder),
        initialization=initialization,links=list(links),service_exit=c.artifact(life/'service/service_exit.json'),
        forensic_summary=summary_item,logical_wire=_logical(wire_item),
        logical_wire_archive=dict(original=_logical(wire_archive['original']),compressed=_logical(wire_item),lossless=True),
        logical_forensic=_logical(forensic),proof=None,requests=len(links),forensic_events=summary['events'],
        forensic_terminal_sha256=summary['terminal_sha256'],wire_line_ending='CRLF',forensic_line_ending='LF',
        codec_parameters=codec_parameters())
    manifest['proof'] = _reconstruct(manifest,boundary)
    # The originals must still be the same bytes immediately before commit.
    c.verify(originals,boundary)
    item = c.save(life/MANIFEST_NAME,manifest)
    # Reread committed disk bytes and independently run the reader's full proof.
    verify(item,boundary)
    c.verify(originals,boundary)
    c.verify([item,summary_item,manifest['service_exit'],initialization,*links],boundary)
    _verify_retained(manifest,boundary)
    # All guards precede deletion of either duplicate. No source/link/input or
    # original prevalidation summary is ever eligible for deletion.
    for original in originals:
        target = c.resolve(original)
        c.require(c.allowed_output(target) and target in (
            life/'transport/stdout.log.gz',life/'service/ordinary_forensics.jsonl.gz'),
            'Exact two fresh v2 duplicate deletion allowlist')
    for original in originals:
        c.resolve(original).unlink()
    return item


class _IteratorReader(io.RawIOBase):
    def __init__(self, iterator):
        super().__init__(); self.iterator = iter(iterator); self.pending = memoryview(b'')

    def readable(self):
        return True

    def readinto(self, buffer):
        if self.closed:
            raise ValueError('Read from closed shared-record stream')
        if not len(buffer):
            return 0
        while not self.pending:
            try:
                self.pending = memoryview(next(self.iterator))
            except StopIteration:
                return 0
        count = min(len(buffer),len(self.pending))
        buffer[:count] = self.pending[:count]; self.pending = self.pending[count:]
        return count

    def close(self):
        if hasattr(self.iterator,'close'):
            self.iterator.close()
        super().close()


def _stream(manifest,kind,compressed,boundary):
    expected = manifest['proof'][('wire' if kind=='wire' else 'forensic')+('_gzip' if compressed else '_uncompressed')]
    emitted = _Sink()
    if compressed:
        buffer = io.BytesIO()
        zipped = gzip.GzipFile(filename='',mode='wb',fileobj=buffer,mtime=0,compresslevel=3 if kind=='wire' else 1)
        try:
            for label,data in _records(manifest,boundary):
                if label!=kind:
                    continue
                zipped.write(data)
                if kind=='forensic':
                    zipped.flush()
                packet = buffer.getvalue(); buffer.seek(0); buffer.truncate(0)
                if packet:
                    emitted.write(packet); yield packet
            zipped.close()
            packet = buffer.getvalue()
            if packet:
                emitted.write(packet); yield packet
        finally:
            zipped.close(); buffer.close()
    else:
        for label,data in _records(manifest,boundary):
            if label==kind:
                emitted.write(data); yield data
    c.require(emitted.descriptor()==expected, 'Read stream matches independently verified original bytes')


@contextmanager
def open_wire(manifest_item, boundary=lambda:None, *, context=None):
    """Open authenticated original uncompressed binary wire, with CRLF preserved."""
    manifest = verify(manifest_item,boundary) if context is None else inspect_context(context,manifest_item,boundary)
    with io.BufferedReader(_IteratorReader(_stream(manifest,'wire',False,boundary))) as stream:
        yield stream
        # A successful reader scope always reaches the terminal chain/hash,
        # including callers that inspected only a prefix or an exact byte count.
        while stream.read(65536):
            pass


@contextmanager
def open_forensics(manifest_item, boundary=lambda:None, *, compressed=False, context=None):
    """Open authenticated original forensic bytes (LF), optionally its exact gzip."""
    manifest = verify(manifest_item,boundary) if context is None else inspect_context(context,manifest_item,boundary)
    with io.BufferedReader(_IteratorReader(_stream(manifest,'forensic',compressed,boundary))) as stream:
        yield stream
        while stream.read(65536):
            pass
