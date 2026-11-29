"""Read-only bounded inspection of the four OS-interrupted live4096 requests.

No model execution, clock reconstruction, retry or modification of original evidence.
An unclosed gzip member is explicitly recorded, never relabelled as a clean stream.
"""
from __future__ import annotations

import argparse
import datetime
import gzip
import hashlib
import io
import json
from pathlib import Path
import time
import zlib

ROOT = Path(__file__).resolve().parents[2]
ORIGINAL = ROOT / 'outputs/splendorust_live4096_20261120_02'
OUTPUT = ROOT / 'outputs/splendorust_live4096_recovery_preparation_20261121_01/inspection'
CASES = ((0, 'g0230', 31, 3021), (1, 'g0231', 25, 3279),
         (2, 'g0229', 34, 3330), (3, 'g0232', 15, 3209))
MAX_LINE = 16 * 1024**2
MAX_COMPRESSED = 512 * 1024**2
MAX_RAW = 8 * 1024**3


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def artifact(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda: stream.read(1024**2), b''):
            h.update(part)
    return dict(path=path.relative_to(ROOT).as_posix(), bytes=path.stat().st_size,
                sha256=h.hexdigest())


def scan_plain(path, *, kind):
    h = hashlib.sha256(); count = 0; last = None; ordinal = 0; ready = 0
    with path.open('rb') as stream:
        while True:
            raw = stream.readline(MAX_LINE + 1)
            if not raw:
                break
            assert len(raw) <= MAX_LINE and raw.endswith(b'\n'), 'Incomplete or oversized raw protocol row'
            h.update(raw); count += 1
            row = json.loads(raw)
            if kind == 'wire' and row.get('type') == 'ready':
                ready += 1
                assert count == 1 and ready == 1
                continue
            if kind == 'wire':
                assert row.get('type') == 'response', 'Unexpected raw service packet'
            else:
                assert row.get('status') == 'ok' and row.get('accepted') is True
            ordinal += 1
            assert row['request_id'] == f'request-{ordinal:08d}', 'Non-contiguous raw request sequence'
            last = row['request_id']
    return dict(path=path.relative_to(ROOT).as_posix(), bytes=path.stat().st_size,
                sha256=h.hexdigest(), rows=count, ready_packets=ready,
                accepted_response_rows=ordinal, last_request_id=last,
                complete_newline_tail=True)


def scan_forensics(stream, *, check_chain=True):
    dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
    compressed_hash = hashlib.sha256(); compressed_bytes = 0; raw_bytes = 0
    buffer = b''; count = 0; previous = None; first_request = None; last_request = None
    while True:
        chunk = stream.read(65536)
        if not chunk:
            break
        compressed_hash.update(chunk); compressed_bytes += len(chunk)
        assert compressed_bytes <= MAX_COMPRESSED, 'Compressed audit bound'
        pending = chunk
        while pending:
            raw = dec.decompress(pending, MAX_LINE)
            pending = dec.unconsumed_tail
            assert not dec.unused_data, 'Unexpected extra gzip stream or trailing bytes'
            raw_bytes += len(raw)
            assert raw_bytes <= MAX_RAW, 'Inflated audit bound'
            buffer += raw
            while b'\n' in buffer:
                line, buffer = buffer.split(b'\n', 1)
                assert len(line) <= MAX_LINE, 'Oversized forensic row'
                row = json.loads(line)
                if check_chain:
                    assert row['sequence'] == count and row['previous_sha256'] == previous, 'Forensic chain discontinuity'
                    previous = digest(row)
                request = row['event']['transport_request_id']
                ordinal = int(request.removeprefix('request-'))
                assert request == f'request-{ordinal:08d}'
                if last_request is not None:
                    assert ordinal == int(last_request.removeprefix('request-')) + 1, 'Unexpected forensic request sequence'
                first_request = first_request or request
                last_request = request; count += 1
            assert len(buffer) <= MAX_LINE, 'Oversized incomplete forensic tail'
    return dict(compressed_bytes=compressed_bytes, compressed_sha256=compressed_hash.hexdigest(),
                inflated_bytes=raw_bytes, complete_rows=count, first_request_id=first_request,
                last_request_id=last_request, terminal_chain_sha256=previous,
                gzip_stream_closed=dec.eof, partial_row_bytes=len(buffer),
                partial_row_sha256=hashlib.sha256(buffer).hexdigest() if buffer else None,
                chain_validated=check_chain)


def inspect_case(lane, game, ply, next_number):
    worker = ORIGINAL / f'blocks/b00/lane_{lane}/worker'
    life = worker / 'live/services/life_0000'
    journal = worker / f'arena/games/{game}/events.jsonl.gz'
    rows = [json.loads(line) for line in gzip.decompress(journal.read_bytes()).splitlines()]
    previous = None
    for seq, row in enumerate(rows):
        assert row['sequence'] == seq and row['previous_sha256'] == previous
        previous = digest(row)
    tail = rows[-1]
    assert tail['kind'] == 'dispatch' and tail['data']['ply'] == ply
    assert rows[-2]['kind'] == 'transition' and rows[-2]['data']['ply'] == ply - 1
    request = f'request-{next_number:08d}'
    inp_path = life / f'inputs/{request}.json.gz'
    inp = json.loads(gzip.decompress(inp_path.read_bytes()))
    assert inp['request_id'] == request
    assert inp['payload']['observer'] == tail['data']['observer']
    assert inp['payload']['model_id'] == tail['data']['model_id']
    alternatives = [life / f'transport/{request}.json', life / f'transport/{request}.json.gz',
                    life / f'links/{request}.json']
    present = [p.relative_to(ROOT).as_posix() for p in alternatives if p.exists()]
    wire = scan_plain(life / 'transport/stdout.log', kind='wire')
    clock = scan_plain(life / 'transport/events.jsonl', kind='clock')
    fp = life / 'service/ordinary_forensics.jsonl.gz'
    with fp.open('rb') as stream:
        forensic = scan_forensics(stream)
    forensic['path'] = fp.relative_to(ROOT).as_posix()
    expected = f'request-{next_number - 1:08d}'
    assert wire['last_request_id'] == clock['last_request_id'] == expected
    assert wire['accepted_response_rows'] == clock['accepted_response_rows'] == next_number - 1
    assert not present, 'A next response/clock exists; needs a distinct salvage analysis'
    assert forensic['last_request_id'] == expected and forensic['partial_row_bytes'] == 0
    assert forensic['complete_rows'] == next_number - 2
    assert not forensic['gzip_stream_closed'], 'OS-interrupted service unexpectedly closed its forensic stream'
    return dict(lane=lane, game=game, zero_based_ply=ply, request_id=request,
                journal=artifact(journal), durable_dispatch=tail,
                input=artifact(inp_path), response_artifacts_present=present,
                wire=wire, clock_events=clock, forensic=forensic,
                outcome='interrupted_without_completed_response_or_receipt_clock',
                can_resume_without_retry=False,
                not_a_confirmed_timeout=True, no_model_calls=True)


def self_test():
    rows=[]; previous=None
    for i in range(3):
        row=dict(sequence=i,previous_sha256=previous,event=dict(transport_request_id=f'request-{i+2:08d}',event={'fixture':i}))
        previous=digest(row);rows.append(row)
    payload=b''.join((canonical(r)+'\n').encode() for r in rows)
    good=gzip.compress(payload,mtime=0)
    closed=scan_forensics(io.BytesIO(good))
    assert closed['gzip_stream_closed'] and closed['complete_rows']==3
    unfinished=scan_forensics(io.BytesIO(good[:-8]))
    assert not unfinished['gzip_stream_closed'] and unfinished['partial_row_bytes']==0 and unfinished['complete_rows']==3
    partial=gzip.compress(payload+b'{"partial":',mtime=0)[:-8]
    assert scan_forensics(io.BytesIO(partial))['partial_row_bytes']==11
    broken=[dict(r) for r in rows];broken[1]['previous_sha256']='0'*64
    malformed=gzip.compress(b''.join((canonical(r)+'\n').encode() for r in broken),mtime=0)
    try:scan_forensics(io.BytesIO(malformed))
    except AssertionError:pass
    else:raise AssertionError('Broken forensic chain accepted')
    return dict(status='passed',cases=4,closed_stream=True,os_interrupted_missing_trailer=True,
                partial_row_disclosed=True,broken_chain_rejected=True,no_models=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--self-test',action='store_true');args=parser.parse_args()
    OUTPUT.mkdir(parents=True,exist_ok=True)
    if args.self_test:
        result=self_test();dest=OUTPUT/'raw_audit_tests.json'
    else:
        started=time.monotonic();cases=[]
        for case in CASES:
            value=inspect_case(*case);cases.append(value)
            dest=OUTPUT/f'raw_lane_{case[0]}.json'
            with dest.open('x',encoding='utf-8') as f:json.dump(value,f,indent=2);f.write('\n')
            print(f'Lane {case[0]} verified: no completed response or trusted clock for interrupted request',flush=True)
        result=dict(status='passed',audit_scope='saved raw interruption evidence, no models or games',
                    original_freeze=artifact(ORIGINAL/'freeze.json'),cases=cases,
                    no_lossless_completed_decision_salvage=True,needs_disclosed_retry_amendment=True,
                    elapsed_seconds=time.monotonic()-started,
                    observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        dest=OUTPUT/'raw_audit.json'
    with dest.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2);f.write('\n')
    print(str(dest),flush=True)


if __name__=='__main__':main()
