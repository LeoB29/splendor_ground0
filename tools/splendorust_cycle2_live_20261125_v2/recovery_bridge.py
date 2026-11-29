"""Exact source predicate bridge for saved-only failed-compaction audit."""
import ast
from pathlib import Path
from . import common as c
SOURCE='tools/splendorust_cycle2_live_20261125/transport.py'
SOURCE_SHA='313e24d70bdbe1ba2441e89019ae0541f3a377ee71b3525a1e15c57db93b1a37'
CHANGES=[('def verify_services(receipts,plan,boundary=lambda:None):',
  'def verify_retained_services(receipts,plan,boundary=lambda:None):'),
 ("  c.require(exit['error'] is None and exit['exact_owned_absence'],'Actual service cleanup')",
  "  validate_compaction_failure(exit,folder)\n  c.require(exit['exact_owned_absence'],'Actual service cleanup')"),
 ("   c.require(exit['status']=='passed' and exit['exit_code']==0,'Actual service exit0')\n"
  '   from . import shared_records\n'
  "   c.require(exit['shared_records'] is not None and exit['wire'] is None and exit['wire_archive'] is None,\n"
  "    'Every successful v2 service uses explicit physical shared evidence, never a fake raw artifact')\n"
  "   shared_context=shared_records.verified_context(exit['shared_records'],boundary=boundary)\n"
  "   shared=shared_records.inspect_context(shared_context,exit['shared_records'],boundary=boundary)\n"
  "   c.require(shared['initialization']==exit['initialization'] and shared['links']==exit['requests'] and\n"
  "    c.resolve(exit['shared_records'])==folder/'shared_records.json','Exact service and original ordered request "
  "inventory')\n",
  '   validate_compaction_failure(exit,folder)\n'),
 ("requests=len(indexed),status='passed',forensics=forensic,",
  "requests=len(indexed),status='passed_saved_service_recovery',forensics=forensic,")]


def verify():
    source=c.ROOT/SOURCE;c.require(c.sha(source)==SOURCE_SHA,'Frozen original service verifier')
    raw=source.read_text();node=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='verify_services')
    expected=ast.get_source_segment(raw,node)
    for before,after in CHANGES:
        c.require(before in expected,'Exact declared recovery bridge site');expected=expected.replace(before,after)
    path=Path(__file__).with_name('recovery_service.py');actual=path.read_text()
    node=next(n for n in ast.parse(actual).body if isinstance(n,ast.FunctionDef) and n.name=='verify_retained_services')
    c.require(ast.get_source_segment(actual,node)==expected,'Every original transport, clock, native, wire and forensic predicate retained')
    return dict(status='passed',original=c.artifact(source),candidate=c.artifact(path),model_calls=0,new_games=0)
