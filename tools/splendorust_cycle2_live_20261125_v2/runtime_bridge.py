"""Source-bound mechanical clone plus the one prospective logical-path fix."""
from pathlib import Path
from . import common as c
BRIDGE=c.ROOT/'outputs/splendorust_cycle2_preparation_20261125_01/live/recovery04/namespace_bridge.json'
CHANGES={'execution.py': [("'look','acceptance')", "'look','acceptance','qualification_recovery')"),
                  ('from tools.splendorust_cycle2_20261125 import execution_binding',
                   'from tools.splendorust_cycle2_20261125 import execution_binding_v2 as execution_binding'),
                  ("              'Strict stage allowance and model flag')",
                   "              'Strict stage allowance and model flag')\n"
                   "    if request['mode']=='qualification_recovery':\n"
                   "        c.require(request['component']=='live' and request['model'] is False and "
                   "request.get('semantic_spec') is None,\n"
                   "                  'Recovery rechecks retained evidence only; no model work or cached "
                   "substitute')")],
 'owner.py': [('def run_mode(mode,plan,inputs,folder,boundary,runtime_sources,release):',
               'def run_mode(mode,plan,inputs,folder,boundary,runtime_sources,release):\n'
               "    if mode=='qualification_recovery':\n"
               '        from . import recovery\n'
               '        return recovery.run(plan,inputs,folder,boundary,runtime_sources,release)')],
 'shared_records.py': [('def _path(item, expected):\n'
                        "    c.require(c.resolve(item)==c.normalized(expected), 'Canonical life-local shared-record "
                        "path')",
                        'def _path(item, expected):\n'
                        '    # An archived original is a logical identity, not an existing file. Every\n'
                        '    # physical consumer still authenticates its bytes through _read_bound/verify.\n'
                        '    _descriptor(item)\n'
                        '    expected = c.normalized(expected)\n'
                        "    c.require(expected.is_relative_to(c.ROOT), 'Workspace life-local logical identity')\n"
                        "    c._path_parts(item['path'])\n"
                        "    c.require(item['path']==expected.relative_to(c.ROOT).as_posix(),\n"
                        "              'Canonical life-local shared-record path')\n"
                        "    c.safe_path(c.ROOT/item['path'])")]}


def verify():
    bridge=c.read(BRIDGE);base=c.ROOT/bridge['original'];target=c.ROOT/bridge['corrected'];checked=[]
    for row in bridge['files']:
        if '/' in row['path'] or not row['path'].endswith('.py'):continue
        source=base/row['path'];destination=target/row['path']
        c.require(c.sha(source)==row['original_sha256'],'Preserved exact frozen original live source')
        raw=source.read_text();expected=raw.replace('tools.splendorust_cycle2_live_20261125','tools.splendorust_cycle2_live_20261125_v2').replace('tools/splendorust_cycle2_live_20261125/','tools/splendorust_cycle2_live_20261125_v2/')
        for before,after in CHANGES.get(row['path'],[]):
            c.require(before in expected,'Exact declared narrow source correction');expected=expected.replace(before,after)
        c.require(destination.read_text()==expected,'No undeclared model/search/clock/verification change: '+row['path'])
        checked.append(dict(original=c.artifact(source),corrected=c.artifact(destination)))
    return dict(status='passed',files=checked,models=0,games=0,retries=0,
        changes=['namespace_rebinding','logical_path_identity_without_physical_existence','explicit_saved_only_recovery_dispatch','versioned_binding_authority'])
