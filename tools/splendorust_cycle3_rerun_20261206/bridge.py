"""Declared-edit source bridge for the cycle-3 one-cell rerun package (design note section 8.2).

Pattern: tools/splendorust_cycle3_20261206/bridge.py. The rerun observer/launcher and driver are copies of the FROZEN
cycle-3 root modules launch.py and pipeline.py with ONLY the replacements declared below; the frozen packages are
imported unchanged and never edited (they are bound by the qualification freeze and will be bound by the scientific
freeze; candidate_sources globs only those two folders, so nothing is ever written there).

render() refuses an original whose sha256 differs from its pin, or a replacement whose site count is not exactly the
declared count, and keeps the original's line endings. write() creates missing copies only, never overwrites. verify()
proves every copy equals render(original), that no undeclared top-level module exists in this package, and that the
frozen cycle-3 bridge still verifies (both frozen packages unchanged).

CLI (from the repository root):  python -B -m tools.splendorust_cycle3_rerun_20261206.bridge write|verify
"""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = 'cycle3_one_cell_rerun_source_bridge_v1'
PACKAGE = 'tools/splendorust_cycle3_rerun_20261206'
FROZEN = 'tools/splendorust_cycle3_20261206/'

# Modules written new for the rerun (not copies). Tests live in tests/ and are not modules here.
NEW_MODULES = ('__init__.py', 'bridge.py', 'cli.py', 'diagnose.py', 'rerun.py')

ORIGINALS = {
    'launch.py': FROZEN + 'launch.py',
    'pipeline.py': FROZEN + 'pipeline.py',
}

ORIGINAL_SHA256 = {
    FROZEN + 'launch.py': '1c096f2ad830e074a14cb9eca911b2ee6d912193fc7e92860bc6ede94b116392',
    FROZEN + 'pipeline.py': '4632db1ffaa1aea87d0b452db2f68c18ab221c9cbceea96d55d70f88d683d352',
}

# (before, after, exact count). Written with \n; render() applies the original's newline.
EDITS = {
    'launch.py': [
        # L1 docstring
        ('"""Detached hidden driver with retained native observer/child custody."""\n',
         '"""Cycle-3 one-cell rerun launcher/observer: declared-edit copy of tools/splendorust_cycle3_20261206/launch.py.\n'
         '\n'
         'Edits (bridge.py): the frozen cycle-3 modules are imported by absolute name; request() additionally requires the\n'
         'frozen rerun stage, its contract root and the ORIGINAL scientific stage clock (rerun.check_request);\n'
         'prepare_driver builds the rerun request under the original release and inherited clock; the observer and\n'
         'driver command lines name this package; launch() checks the shell\'s Windows Job before anything is written and\n'
         'the launch role checks the corrected-rules sources first. Everything else is the frozen code.\n'
         '"""\n', 1),
        # L2 frozen modules by absolute name
        ('from . import common as c, execution\n'
         'from .custody import JobCustody  # cycle 3: c137 bounded listing, c201 member records\n',
         'from tools.splendorust_cycle3_20261206 import common as c, execution  # rerun: the frozen cycle-3 modules\n'
         'from tools.splendorust_cycle3_20261206.custody import JobCustody  # cycle 3: c137 bounded listing, c201 member records\n'
         'from . import rerun\n', 1),
        # L3 request(): the rerun stage, contract root and inherited original clock
        ("    if value['operation']=='collection_qualification' and 'original_qualification_clock' in stage:\n"
         "        prior=execution.read_bound(stage['original_qualification_clock'])\n"
         "        c.require(clock['inherited_clock']==stage['original_qualification_clock']\n"
         "                  and all(clock[k]==prior[k] for k in ('plan','operation','seconds','unix_start','monotonic_start','boot_identity')),\n"
         "                  'Technical qualification correction retains the original phase deadline')\n"
         "    if value.get('resume_from') is not None:\n"
         "        old=execution.read_bound(value['resume_from'])\n"
         "        prior=execution.read_bound(old['request'])\n"
         "        c.require(prior['stage_clock']==value['stage_clock'],'Resume preserves original phase deadline')\n"
         "    return value\n",
         "    rerun.check_request(value,stage,clock)  # rerun: original request, contract root, ORIGINAL stage clock\n"
         "    if value.get('resume_from') is not None:\n"
         "        old=execution.read_bound(value['resume_from'])\n"
         "        prior=execution.read_bound(old['request'])\n"
         "        c.require(prior['stage_clock']==value['stage_clock'] and prior['stage']==value['stage']\n"
         "                  and prior.get('rerun_contract')==value['rerun_contract'],'Resume preserves original phase deadline')\n"
         "    return value\n", 1),
        # L4 prepare_driver: original release and inherited clock only
        ("def prepare_driver(root,stage_item,operation,release,*,seconds=None,resume_from=None):\n"
         "    root=Path(root).absolute();c.require(not root.exists(),'Fresh driver attempt')\n"
         "    stage=execution.validate_stage(stage_item,c.artifact(c.PLAN))\n"
         "    if resume_from is None:\n"
         "        seconds=stage['stage_seconds'] if seconds is None else seconds\n"
         "        if operation=='collection_qualification' and 'original_qualification_clock' in stage:\n"
         "            prior=execution.read_bound(stage['original_qualification_clock'])\n"
         "            c.require(prior['plan']==c.artifact(c.PLAN) and prior['operation']==operation\n"
         "                      and prior['seconds']==seconds and prior['boot_identity']==release['boot_identity'],\n"
         "                      'Original qualification phase belongs to this unchanged study')\n"
         "            clock=c.publish(root/'phase_clock.json',{**prior,'stage':stage_item,'inherited_clock':stage['original_qualification_clock']})\n"
         "        else:\n"
         "            clock=c.publish(root/'phase_clock.json',dict(plan=c.artifact(c.PLAN),stage=stage_item,operation=operation,\n"
         "                seconds=seconds,unix_start=time.time(),monotonic_start=time.monotonic(),boot_identity=release['boot_identity']))\n"
         "    else:\n"
         "        previous,_=validate_driver_exit(resume_from,paused=True)\n"
         "        c.require(previous['stage']==stage_item and previous['release']==release,'Exact unchanged source/clock on resume')\n"
         "        seconds=previous['seconds'];clock=previous['stage_clock']\n"
         "    value=dict(schema='cycle2_driver_request_v1',plan=c.artifact(c.PLAN),stage=stage_item,\n"
         "               root=root.relative_to(c.ROOT).as_posix(),operation=operation,release=release,stage_clock=clock,\n"
         "               seconds=seconds,controller_cpus=stage['controller_cpus'],resume_from=resume_from)\n"
         "    item=c.publish(root/'driver_request.json',value);request(item);return item\n",
         "def prepare_driver(stage_item,*,root=None,resume_from=None):\n"
         "    \"\"\"Rerun: the driver request under the ORIGINAL release and scientific stage clock (no new allowance).\n"
         "\n"
         "    A fresh rerun driver writes into its contract root; a resumed one (resume_from: the observed exit of a cleanly\n"
         "    paused rerun driver) needs an explicit new root <contract root>_resumeNN and keeps its predecessor's clock.\"\"\"\n"
         "    stage,record,first=rerun.admissible(stage_item)\n"
         "    if resume_from is None:\n"
         "        c.require(root is None,'A fresh rerun driver writes into its contract root')\n"
         "        rerun.require_fresh(record);root=c.ROOT/record['root']\n"
         "        clock=c.publish(root/'phase_clock.json',{**execution.read_bound(first['stage_clock']),'stage':stage_item,\n"
         "                                                'inherited_clock':first['stage_clock']})\n"
         "    else:\n"
         "        c.require(root is not None,'A resumed rerun driver needs an explicit new root')\n"
         "        root=Path(root).absolute();contract_root=c.ROOT/record['root']\n"
         "        c.require(not root.exists() and root.parent==contract_root.parent\n"
         "                  and root.name.startswith(contract_root.name+'_resume'),'Fresh driver attempt')\n"
         "        from tools.splendorust_cycle3_20261206 import stage_preparation\n"
         "        stage_preparation.check_stage_outputs(root)\n"
         "        previous,_=validate_driver_exit(resume_from,paused=True)\n"
         "        c.require(previous['stage']==stage_item and previous['release']==first['release'],\n"
         "                  'Exact unchanged source/clock on resume')\n"
         "        clock=previous['stage_clock']\n"
         "    value=dict(first,root=root.relative_to(c.ROOT).as_posix(),stage=stage_item,stage_clock=clock,\n"
         "               resume_from=resume_from,rerun_contract=stage['rerun_contract'])\n"
         "    item=c.publish(root/'driver_request.json',value);request(item);return item\n", 1),
        # L5 observer and driver command lines name this package
        ("    module = 'tools.splendorust_cycle3_20261206.'+('launch' if role=='observer' else 'pipeline')\n",
         "    module = 'tools.splendorust_cycle3_rerun_20261206.'+('launch' if role=='observer' else 'pipeline')\n", 1),
        # L6 Job pre-check before anything is written (a refused launch would burn the fixed contract root)
        ("def launch(item):\n"
         "    value = request(item); root = c.ROOT/value['root']\n",
         "def launch(item):\n"
         "    from tools.splendorust_cycle3_20261206.collection_stage import shell_job  # rerun: Job pre-check first\n"
         "    c.require(shell_job()['can_launch'],\"This shell is inside a Windows Job without breakaway; launch from the \"\n"
         "              \"user's Terminal tab (nothing was written)\")\n"
         "    value = request(item); root = c.ROOT/value['root']\n", 1),
        # L7 the launch role checks the corrected-rules sources first (AGENTS.md)
        ("    if args.role=='launch':print(c.canonical(launch(item)))\n",
         "    if args.role=='launch':\n"
         "        from tools import future_training_rules_20261021 as guard  # rerun: corrected-rules sources first\n"
         "        guard.verify_runtime_sources();print(c.canonical(launch(item)))\n", 1),
    ],
    'pipeline.py': [
        # P1 docstring
        ('"""Bounded collection driver; completed phases advance only after owned exits."""\n',
         '"""Cycle-3 one-cell rerun driver: declared-edit copy of tools/splendorust_cycle3_20261206/pipeline.py.\n'
         '\n'
         'Edits (bridge.py): the frozen cycle-3 modules are imported by absolute name; the driver admits itself through the\n'
         'full incident validation (rerun.admit); phases, modes, plan and audit scopes keep the ORIGINAL scientific stage;\n'
         'the release is the first scientific driver\'s, published as inherited_release.json; the accepted prefix comes from\n'
         'the earlier drivers; the failed cell is collected whole into its amended folder and compared before anything\n'
         'else; successor cells and the amended cell must be new folders; every rerun comparison is required before the\n'
         'normal collection acceptance over all 272 audits. Everything else is the frozen code.\n'
         '"""\n', 1),
        # P2 frozen modules by absolute name
        ('from . import common as c, execution, launch, audit_cache\n',
         'from tools.splendorust_cycle3_20261206 import common as c, execution, audit_cache  # rerun: the frozen modules\n'
         'from . import launch, rerun\n', 1),
        # P3 the original scientific stage drives the phases; the driver validates the incident itself
        ("        self.item=item;self.request=launch.request(item)\n"
         "        self.root=c.ROOT/self.request['root'];self.stage=execution.read_bound(self.request['stage'])\n"
         "        self.plan=execution.effective_plan(self.stage,c.read(c.PLAN))\n"
         "        from tools import future_training_rules_20261021 as guard\n"
         "        self.runtime_sources=guard.verify_runtime_sources()\n",
         "        self.item=item;self.request=launch.request(item)\n"
         "        self.root=c.ROOT/self.request['root'];self.rerun_stage=execution.read_bound(self.request['stage'])\n"
         "        # rerun: phases, modes, plan and audit scopes keep the ORIGINAL scientific stage\n"
         "        self.science_stage=self.rerun_stage['original_scientific_stage'];self.stage=execution.read_bound(self.science_stage)\n"
         "        self.plan=execution.effective_plan(self.stage,c.read(c.PLAN))\n"
         "        from tools import future_training_rules_20261021 as guard\n"
         "        self.runtime_sources=guard.verify_runtime_sources()\n"
         "        self.record,self.prefix=rerun.admit(self.request)  # rerun: full incident validation in the driver itself\n"
         "        self.destination=c.ROOT/self.record['destination'];self.comparison=rerun.inherited_comparison(self.request)\n", 1),
        # P4a a resumed rerun driver inherits the release of its (rerun) predecessor
        ("            if previous.get('resume_from') is not None:\n"
         "                self.release_item=c.read(c.ROOT/previous['root']/'inherited_release.json')['release']\n"
         "            else:\n"
         "                self.release_item=c.artifact(c.ROOT/previous['root']/'original_release.json')\n",
         "            self.release_item=c.read(c.ROOT/previous['root']/'inherited_release.json')['release']  # rerun: inherited\n"
         "            c.require(self.release_item==self.record['first_release'],'Original collection release on resume')\n", 1),
        # P4b a fresh rerun driver inherits the first scientific driver's original release
        ("            if self.request['operation']=='collection_qualification' and 'qualification_prefix' in self.stage:\n"
         "                prefix=execution.read_bound(self.stage['qualification_prefix'])\n"
         "                c.require(execution.read_bound(prefix['release_item'])==self.release,'Exact original paused-cell release')\n"
         "                self.release_item=prefix['release_item']\n"
         "                c.publish(self.root/'inherited_release.json',dict(release=self.release_item,qualification_prefix=self.stage['qualification_prefix']))\n"
         "            else:\n"
         "                self.release_item=c.publish(self.root/'original_release.json',self.release)\n",
         "            self.release_item=self.record['first_release']  # rerun: the first scientific driver's original release\n"
         "            c.require(execution.read_bound(self.release_item)==self.release,'Exact original collection release')\n"
         "            c.publish(self.root/'inherited_release.json',dict(release=self.release_item,\n"
         "                predecessor=self.record['drivers'][-1]['observed_exit'],rerun_contract=self.request['rerun_contract']))\n", 1),
        # P5 phases run under the original scientific stage
        ("stage_item=self.request['stage'],release=self.release,inputs=inputs,\n",
         "stage_item=self.science_stage,release=self.release,inputs=inputs,\n", 1),
        # P6 audit scopes bind the original scientific stage
        ("spec=audit_cache.make_spec(self.request['plan'],self.request['stage'],'collection','audit',inputs,closure)\n",
         "spec=audit_cache.make_spec(self.request['plan'],self.science_stage,'collection','audit',inputs,closure)\n", 1),
        # P7 the accepted prefix of the chain
        ("        schedule=execution.read_bound(self.plan['schedule']);audits=[]\n",
         "        schedule=execution.read_bound(self.plan['schedule']);audits=list(self.prefix)  # rerun: chain prefix\n", 1),
        # P8 a resumed rerun driver keeps that prefix
        ("            audits=list(self.resume_state['completed_cell_audits'])\n",
         "            audits=list(self.resume_state['completed_cell_audits'])\n"
         "            c.require(audits[:len(self.prefix)]==self.prefix,'Resumed rerun keeps the authenticated prefix')\n", 1),
        # P9 amended folder for the failed cell; new folders only; comparison before any successor cell
        ("            root=c.ROOT/'outputs/splendorust_cycle3_collection_20261206_01/cells'/cell['cell_id']\n",
         "            root=c.ROOT/'outputs/splendorust_cycle3_collection_20261206_01/cells'/cell['cell_id']\n"
         "            if cell['cell_id']==self.record['cell_id']:root=self.destination  # rerun: the whole cell, amended folder\n"
         "            c.require(cell['cell_id']==self.record['cell_id'] or self.comparison is not None,\n"
         "                      'Rerun comparison before any successor cell')\n"
         "            state=self.resume_state or {}\n"
         "            continued=state.get('next_cell')==cell['cell_id'] and (state.get('phase') in ('play','replay')\n"
         "                or (state.get('phase') is None and state.get('inside_cell') is True))\n"
         "            c.require(Path(state['cell_root'])==root if continued else not root.exists(),\n"
         "                      'Once-only new rerun or successor cell folder')\n", 1),
        # P10 compare every committed original ply before anything else happens after the rerun cell's play
        ("            pending=dict(status='paused',completed_cell_audits=audits,next_cell=cell['cell_id'],inside_cell=False,\n",
         "            if cell['cell_id']==self.record['cell_id'] and self.comparison is None:  # rerun: compare first\n"
         "                self.comparison=c.publish(self.root/(cell['cell_id']+'_rerun_comparison.json'),\n"
         "                                          rerun.compare(self.record,root,self.check))\n"
         "            pending=dict(status='paused',completed_cell_audits=audits,next_cell=cell['cell_id'],inside_cell=False,\n", 1),
        # P11 every rerun comparison of the chain before the collection acceptance
        ("        final=self.run('collection_acceptance','collection','acceptance',{**base,'cell_executions':audits})\n",
         "        comparisons=rerun.require_comparisons(self.record,self.comparison)  # rerun\n"
         "        final=self.run('collection_acceptance','collection','acceptance',{**base,'cell_executions':audits})\n", 1),
        # P12 the result names the comparisons
        ("        return dict(status='passed',acceptance=final['execution'],collection_result=result,completed_games=4352)\n",
         "        return dict(status='passed',acceptance=final['execution'],collection_result=result,completed_games=4352,\n"
         "                    rerun_comparisons=comparisons)\n", 1),
        # P13 the scientific collection only
        ("        if operation=='collection_qualification':return self.qualify_collection()\n",
         "        c.require(operation=='collection','The one-cell rerun drives the scientific collection only')\n", 1),
    ],
}


def _require(value, message):
    if not value:
        raise ValueError('CYCLE3_RERUN_BRIDGE: ' + message)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _artifact(path, root):
    raw = Path(path).read_bytes()
    return dict(path=Path(path).relative_to(root).as_posix(), bytes=len(raw), sha256=_sha(raw))


def copy_path(name, base=ROOT):
    _require(name in ORIGINALS, 'Declared copy: ' + name)
    return Path(base) / PACKAGE / name


def render(name, *, source_root=ROOT):
    """The exact bytes of a copy: its frozen original plus only the declared replacements."""
    _require(name in ORIGINALS, 'Declared copy: ' + name)
    original = ORIGINALS[name]
    raw = (Path(source_root) / original).read_bytes()
    _require(_sha(raw) == ORIGINAL_SHA256[original], 'Frozen original bytes: ' + original)
    text = raw.decode('utf-8')
    newline = '\r\n' if '\r\n' in text else '\n'
    _require(newline == '\n' or text.count('\n') == text.count('\r\n'), 'Uniform original line endings: ' + original)
    for before, after, count in EDITS.get(name, ()):
        before, after = before.replace('\n', newline), after.replace('\n', newline)
        _require(type(count) is int and count > 0 and text.count(before) == count,
                 f'Declared replacement site present exactly {count}x in {original}: {before[:70]!r}')
        text = text.replace(before, after)
        _require(text.count(after) >= count, f'Declared replacement applied in {name}: {after[:70]!r}')
    return text.encode('utf-8')


def write(base=ROOT, *, source_root=ROOT):
    """Create absent copies only; never overwrite an existing file."""
    written = []
    for name in ORIGINALS:
        target = copy_path(name, base)
        if target.exists():
            continue
        rendered = render(name, source_root=source_root)
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, 'xb') as stream:
            stream.write(rendered)
        written.append(name)
    return written


def frozen_summary():
    """The frozen cycle-3 bridge's own verify over the real tree (both frozen packages unchanged)."""
    from tools.splendorust_cycle3_20261206 import bridge as frozen
    return {k: v for k, v in frozen.verify().items() if k != 'modules'}


def verify(base=ROOT, *, source_root=ROOT):
    rows = []
    for name in sorted(ORIGINALS):
        candidate = copy_path(name, base)
        _require(candidate.is_file() and candidate.read_bytes() == render(name, source_root=source_root),
                 'Copied module equals its frozen original plus only declared replacements: ' + name)
        rows.append(dict(copy=name, original=_artifact(Path(source_root) / ORIGINALS[name], source_root),
                         candidate=_artifact(candidate, base),
                         replacements=[dict(before_sha256=_sha(b.encode()), after_sha256=_sha(a.encode()), count=n)
                                       for b, a, n in EDITS.get(name, ())]))
    names = sorted(p.name for p in (Path(base) / PACKAGE).glob('*.py'))
    declared = set(ORIGINALS) | set(NEW_MODULES)
    _require(set(names) <= declared, f'No undeclared top-level module in {PACKAGE}: {names}')
    frozen = frozen_summary()
    _require(frozen['status'] == 'passed', 'Frozen cycle-3 packages unchanged')
    return dict(schema=SCHEMA, status='passed', package=PACKAGE, modules=rows, edited=sorted(EDITS),
                replacement_sites=sum(n for v in EDITS.values() for _, _, n in v),
                new_modules=[n for n in NEW_MODULES if (Path(base) / PACKAGE / n).is_file()], present_modules=names,
                frozen_cycle3=frozen, bridge=_artifact(Path(__file__), ROOT))


def summary(result):
    return {k: v for k, v in result.items() if k != 'modules'}


def main(argv):
    if argv == ['write']:
        written = write()
        print(json.dumps(dict(written=written, verify=summary(verify())), indent=1))
        return 0
    if argv == ['verify']:
        print(json.dumps(verify(), indent=1))
        return 0
    print('usage: python -B -m tools.splendorust_cycle3_rerun_20261206.bridge write|verify', file=sys.stderr)
    return 2


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
