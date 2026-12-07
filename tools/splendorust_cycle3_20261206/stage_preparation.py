"""Cycle-3 stage inventory, collection contract and freeze contract (design 6). No model calls, no launch.

Modelled on tools/splendorust_cycle2_20261125/stage_preparation_v3.py and the cycle-2 freezes (for example
outputs/splendorust_cycle2_preparation_20261125_01/collection/scientific_freeze04.json). Differences:
- explicit source seeds: both cycle-3 packages' top-level modules (every __init__.py included), the modules the
  bridge imports unchanged, the R2 checkpoint loader and its transitive imports, and the corrected-rules guard;
- the closure follows plain and function-level imports (as cycle 2's python_dependencies), every ancestor package
  __init__.py (cycle 2 missed tools/splendorust_future_pause_20261122/__init__.py) and every string constant that
  names a module (__import__, importlib and -m targets, module tables). Strings naming no existing module are
  listed as unresolved (for example the not-yet-built cycle-3 training worker);
- cycle 2 seeded the v3 orchestration while it ran v4; here the seeds are the modules that run;
- require_candidate_sources(): every stage binds every top-level module of both cycle-3 packages at its current
  bytes, and carries no qualification_prefix. The copied execution.validate_stage calls it (declared bridge edit);
- check_stage_outputs(): every output path the stage writes must be publishable by its writer (root publish
  allowlist, collector safe_path), refusing a path outside (the recovery R1 failure).
Runtime inputs are re-hashed from the RES3 freeze's absolute worker inputs, the interpreter pinned, and any drift is
recorded as runtime_rebindings, as in cycle 2.
"""
import ast
import hashlib
from pathlib import Path
import re
import sys

from . import common as c, bridge
from tools.splendorust_future_pause_20261122.receipts import _path_parts

PREVIOUS_FREEZE = 'outputs/splendorust_live4096_resume3_20261123_01/freeze.json'
GAMES3 = 'outputs/splendorust_cycle3_collection_20261206_01'
GUARD = 'tools/future_training_rules_20261021.py'
R2_CHECKPOINT = 'tools/splendorust_cycle2_live_recovery_20261201/checkpoint.py'
CONTROLLER_CPUS = [12, 13, 14, 15, 16, 17, 18, 19]
MODULE_NAME = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)+\.?$')


# ---------------------------------------------------------------- the packages' own candidate sources

def package_modules():
    return sorted(p for folder in bridge.PACKAGES.values() for p in (c.ROOT / folder).glob('*.py'))


def candidate_sources():
    return [c.artifact(p) for p in package_modules()]


def require_candidate_sources(stage):
    c.require(type(stage) is dict and 'qualification_prefix' not in stage, 'Cycle-3 stages carry no qualification prefix')
    c.require(type(stage.get('sources')) is list, 'Complete frozen stage source closure')
    indexed = {item['path']: item for item in stage['sources']}
    c.require(all(indexed.get(item['path']) == item for item in candidate_sources()),
              'Stage must bind every module of both cycle-3 packages at its current bytes')


# ---------------------------------------------------------------- source seeds and closure

def source_seeds():
    seeds = set(package_modules())
    seeds |= {c.ROOT / path for path in bridge.IMPORTED_UNCHANGED}
    seeds |= {c.ROOT / R2_CHECKPOINT, c.ROOT / GUARD}
    return sorted(seeds)


def resolve_module(module):
    module = module.rstrip('.')
    for base in (c.ROOT, c.ROOT / 'src'):
        target = base.joinpath(*module.split('.'))
        for candidate in (target.with_suffix('.py'), target / '__init__.py'):
            if candidate.is_file():
                return candidate.resolve()
    return None


def source_closure(seeds):
    """(sorted files, sorted unresolved tools.* strings) for the seeds' complete local module closure."""
    root = c.ROOT.resolve()
    pending = [Path(s).resolve() for s in seeds]
    seen, unresolved = set(), set()
    while pending:
        path = pending.pop()
        if path in seen:
            continue
        seen.add(path)
        for parent in path.parents:
            if parent == root or not parent.is_relative_to(root):
                break
            init = parent / '__init__.py'
            if init.is_file() and init.resolve() not in seen:
                pending.append(init.resolve())
        relative = path.relative_to(root).with_suffix('').parts
        if relative[0] == 'src':
            relative = relative[1:]
        package = list(relative[:-1])
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8-sig'))):
            modules = []
            if isinstance(node, ast.Import):
                modules = [x.name for x in node.names]
            elif isinstance(node, ast.ImportFrom):
                prefix = package[:len(package) - node.level + 1] if node.level else []
                base = '.'.join(prefix + ([node.module] if node.module else []))
                modules = [base] + [base + '.' + x.name for x in node.names if x.name != '*']
            elif isinstance(node, ast.Constant) and type(node.value) is str and MODULE_NAME.match(node.value):
                found = resolve_module(node.value)
                if found is None and node.value.startswith('tools.'):
                    unresolved.add(node.value)
                modules = [node.value] if found else []
            for module in modules:
                found = resolve_module(module)
                if found and found not in seen:
                    pending.append(found)
    return sorted(seen), sorted(unresolved)


# ---------------------------------------------------------------- inventory and contracts

def unique(items):
    values = {}
    for item in items:
        c.require(values.setdefault(item['path'], item) == item, 'Consistent complete source/runtime binding')
    return sorted(values.values(), key=lambda x: x['path'])


def runtime_artifact(path):
    """Used only for exact previously enumerated external runtime paths."""
    path = Path(path).absolute()
    with path.open('rb') as stream:
        value = hashlib.file_digest(stream, 'sha256').hexdigest()
    return dict(path=str(path), bytes=path.stat().st_size, sha256=value)


def inventory(plan_item, *, previous_freeze=None):
    previous = c.read(c.ROOT / (previous_freeze or PREVIOUS_FREEZE))
    external, local, rebindings = [], [], []
    for item in previous['worker_inputs']:
        if Path(item['path']).is_absolute():
            current = runtime_artifact(item['path'])
            external.append(current)
            if current != item:
                rebindings.append(dict(prior=item, current=current))
        else:
            c.verify(item)
            local.append(item)
    seeds = source_seeds()
    files, unresolved = source_closure(seeds)
    local += [c.artifact(p) for p in files]
    plan = c.read(c.resolve(plan_item))
    c.verify(plan_item)
    local += plan['source_inputs']
    c.require(any(Path(x['path']).absolute() == Path(sys.executable).absolute() for x in external),
              'Pinned actual interpreter')
    result = dict(schema='cycle3_stage_inventory_v1', plan=plan_item,
                  seeds=[Path(p).resolve().relative_to(c.ROOT.resolve()).as_posix() for p in seeds],
                  sources=unique(local), runtime_inputs=unique(external), runtime_rebindings=rebindings,
                  unresolved_module_strings=unresolved, previous_freeze=c.artifact(c.ROOT / (previous_freeze or PREVIOUS_FREEZE)))
    require_candidate_sources(result)
    return result


def collection_modes():
    def mode(name, model, seconds, cpus):
        return dict(component='collection', mode=name, model=model, seconds=seconds, cpus=cpus)
    return [mode('qualification', True, 3 * 3600., list(CONTROLLER_CPUS)),
            mode('collect', True, 3 * 3600., list(CONTROLLER_CPUS)),
            mode('replay', True, 3 * 3600., [8]), mode('audit', False, 3 * 3600., [8]),
            mode('acceptance', False, 24 * 3600., [8]),
            dict(component='fixture', mode='fixture_success', model=False, seconds=120., cpus=[2])]


def collection_contract(implementation, inventory, *, purpose, plan_item=None):
    c.require(purpose in ('qualification', 'scientific'), 'Declared stage purpose')
    contract = dict(schema='cycle2_stage_freeze_v1', purpose=purpose, plan=plan_item or c.artifact(c.PLAN),
                    implementation_plan=implementation, sources=inventory['sources'],
                    runtime_inputs=inventory['runtime_inputs'], runtime_rebindings=inventory['runtime_rebindings'],
                    allowed_modes=collection_modes(), cacheable_modes=['audit'],
                    driver_operations=['collection_qualification', 'detached_fixture'] if purpose == 'qualification'
                    else ['collection'],
                    controller_cpus=list(CONTROLLER_CPUS), original_clocks_required=True,
                    stage_seconds=12 * 3600 if purpose == 'qualification' else 216 * 3600,
                    observed_exit_required=True, automatic_retries=0)
    require_candidate_sources(contract)
    return contract


def prepare_collection(folder, *, purpose='qualification', cpus=(0, 2, 4, 6), seed_registry=None):
    from tools.splendorust_cycle3_collection_20261206 import preparation
    folder = Path(folder).absolute()
    c.require(not folder.exists(), 'Exclusive collection preparation version')
    check_stage_outputs(folder)
    plan_item = c.artifact(c.PLAN)
    sources = inventory(plan_item)
    source_item = c.publish(folder / 'inventory.json', sources)
    registry = seed_registry or c.artifact(c.PREP / 'reservation01/binding.json')
    implementation = preparation.prepare(plan_item, worker_inputs=unique(sources['sources'] + sources['runtime_inputs']),
                                         cpus=list(cpus), seed_registry=registry, folder=folder / 'effective')
    contract = collection_contract(implementation, sources, purpose=purpose, plan_item=plan_item)
    item = c.publish(folder / (purpose + '_contract.json'), contract)
    return dict(inventory=source_item, implementation_plan=implementation, contract=item)


def freeze_contract(contract_item, review_item, destination):
    c.verify(contract_item)
    c.verify(review_item)
    contract, review = c.read(c.resolve(contract_item)), c.read(c.resolve(review_item))
    c.require(review['approved'] is True and review['blocking_findings'] == []
              and review['stage_contract_sha256'] == c.digest(contract), 'Exact independent stage contract approval')
    require_candidate_sources(contract)
    for item in contract['sources']:
        c.verify(item)
    check_publishable([('root', Path(destination).absolute())])
    return c.publish(destination, {**contract, 'independent_review': review_item})


# ---------------------------------------------------------------- output paths

def root_publishable(path):
    """The root publisher's boundary (common.publish), checked without writing."""
    path = Path(path).absolute()
    c.require(path.is_relative_to(c.ROOT), 'Workspace output path: ' + str(path))
    _path_parts(path.relative_to(c.ROOT).as_posix())
    allowed = (c.OUT, c.PREP, c.ROOT / GAMES3)
    c.require(any(path.is_relative_to(p) for p in allowed), 'New evidence boundary: ' + path.relative_to(c.ROOT).as_posix())
    return path


def collector_publishable(path):
    from tools.splendorust_cycle3_collection_20261206 import common as collector
    try:
        return collector.safe_path(Path(path).absolute(), output=True)
    except ValueError as error:
        raise ValueError(str(error) + ': ' + Path(path).absolute().relative_to(c.ROOT).as_posix()) from error


def check_publishable(rows):
    checked = []
    for writer, path in rows:
        c.require(writer in ('root', 'collector', 'both'), 'Declared writer')
        if writer in ('root', 'both'):
            root_publishable(path)
        if writer in ('collector', 'both'):
            collector_publishable(path)
        checked.append(dict(writer=writer, path=Path(path).absolute().relative_to(c.ROOT).as_posix()))
    return checked


def stage_output_paths(driver_root):
    """Representative files under every root a cycle-3 collection stage writes, with their writers."""
    driver_root = Path(driver_root).absolute()
    games = c.ROOT / GAMES3
    return [('root', c.OUT / 'plan.json'), ('root', c.OUT / 'cycle_clock.json'),
            ('root', c.OUT / 'cycle_boot_identity.json'),
            ('root', c.PREP / 'reservation01' / 'binding.json'), ('root', c.PREP / 'reviews' / 'review01.json'),
            ('both', c.PREP / 'collection' / 'prepared01' / 'effective' / 'implementation_plan.json'),
            ('root', c.PREP / 'collection' / 'scientific_freeze01.json'),
            ('root', driver_root / 'driver_request.json'), ('root', driver_root / 'observed_driver_exit.json'),
            ('both', driver_root / 'phases' / 'c000_collect' / 'worker' / 'result.json'),
            ('both', games / 'cells' / 'c000' / 'games' / 'train_0000' / 'game.json'),
            ('both', games / 'engineering01' / 'cell' / 'games' / 'engineering_0000' / 'game.json')]


def check_stage_outputs(driver_root):
    return check_publishable(stage_output_paths(driver_root))
