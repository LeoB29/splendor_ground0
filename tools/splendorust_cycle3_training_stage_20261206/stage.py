"""Cycle-3 training stages: inventory, the 12 training modes, contracts, output paths, freezes, owned qualification.

Design B.6 (stage.py), C.2 steps 4-8, F11, F13, F14. Modelled on the frozen tools/splendorust_cycle3_20261206/
collection_stage.py (prepare, freeze, prepare_scientific, freeze_scientific) and the cycle-2 training freezes
(P2/downstream_c201_01/training/qualification_freeze.json and scientific_freeze.json: 12 allowed modes, controller CPUs
12-19, no cacheable modes, 43200 s versus 172800 s, driver operations [] versus ['training']).

- inventory(): the frozen sp.inventory (R3/C3 seeds, so TR3 enters through the R3 module-table string once it exists),
  which must leave no unresolved module string, plus this package's own closure; the whole rendered TR3 must be bound.
- training_contract(): the cycle-2 contract shape plus three bound records: the GL3/TR3 package review, the collection
  admission and the source-bridge record written by cli.render.
- check_outputs(): every path the training stages write, by writer: root-written (sp.root_publishable: P3, P3/cycle,
  G3) and trainer-written (TR3 common.destination: its OUTPUT and PREPARATION roots), refusing anything outside.
- The scientific contract is the qualification stage that actually ran with only purpose, driver operation and stage
  clock changed, plus the qualification freeze, exit, result and independent closeout (the collection's route).
No model work here; qualify() starts the one owned qualification phase through the frozen R3 executor.
"""
import importlib
from pathlib import Path

from tools.splendorust_cycle3_20261206 import (collection_stage as cs, common as c, cycle_clock, execution,
                                               stage_preparation as sp)
from tools.splendorust_future_pause_20261122.receipts import _path_parts
from . import admission, bridge

CONTROLLER_CPUS = list(sp.CONTROLLER_CPUS)
QUALIFICATION_SECONDS = 12 * 3600          # cycle-2 qualification stage clock
SCIENTIFIC_SECONDS = 48 * 3600             # plan limits.phase_seconds.training (F11)
MODEL_CPU, OTHER_CPU = 0, 8
PHASE_SECONDS, QUALIFICATION_PHASE_SECONDS = 43200., 14400.
PREPARED = 'training/prepared01'
REVIEW_SCHEMA = cs.REVIEW_SCHEMA
QUALIFICATION_REVIEW = 'reviews/training_qualification_contract01.json'
QUALIFICATION_FREEZE = 'training/qualification_freeze01.json'
QUALIFICATION_ROOT = 'training/actual_qualification01'
QUALIFICATION_CLOSEOUT = 'reviews/training_qualification01_closeout.json'
QUALIFICATION_CLOSEOUT_SCHEMA = 'cycle3_independent_training_qualification_closeout_v1'
SCIENTIFIC_CONTRACT = 'training/scientific_contract01.json'
SCIENTIFIC_REVIEW = 'reviews/training_scientific_contract01.json'
SCIENTIFIC_FREEZE = 'training/scientific_freeze01.json'
DRIVER_ROOT = 'training/scientific_driver01'
PACKAGE_REVIEW = 'reviews/training_package02.json'        # the next review; the stage binds whichever is passed
REFUSED_PACKAGE_REVIEWS = ('reviews/training_package01.json',)  # review 01 FAILED (B1, sha 123409c9...): evidence only
PACKAGE_REVIEW_SCHEMA = 'cycle3_independent_training_package_review_v1'
SOURCE_BRIDGE = 'training/source_bridge01.json'
SOURCE_BRIDGE_SCHEMA = 'cycle3_training_source_bridge_record_v1'
EXTRA = ('training_package_review', 'collection_admission', 'training_source_bridge')
BINDINGS = ('training_qualification_freeze', 'training_qualification_exit', 'training_qualification_result',
            'training_qualification_closeout')
SCIENTIFIC_ONLY = ('purpose', 'stage_seconds', 'driver_operations', 'independent_review') + BINDINGS
COLLECTION_QUALIFICATION_EXIT = 'collection/actual_qualification01/phases/counterexamples/observed_exit.json'
ENGINEERING_GAMES = 'engineering01/cell/games'              # under G3
MODES = ('qualification', 'cache_train', 'audit_train', 'fit_r0', 'fit_r1', 'fit_audit_r0', 'fit_audit_r1',
         'commit', 'cache_assessment', 'audit_assessment', 'offline', 'offline_audit')
MODEL_MODES = ('qualification', 'fit_r0', 'fit_r1', 'offline')


def rel(path):
    return Path(path).absolute().relative_to(c.ROOT).as_posix()


def item_of(relative):
    return c.artifact(c.ROOT / relative)


def trainer(name='common'):
    """A TR3 module at its forced path (only after cli.render; refuses before)."""
    c.require((c.ROOT / bridge.PACKAGE / '__init__.py').is_file(), 'TR3 is rendered (cli render) before this step')
    return importlib.import_module(bridge.MODULE + '.' + name)


# ---------------------------------------------------------------- modes

def training_modes():
    """The 12 rows of the cycle-2 training freezes, in their order: model modes on CPU 0, others on CPU 8."""
    def mode(name):
        model = name in MODEL_MODES
        seconds = QUALIFICATION_PHASE_SECONDS if name == 'qualification' else PHASE_SECONDS
        return dict(component='training', mode=name, model=model, seconds=seconds,
                    cpus=[MODEL_CPU if model else OTHER_CPU])
    return [mode(name) for name in MODES]


def mode_spec(stage, name):
    rows = [x for x in stage['allowed_modes'] if x['component'] == 'training' and x['mode'] == name]
    c.require(len(rows) == 1, 'One frozen execution contract per mode')
    return rows[0]


# ---------------------------------------------------------------- output paths (R1 lesson)

def trainer_publishable(path, *, output=None, preparation=None):
    """TR3 common.destination's rule, checked without creating anything."""
    output = bridge.TRAINER_OUTPUT if output is None else output
    preparation = bridge.TRAINER_PREPARATION if preparation is None else preparation
    path = Path(path).absolute()
    c.require(path.is_relative_to(c.ROOT), 'Workspace output path: ' + str(path))
    name = path.relative_to(c.ROOT).as_posix()
    _path_parts(name)
    c.require(any(name.startswith(prefix + '/') for prefix in (output, preparation)),
              'New training/preparation output only: ' + name)
    return path


def check_trainer_roots(output, preparation):
    """TR3's two roots are exactly the allowlisted ones: the separate OUTPUT (F14) and P3/training, whose phase
    folders the root publisher also accepts."""
    c.require(output == bridge.TRAINER_OUTPUT and preparation == bridge.TRAINER_PREPARATION,
              'TR3 OUTPUT and PREPARATION are the allowlisted cycle-3 training roots')
    sp.root_publishable(c.ROOT / preparation / 'phase' / 'request.json')
    c.require(not (c.ROOT / output).is_relative_to(c.PREP) and not (c.ROOT / output).is_relative_to(c.ROOT / sp.GAMES3),
              'The trainer OUTPUT is a separate root (F14)')
    return dict(output=output, preparation=preparation)


def stage_output_paths(driver_root):
    driver_root = Path(driver_root).absolute()
    training = c.PREP / 'training'
    qualification = c.PREP / QUALIFICATION_ROOT
    return [('root', c.PREP / admission.DESTINATION), ('root', c.PREP / SOURCE_BRIDGE),
            ('root', c.PREP / PREPARED / 'inventory.json'), ('root', c.PREP / PREPARED / 'result.json'),
            ('root', c.PREP / QUALIFICATION_FREEZE), ('root', c.PREP / SCIENTIFIC_CONTRACT),
            ('root', c.PREP / SCIENTIFIC_FREEZE), ('root', c.PREP / QUALIFICATION_REVIEW),
            ('root', qualification / 'request.json'), ('root', qualification / 'observed_exit.json'),
            ('trainer', qualification / 'worker' / 'qualification.json'),
            ('root', driver_root / 'phase_clock.json'), ('root', driver_root / 'driver_request.json'),
            ('root', driver_root / 'observed_driver_exit.json'), ('root', driver_root / 'original_release.json'),
            ('root', driver_root / 'phases' / 'fit_r0' / 'observed_exit.json'),
            ('trainer', driver_root / 'phases' / 'fit_r0' / 'worker' / 'fit_result.json'),
            ('trainer', driver_root / 'phases' / 'offline_evaluation' / 'worker' / 'predictions' / 'cycle3_r0.jsonl'),
            ('trainer', c.ROOT / bridge.TRAINER_OUTPUT / 'assessment_opened.json'),
            ('trainer', training / 'same_training01' / 'order.u32le'),
            ('root', training / 'training_check.json')]


def check_outputs(driver_root, *, output=None, preparation=None):
    checked = []
    for writer, path in stage_output_paths(driver_root):
        c.require(writer in ('root', 'trainer'), 'Declared writer')
        if writer == 'root':
            sp.root_publishable(path)
        else:
            trainer_publishable(path, output=output, preparation=preparation)
        checked.append(dict(writer=writer, path=rel(path)))
    return checked


# ---------------------------------------------------------------- inventory and contracts

def tr3_sources():
    return [c.artifact(c.ROOT / bridge.PACKAGE / name) for name in sorted(bridge.ORIGINALS)]


def gl3_closure():
    seeds = sorted((c.ROOT / bridge.GL3).glob('*.py'))
    files, unresolved = sp.source_closure(seeds)
    c.require(unresolved == [], 'Every module string of the training glue resolves')
    return [c.artifact(p) for p in files], [rel(p) for p in seeds]


def inventory(plan_item, *, previous_freeze=None):
    value = sp.inventory(plan_item, previous_freeze=previous_freeze)
    c.require(value['unresolved_module_strings'] == [],
              'No unresolved module string: the R3 training worker resolves to the rendered TR3')
    glue, seeds = gl3_closure()
    sources = sp.unique(value['sources'] + glue)
    tr3 = tr3_sources()
    c.require(all(x in sources for x in tr3), 'The whole rendered TR3 is bound')
    c.require([x['sha256'] for x in tr3] == [bridge._sha(bridge.render(n)) for n in sorted(bridge.ORIGINALS)],
              'Bound TR3 equals the declared render')
    return dict(value, schema='cycle3_training_stage_inventory_v1', sources=sources, glue_seeds=seeds, tr3=tr3)


def training_contract(implementation, inventory_value, *, purpose, plan_item, package_review, collection_admission,
                      source_bridge):
    c.require(purpose in ('qualification', 'scientific'), 'Declared stage purpose')
    contract = dict(schema='cycle2_stage_freeze_v1', purpose=purpose, plan=plan_item,
                    implementation_plan=implementation, sources=inventory_value['sources'],
                    runtime_inputs=inventory_value['runtime_inputs'],
                    runtime_rebindings=inventory_value['runtime_rebindings'],
                    allowed_modes=training_modes(), cacheable_modes=[],
                    driver_operations=[] if purpose == 'qualification' else ['training'],
                    controller_cpus=list(CONTROLLER_CPUS), original_clocks_required=True,
                    stage_seconds=QUALIFICATION_SECONDS if purpose == 'qualification' else SCIENTIFIC_SECONDS,
                    observed_exit_required=True, automatic_retries=0,
                    training_package_review=package_review, collection_admission=collection_admission,
                    training_source_bridge=source_bridge)
    sp.require_candidate_sources(contract)
    return contract


def check_package_review(review_item):
    """The independent GL3/TR3 package review (C.1): every GL3 file and every rendered TR3 file, byte for byte."""
    c.require(review_item['path'] not in [rel(c.PREP / x) for x in REFUSED_PACKAGE_REVIEWS],
              'Package review 01 failed (B1); only a later passed review binds the training stages')
    review = execution.read_bound(review_item)
    c.require(c.resolve(review_item).parent == c.PREP / 'reviews' and review.get('schema') == PACKAGE_REVIEW_SCHEMA
              and review.get('status') == 'passed' and review.get('approved') is True
              and review.get('blocking_findings') == [], 'Independent passed training package review')
    c.require(review['package_files'] == bridge.package_files(c.ROOT), 'Training glue unchanged since its review')
    c.require(review['tr3_rendered'] == {n: bridge._sha(bridge.render(n)) for n in sorted(bridge.ORIGINALS)},
              'TR3 render unchanged since its review')
    return review


def check_source_bridge(bridge_item):
    value = execution.read_bound(bridge_item)
    c.require(c.resolve(bridge_item) == c.PREP / SOURCE_BRIDGE and value.get('schema') == SOURCE_BRIDGE_SCHEMA
              and value['verify'] == bridge.summary(bridge.verify(c.ROOT)), 'TR3 at its forced path equals the render')
    return value


def check_extra(contract):
    admission.check(contract['collection_admission'])
    check_package_review(contract['training_package_review'])
    check_source_bridge(contract['training_source_bridge'])


def implementation_for(admitted, inventory_value, implementation=None):
    """F13: the scientific collection stage's implementation plan if TR3 accepts it (or an explicit derived plan)."""
    item = implementation or admitted['implementation_plan']
    plan = execution.read_bound(item)
    trainer().validate_plan(plan)
    probe = dict(implementation_plan=item, sources=inventory_value['sources'],
                 runtime_inputs=inventory_value['runtime_inputs'], allowed_modes=training_modes())
    execution.effective_plan(probe, c.read(c.PLAN))
    return item


def prepare(admission_item, package_review_item, *, folder=None, implementation=None, previous_freeze=None):
    """Inventory, implementation plan and the qualification contract (C.2 step 4)."""
    admitted = admission.check(admission_item)
    check_package_review(package_review_item)
    bridge_item = c.artifact(c.PREP / SOURCE_BRIDGE)
    check_source_bridge(bridge_item)
    tr3 = trainer()
    check_trainer_roots(tr3.OUTPUT, tr3.PREPARATION)
    folder = c.PREP / (folder or PREPARED)
    c.require(not folder.exists(), 'Exclusive training preparation version')
    check_outputs(c.PREP / DRIVER_ROOT, output=tr3.OUTPUT, preparation=tr3.PREPARATION)
    plan_item = c.artifact(c.PLAN)
    sources = inventory(plan_item, previous_freeze=previous_freeze)
    implementation = implementation_for(admitted, sources, implementation)
    contract = training_contract(implementation, sources, purpose='qualification', plan_item=plan_item,
                                 package_review=package_review_item, collection_admission=admission_item,
                                 source_bridge=bridge_item)
    source_item = c.publish(folder / 'inventory.json', sources)
    item = c.publish(folder / 'qualification_contract.json', contract)
    return c.publish(folder / 'result.json', dict(
        schema='cycle3_training_preparation_v1', purpose='qualification', plan=plan_item, inventory=source_item,
        implementation_plan=implementation, contract=item, stage_contract_sha256=c.digest(contract),
        source_counts=dict(local=len(contract['sources']), external_runtime=len(contract['runtime_inputs']),
                           runtime_rebindings=len(contract['runtime_rebindings'])),
        unresolved_module_strings=sources['unresolved_module_strings'],
        review=dict(destination=rel(c.PREP / QUALIFICATION_REVIEW), schema=REVIEW_SCHEMA,
                    required=dict(approved=True, blocking_findings=[], status='passed', stage_contract=item,
                                  stage_contract_sha256=c.digest(contract), accepted_exit_handling_F2=True)),
        freeze_destination=rel(c.PREP / QUALIFICATION_FREEZE)))


def freeze(contract_item, review_item, destination=None):
    contract = execution.read_bound(contract_item)
    c.require(contract['purpose'] == 'qualification' and contract['allowed_modes'] == training_modes()
              and contract['driver_operations'] == [] and contract['stage_seconds'] == QUALIFICATION_SECONDS
              and all(k in contract for k in EXTRA), 'Training qualification contract')
    cs.contract_review(review_item, contract_item)
    check_extra(contract)
    frozen = sp.freeze_contract(contract_item, review_item, c.PREP / (destination or QUALIFICATION_FREEZE))
    execution.validate_stage(frozen, c.artifact(c.PLAN))
    return frozen


# ---------------------------------------------------------------- owned qualification (C.2 step 6)

def qualification_inputs():
    from tools.splendorust_cycle3_collection_20261206 import schedule
    specs = schedule.engineering()
    c.require([s['game_id'] for s in specs] == [f'engineering_{i:04d}' for i in range(4)], 'Four excluded engineering games')
    games = c.ROOT / sp.GAMES3 / ENGINEERING_GAMES
    return dict(collection_qualification_exit=c.artifact(c.PREP / COLLECTION_QUALIFICATION_EXIT),
                engineering_games=[dict(spec=s, document=c.artifact(games / s['game_id'] / 'game.json')) for s in specs])


def require_launchable_shell():
    """Review 01 N4: the owned phase runs under its own Job; refuse a shell inside a Job without breakaway (the tool
    shell) before anything is written, as cli.launch_request does."""
    shell = cs.shell_job()
    c.require(shell['can_launch'], "This shell is inside a Windows Job without breakaway; run it from the user's "
                                   'Terminal tab (nothing was written)')
    return shell


def qualify(stage_item, *, root=None):
    require_launchable_shell()
    plan_item = c.artifact(c.PLAN)
    stage = execution.validate_stage(stage_item, plan_item)
    c.require(stage['purpose'] == 'qualification' and stage['allowed_modes'] == training_modes()
              and all(k in stage for k in EXTRA), 'Frozen training qualification stage')
    check_extra(stage)
    folder = c.PREP / (root or QUALIFICATION_ROOT)
    c.require(not folder.exists(), 'Unique qualification attempt; preserve prior failures')
    sp.root_publishable(folder / 'request.json')
    trainer_publishable(folder / 'worker' / 'qualification.json')
    release = cycle_clock.release()
    return execution.run_stage(folder, plan_item=plan_item, stage_item=stage_item, release=release,
                               inputs=qualification_inputs(), **{k: v for k, v in mode_spec(stage, 'qualification').items()})


def check_qualification(exit_item, qualification_stage_item=None):
    """The owned training qualification passed under a frozen qualification stage."""
    outer = execution.validate_exit(execution.read_bound(exit_item))
    request = execution.read_bound(outer['request'])
    c.require(request['component'] == 'training' and request['mode'] == 'qualification'
              and (qualification_stage_item is None or request['stage'] == qualification_stage_item),
              'Actual owned training qualification under this qualification freeze')
    stage = execution.read_bound(request['stage'])
    c.require(stage['purpose'] == 'qualification', 'A qualification stage')
    c.require(type(outer['payload']) is dict and set(outer['payload']) == {'result'}, 'Exact trainer result projection')
    result_item = outer['payload']['result']
    inner = execution.read_bound(result_item)
    c.require(inner['schema'] == 'cycle2_training_qualification_v1' and inner['status'] == 'passed'
              and inner['optimizer_calls'] == 16 and inner['scientific_optimizer_calls'] == 0
              and inner['assessment_records_read'] == 0 and inner['production_fit_launched'] is False
              and inner['full_and_partial_batches_exact'] is True
              and inner['actual_production_cache_and_batch_checked'] is True
              and inner['old_optimizer_or_rng_restored_as_initializer'] is False
              and inner['initializer_weights_sha256'] == bridge.PARENT_WEIGHTS
              and all(inner[k] == v for k, v in c.IDENTITY.items())
              and inner['collection_qualification_exit'] == request['inputs']['collection_qualification_exit'],
              'Passed actual training qualification from the cycle2_r0 parent')
    return request, result_item, inner


def qualification_closeout_template(exit_item):
    request, result_item, _ = check_qualification(exit_item)
    return dict(destination=rel(c.PREP / QUALIFICATION_CLOSEOUT), schema=QUALIFICATION_CLOSEOUT_SCHEMA,
                required=dict(schema=QUALIFICATION_CLOSEOUT_SCHEMA, status='passed', approved=True, blocking_findings=[],
                              qualification_exit=exit_item, qualification_result=result_item,
                              qualification_stage=request['stage']))


def check_qualification_closeout(closeout_item, exit_item, result_item, stage_item):
    """Review 01 N5: the closeout covers this exit, its result AND the frozen qualification stage it ran under; the
    exit is re-validated under that stage and the stage is a frozen training qualification stage."""
    closeout = execution.read_bound(closeout_item)
    c.require(c.resolve(closeout_item).parent == c.PREP / 'reviews' and closeout.get('schema') == QUALIFICATION_CLOSEOUT_SCHEMA
              and closeout.get('status') == 'passed' and closeout.get('approved') is True
              and closeout.get('blocking_findings') == [] and closeout.get('qualification_exit') == exit_item
              and closeout.get('qualification_result') == result_item
              and closeout.get('qualification_stage') == stage_item, 'Independent closeout of this exact qualification')
    _, checked_result, _ = check_qualification(exit_item, stage_item)
    c.require(checked_result == result_item, 'The closeout covers the result of this qualification exit')
    qualified = execution.validate_stage(stage_item, c.artifact(c.PLAN))
    c.require(qualified['purpose'] == 'qualification' and qualified['allowed_modes'] == training_modes()
              and qualified['driver_operations'] == [], 'The closeout covers a frozen training qualification stage')
    return closeout


# ---------------------------------------------------------------- the scientific stage (C.2 step 8)

def same_stage(qualified, scientific):
    """The qualified and scientific stages differ only in purpose, clock, operation, review and the bindings."""
    keys = set(qualified) | set(scientific)
    changed = sorted(k for k in keys if qualified.get(k) != scientific.get(k))
    c.require(set(changed) <= set(SCIENTIFIC_ONLY), 'Qualified and scientific stages differ only in ' + str(changed))
    for key in ('implementation_plan', 'sources', 'runtime_inputs', 'runtime_rebindings', 'allowed_modes'):
        c.require(key in qualified and qualified[key] == scientific[key], 'Same qualified trainer: ' + key)
    return changed


def prepare_scientific(exit_item, closeout_item, destination=None):
    request, result_item, _ = check_qualification(exit_item)
    plan_item = c.artifact(c.PLAN)
    qualified = execution.validate_stage(request['stage'], plan_item)
    c.require(qualified['purpose'] == 'qualification' and qualified['allowed_modes'] == training_modes(),
              'Exact training qualification stage')
    c.require(request['release'] == cycle_clock.release(), 'Qualification ran under the same original cycle clock and boot')
    check_qualification_closeout(closeout_item, exit_item, result_item, request['stage'])
    check_extra(qualified)
    unchanged = {k: v for k, v in qualified.items() if k != 'independent_review'}
    contract = dict(unchanged, purpose='scientific', driver_operations=['training'], stage_seconds=SCIENTIFIC_SECONDS,
                    training_qualification_freeze=request['stage'], training_qualification_exit=exit_item,
                    training_qualification_result=result_item, training_qualification_closeout=closeout_item)
    same_stage(qualified, contract)
    sp.require_candidate_sources(contract)
    item = c.publish(c.PREP / (destination or SCIENTIFIC_CONTRACT), contract)
    return dict(contract=item, stage_contract_sha256=c.digest(contract),
                review=dict(destination=rel(c.PREP / SCIENTIFIC_REVIEW), schema=REVIEW_SCHEMA,
                            required=dict(approved=True, blocking_findings=[], status='passed', stage_contract=item,
                                          stage_contract_sha256=c.digest(contract), production_launch_approved=True,
                                          qualification_exit=exit_item, qualification_closeout=closeout_item)),
                freeze_destination=rel(c.PREP / SCIENTIFIC_FREEZE))


def freeze_scientific(contract_item, review_item, destination=None):
    contract = execution.read_bound(contract_item)
    c.require(contract['purpose'] == 'scientific' and contract['driver_operations'] == ['training']
              and contract['stage_seconds'] == SCIENTIFIC_SECONDS and all(k in contract for k in BINDINGS + EXTRA),
              'Training scientific contract')
    review = cs.contract_review(review_item, contract_item)
    c.require(review.get('production_launch_approved') is True
              and review.get('qualification_exit') == contract['training_qualification_exit']
              and review.get('qualification_closeout') == contract['training_qualification_closeout'],
              'Independent production approval of this exact training contract')
    for key in BINDINGS:
        c.verify(contract[key])
    check_extra(contract)
    frozen = sp.freeze_contract(contract_item, review_item, c.PREP / (destination or SCIENTIFIC_FREEZE))
    execution.validate_stage(frozen, c.artifact(c.PLAN))
    return frozen
