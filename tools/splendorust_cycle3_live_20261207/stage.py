"""LV3 stage glue (new module, 7 Dec 2026): package review pin, implementation plan, contract, freeze, driver request,
hash-pinned launch, output-path and CPU checks. Nothing here plays a game or loads a model by itself; prepare() runs the
copied R2 preparation (model export and profiles, byte-only) on the admitted commitment.

Two stage kinds share every byte of route code:
  shakedown   plan carries `shakedown` (route.shakedown_binding), purpose 'shakedown', operation 'live_shakedown',
              24 h stage cap; prepared in PREP3/live/shakedown_preparedNN, driven from PREP3/live/shakedown_driverNN;
  scientific  R2's geometry, purpose 'scientific', operation 'live', the unchanged 168 h cap; PREP3/live/preparedNN and
              PREP3/live/scientific_driverNN. Its driver request needs a passed shakedown self-check, the independent
              shakedown closeout, the same route code as the shaken-down stage, and enough time before the model ceiling.

Implementation plan (preparation_v2.prepare, as cycle 2's): the cycle-3 plan, the admitted TR3 commitment, the worker
inputs (R2's accepted worker inputs, local ones verified and runtime ones re-hashed with rebindings recorded as R3 does,
plus the LV3 import closure and the R3 plan sources), the schedule (R3 reservation or the shakedown schedule), the
cycle2_r0 golden decisions (R2's own actual qualification on the two parity roots), R2's graph-parity plan, the LV3
execution authority, and the `cycle3_live` binding (A0, CPU map, bridge record, admission, package review).
"""
from pathlib import Path
import re
import sys
import time

from tools.splendorust_cycle3_20261206 import common as c
from . import admission, bridge, route
from . import common as live

LV3 = c.ROOT / bridge.PACKAGE
TR3 = 'tools/splendorust_cycle3_training_20261206'
GUARD = 'tools/future_training_rules_20261021.py'
_P2R = 'outputs/splendorust_cycle2_preparation_20261125_01/live_recovery_20261201/'
R2_PLAN = dict(path=_P2R + 'prepared02/implementation_plan.json', bytes=1550275,
               sha256='d40a55b6b3a4d3c9919cf1b43e9134097b10ac42a34d95a4c27bc42f91ae406b')
R2_FREEZE = dict(path=_P2R + 'prepared02/scientific_freeze.json', bytes=531516,
                 sha256='1d23f81cb88527d6a3d8715ae982d993ae7692a9ae7148ada963187d9ddbb657')
_QUAL = _P2R + 'scientific_driver02/work/phases/actual_endpoints/worker/live/services/life_0000/transport/'
# cycle2_r0's own decisions on the two saved parity roots in R2's actual endpoint qualification (request 14 = root
# g1143_p000010, 17 = g1103_p000025; search player, telemetry on), the same kind of record R2 bound for larger_r0.
GOLDENS = {
    'g1143_p000010': dict(path=_QUAL + 'request-00000014.json.gz', bytes=112757,
                          sha256='81b0da9ca8332dcfe3cd79ee6d415f094188cf9b23941e1ec35c302fc26bbe59'),
    'g1103_p000025': dict(path=_QUAL + 'request-00000017.json.gz', bytes=113107,
                          sha256='4f285946370756fc2f8539b7b7edacaf7431e0df987b72afad9ce8ae3511d558'),
}
GRAPH_PARITY = dict(path='outputs/splendorust_inference_opt_20261025_01/graph_parity_plan.json', bytes=201651,
                    sha256='18db6deb4d3e006b8bf4ce56eb31533e3943c39fccf474454da9089cf9f90f77')
PACKAGE_REVIEW = 'reviews/live_package01.json'                  # relative to PREP3; the package pin
SHAKEDOWN_CLOSEOUT = 'reviews/live_shakedown_closeout01.json'   # relative to PREP3; independent shakedown review
PACKAGE_REVIEW_SCHEMA = 'cycle3_live_package_review_v1'
SHAKEDOWN_CLOSEOUT_SCHEMA = 'cycle3_live_shakedown_closeout_v1'
KINDS = dict(scientific=dict(folder='prepared', driver='scientific_driver', operation='live', seconds=168 * 3600),
             shakedown=dict(folder='shakedown_prepared', driver='shakedown_driver', operation='live_shakedown',
                            seconds=route.SHAKEDOWN_SECONDS))
LIVE_SECONDS = 168 * 3600
# R2's frozen allowed modes (prepared02/scientific_freeze.json), unchanged for both kinds.
R2_MODES = [dict(component='live', mode=m, model=model, seconds=float(s), cpus=cpus) for m, model, s, cpus in (
    ('qualification', True, 5 * 3600, route.CONTROLLER_CPUS), ('qualification_audit', False, 6 * 3600, route.CHECK_CPUS),
    ('play', True, 168 * 3600, route.CONTROLLER_CPUS), ('audit', False, 168 * 3600, route.CHECK_CPUS),
    ('replay', True, 168 * 3600, route.CHECK_CPUS), ('block', False, 168 * 3600, route.CHECK_CPUS),
    ('look', False, 168 * 3600, route.CHECK_CPUS), ('acceptance', False, 48 * 3600, route.CHECK_CPUS))]
A0_BOUND_IN = ['check phases: qualification_audit, audit, replay, block, look (common.read, shared_records._read_bound)',
               'game-record rebuild (verifier.verify_game in replay and block, through common.read)',
               'final acceptance (acceptance.analyze and closure.final, through common.read)',
               'lane closing: transport.close -> shared_records.compact (compact, verify, delete) inside each lane process',
               'service audits and qualification readback (service_audit, transport, qualification)']
USER_DECISIONS = dict(
    a0='5 Dec 2026: "ok let\'s keep it for cycle 4, focus on A0 before cycle 3"; 6 Dec: "yes, bind A0 in lane closing too"',
    shakedown='6 Dec 2026: no EF8A check before cycle 3; a short end-to-end shakedown of the new live route instead',
    cycle='6 Dec 2026: "ok, approve cycle 3 as written" (168 h live cap)',
    contract='this stage contract text needs the user\'s approval (docs/engineering/splendorust_cycle3_live_design_20261207.md)')


def rel(path):
    return Path(path).absolute().relative_to(c.ROOT).as_posix()


def read_bound(item):
    c.verify(item)
    return c.read(c.resolve(item))


def prep_item(relative):
    return c.artifact(c.PREP / relative)


# ---------------------------------------------------------------- package pin and frozen dependencies

def package_files(root=c.ROOT):
    folder = Path(root) / bridge.PACKAGE
    c.require(not any(p.name in ('__pycache__', '.pytest_cache') for p in folder.rglob('*')), 'No caches under LV3')
    return [c.artifact(p) for p in sorted(folder.rglob('*')) if p.is_file()]


def review_template():
    return dict(destination=rel(c.PREP / PACKAGE_REVIEW), required=dict(
        schema=PACKAGE_REVIEW_SCHEMA, status='passed', approved=True, blocking_findings=[], package_files=package_files()))


def check_package_review(review_item):
    c.require(review_item['path'] == rel(c.PREP / PACKAGE_REVIEW), 'The LV3 package review record')
    review = read_bound(review_item)
    c.require(review.get('schema') == PACKAGE_REVIEW_SCHEMA and review.get('status') == 'passed'
              and review.get('approved') is True and review.get('blocking_findings') == []
              and review.get('package_files') == package_files(), 'Independent package review pins every LV3 file')
    return review


def check_tr3():
    """TR3 at its forced path equals GL3's reviewed render (GL3 bridge, pinned by PREP3/reviews/training_package02)."""
    c.require((c.ROOT / TR3).is_dir(), 'TR3 exists only after the collection admission (GL3 B.7); live comes later')
    from tools.splendorust_cycle3_training_stage_20261206 import bridge as gl3
    return gl3.summary(gl3.verify(c.ROOT, frozen=False))


# ---------------------------------------------------------------- worker inputs (source and runtime closure)

def seeds(root=c.ROOT):
    paths = set((Path(root) / bridge.PACKAGE).glob('*.py'))
    paths |= {Path(root) / p for p in bridge.ORIGINALS.values()} | {Path(root) / p for p in bridge.RELIED_ON}
    paths |= set((Path(root) / TR3).glob('*.py')) | {Path(root) / GUARD}
    return sorted(paths)


def closure():
    from tools.splendorust_cycle3_20261206 import stage_preparation as sp
    return sp.source_closure(seeds())


def worker_inputs():
    from tools.splendorust_cycle3_20261206 import stage_preparation as sp
    from . import provenance
    previous = read_bound(R2_PLAN)
    external, local, rebindings = [], [], []
    for item in previous['worker_inputs']:
        if Path(item['path']).is_absolute():
            current = sp.runtime_artifact(item['path'])
            external.append(current)
            if current != item:
                rebindings.append(dict(prior=item, current=current))
        else:
            c.verify(item)
            local.append(item)
    files, unresolved = closure()
    c.require(unresolved == [], 'Complete LV3 import closure (TR3 rendered): ' + repr(unresolved[:5]))
    local += [c.artifact(p) for p in files]
    local += c.read(c.PLAN)['source_inputs']
    c.require(any(Path(x['path']).absolute() == Path(sys.executable).absolute() for x in external), 'Pinned interpreter')
    return provenance.merge(local, external), rebindings


# ---------------------------------------------------------------- CPU map, contract and output checks

def check_cpus(performance=None):
    if performance is None:
        from tools.splendorust_checks_v2_20261205 import placement as a0
        performance = a0.performance_cpus()
    siblings = {cpu + 1 for cpu in route.MODEL_CPUS}
    play = set(route.MODEL_CPUS) | siblings | set(route.CONTROLLER_CPUS)
    c.require(set(route.CHECK_CPUS) <= set(performance) and set(route.MODEL_CPUS) <= set(performance)
              and not set(route.CHECK_CPUS) & play and set(route.LANE_CPUS) <= set(route.CONTROLLER_CPUS)
              and not set(route.CONTROLLER_CPUS) & set(performance), 'CPU map: checks on a free performance core')
    return dict(route.cpu_map(), performance_cpus=sorted(performance))


def check_contract(contract, kind):
    k = KINDS[kind]
    c.require(contract['schema'] == 'cycle2_stage_freeze_v1' and contract['purpose'] == kind
              and contract['allowed_modes'] == R2_MODES and contract['controller_cpus'] == route.CONTROLLER_CPUS
              and contract['driver_operations'] == [k['operation']] and contract['stage_seconds'] == k['seconds']
              and contract['cacheable_modes'] == ['audit', 'block'] and contract['automatic_retries'] == 0
              and contract['observed_exit_required'] is True and contract['original_clocks_required'] is True,
              "R2's modes, CPUs and allowances; the kind's operation and stage cap")
    for row in contract['allowed_modes']:
        c.require((row['cpus'] == route.CHECK_CPUS) == (row['mode'] in route.CHECK_MODES), 'Check modes on CPU 8 only')
    return contract


def output_paths(attempt=1):
    """Every kind of path the route and this glue write (R1 failed exactly at an unpublishable path)."""
    P, n = live.PREP, f'{attempt:02d}'
    rows = [P / 'admission01/admission.json', P / 'shakedown_schedule01/live_pair_schedule.json',
            P / 'shakedown_schedule01/seed_check.json']
    for kind in KINDS:
        folder = P / (KINDS[kind]['folder'] + n)
        rows.append(P / f'{folder.name}_source_bridge.json')
        rows += [folder / 'implementation_plan.json', folder / 'qualification_cases.json', folder / 'adapter_bridge.json',
                 folder / 'checkpoints/cycle3_r0/w/model.bin', folder / 'checkpoints/cycle2_r0/w/export_proof.json',
                 folder / 'profiles/cycle3_r1/research/legacy_p3_q512.json', folder / f'{kind}_contract.json',
                 folder / f'{kind}_freeze.json']
        driver = P / (KINDS[kind]['driver'] + n)
        rows += [driver / name for name in ('phase_clock.json', 'original_release.json', 'driver_request.json',
                                            'launch_receipt.json', 'driver_result.json', 'observed_driver_exit.json',
                                            'observer_result.json')]
        rows += [driver / 'work/phases/main_00_audit_e0000/request.json',
                 driver / 'work/phases/main_00_audit_e0000/worker/component_result.json',
                 driver / 'work/scopes/main_00_block.json', driver / 'work/commits/main_00_block.json',
                 driver / 'work/inherited_state.json']
    rows += [P / 'shakedown_driver01/shakedown_check.json', P / 'live_acceptance_scientific_driver01.json',
             live.OUT / 'cells/operational/config.json', live.OUT / 'cells/main_08/games/main_1799_s1/game.json',
             live.SHAKEDOWN_OUT / 'cells/main_01/epoch_0000/lane_3/result.json', P / 'spools/x/spool.json']
    return rows


def check_outputs(paths=None):
    """Each path is admitted by both writers: LV3 common.allowed_output and the frozen R3 publish boundary."""
    from tools.splendorust_future_pause_20261122.receipts import _path_parts
    paths = output_paths() if paths is None else paths
    for path in paths:
        path = Path(path).absolute()
        c.require(live.allowed_output(path) and path.is_relative_to(c.PREP) and not path.is_relative_to(c.OUT),
                  'Publishable LV3 output path: ' + str(path))
        _path_parts(path.relative_to(c.ROOT).as_posix())
    return [rel(p) for p in paths]


# ---------------------------------------------------------------- prepare and freeze

def schedule_for(kind):
    from . import schedule, shakedown
    if kind == 'scientific':
        item = c.artifact(c.ROOT / route.SCIENTIFIC_SCHEDULE)
    else:
        item = shakedown.schedule_item()
    schedule.load(item)
    return item


def rules():
    """The corrected two-player ruleset/catalogue bound in every new LV3 record (future_training_rules_20261021)."""
    from tools import future_training_rules_20261021 as guard
    return dict(ruleset_id=guard.RULESET_ID, catalogue_sha256=guard.CATALOGUE_SHA256, turn_contract=guard.TURN_CONTRACT,
                source_receipt=guard.verify_runtime_sources())


def binding(kind, admission_item, review_item, bridge_item, rebindings):
    return dict(schema='cycle3_live_binding_v1', purpose=kind, training_admission=admission_item,
                live_package_review=review_item, source_bridge=bridge_item, predecessor_route=R2_FREEZE,
                a0=dict(reads=c.artifact(c.ROOT / bridge.A0 / 'reads.py'),
                        placement=c.artifact(c.ROOT / bridge.A0 / 'placement.py'),
                        bound_as='declared source edits of common.read and shared_records._read_bound', bound_in=A0_BOUND_IN),
                cpu_map=check_cpus(), runtime_rebindings=len(rebindings), reference='cycle2_r0',
                candidates=['cycle3_r0', 'cycle3_r1'], designated_candidate='cycle3_r0', live_cap_seconds=LIVE_SECONDS,
                user_decisions=USER_DECISIONS, counts_toward_cycle3_test=kind == 'scientific', rules=rules())


def prepare(kind, admission_item, review_item, *, attempt=1):
    from . import contracts, inventory, preparation_v2, provenance
    c.require(kind in KINDS and type(attempt) is int and 1 <= attempt <= 99, 'Explicit stage kind and attempt')
    folder = live.PREP / f"{KINDS[kind]['folder']}{attempt:02d}"
    c.require(not folder.exists(), 'Fresh preparation folder')
    check_package_review(review_item)
    admitted = admission.check(admission_item)
    check_tr3()
    bridge_item = c.publish(live.PREP / f'{folder.name}_source_bridge.json', bridge.verify())
    schedule_item = schedule_for(kind)
    inputs, rebindings = worker_inputs()
    extra = dict(cycle3_live=binding(kind, admission_item, review_item, bridge_item, rebindings))
    if kind == 'shakedown':
        extra['shakedown'] = route.shakedown_binding(schedule_item)
    plan_item = preparation_v2.prepare(
        c.artifact(c.PLAN), admitted['commitment'], worker_inputs=inputs, schedule_item=schedule_item,
        reference_goldens=dict(GOLDENS), graph_parity_plan=dict(GRAPH_PARITY),
        execution_authority=c.artifact(LV3 / 'execution.py'), folder=folder, extra=extra)
    plan = read_bound(plan_item)
    complete = provenance.merge(plan['source_inputs'])
    expanded = dict(sources=[x for x in complete if not Path(x['path']).is_absolute()],
                    runtime_inputs=[x for x in complete if Path(x['path']).is_absolute()], runtime_rebindings=rebindings)
    contract = contracts.live_contract(plan_item, expanded, purpose=kind)
    contract.update(cycle3_live=plan['cycle3_live'], training_admission=admission_item, live_package_review=review_item)
    check_contract(contract, kind)
    inventory.require_candidate_sources(contract)
    check_outputs()
    return c.publish(folder / f'{kind}_contract.json', contract)


def stage_review_template(contract_item):
    contract = read_bound(contract_item)
    return dict(destination='PREP3/reviews/live_<kind>_contractNN.json', required=dict(
        approved=True, blocking_findings=[], stage_contract=contract_item, stage_contract_sha256=c.digest(contract)))


def freeze(kind, contract_item, review_item):
    from . import execution
    contract = check_contract(read_bound(contract_item), kind)
    path = c.resolve(contract_item)
    c.require(path.name == f'{kind}_contract.json', 'The prepared contract of this kind')
    stage_item = c.publish(path.with_name(f'{kind}_freeze.json'), dict(contract, independent_review=review_item))
    stage = execution.validate_stage(stage_item, c.artifact(c.PLAN))
    c.require(stage['purpose'] == kind, 'Frozen stage of this kind')
    return stage_item


# ---------------------------------------------------------------- request and hash-pinned launch

def code_of(stage):
    return dict(sources=sorted((x['path'], x['sha256']) for x in stage['sources'] if x['path'].startswith(('tools/', 'src/'))),
                runtime_inputs=stage['runtime_inputs'], runtime_rebindings=stage['runtime_rebindings'])


def check_shakedown_passed(scientific_stage):
    """The scientific stage runs exactly the code the shakedown ran, after a passed self-check and closeout."""
    from . import execution
    closeout_item = prep_item(SHAKEDOWN_CLOSEOUT)
    closeout = read_bound(closeout_item)
    check = read_bound(closeout['shakedown_check'])
    shaken = execution.validate_stage(check['stage'], c.artifact(c.PLAN))
    c.require(closeout.get('schema') == SHAKEDOWN_CLOSEOUT_SCHEMA and closeout.get('approved') is True
              and closeout.get('blocking_findings') == [] and check['status'] == 'passed'
              and check['shakedown_only'] is True and shaken['purpose'] == 'shakedown', 'Passed independent shakedown')
    c.require(code_of(shaken) == code_of(scientific_stage), 'The scientific stage runs exactly the shaken-down code')
    return closeout_item


def latest_start(release):
    return release['model_unix_deadline'] - LIVE_SECONDS


def check_start(release, now=None):
    now = time.time() if now is None else now
    c.require(now <= latest_start(release), 'The 168 h live cap no longer fits before the 19-day model ceiling '
                                            '(latest start = model ceiling - 168 h); stop and ask the user')
    return latest_start(release) - now


def request(kind, stage_item, name):
    from . import execution, launcher
    from tools.splendorust_cycle3_20261206 import cycle_clock
    k = KINDS[kind]
    c.require(re.fullmatch(k['driver'] + r'\d{2}', name) is not None and not (live.PREP / name).exists(),
              'Fresh numbered driver folder of this kind')
    stage = execution.validate_stage(stage_item, c.artifact(c.PLAN))
    c.require(stage['purpose'] == kind, 'Frozen stage of this kind')
    admission.check(stage['training_admission'])
    check_package_review(stage['live_package_review'])
    release = cycle_clock.release()
    if kind == 'scientific':
        check_shakedown_passed(stage)
        check_start(release)
    return launcher.prepare_driver(live.PREP / name, stage_item, k['operation'], release)


def launch(request_item, sha256):
    from . import launcher
    from tools.splendorust_cycle3_20261206 import collection_stage as cs
    c.require(type(sha256) is str and sha256 == request_item['sha256'], 'The request has the pinned sha256 (--sha256)')
    c.verify(request_item)
    value = launcher.request(request_item)
    shell = cs.shell_job()
    c.require(shell['can_launch'], "This shell is inside a Windows Job without breakaway; launch from the user's "
                                   'Terminal tab (nothing was written)')
    stage = read_bound(value['stage'])
    admission.check(stage['training_admission'])
    check_package_review(stage['live_package_review'])
    if value['operation'] == 'live':
        check_shakedown_passed(stage)
        check_start(value['release'])
    return launcher.launch(request_item)
