"""Build the recovery live implementation plan, its unsigned scientific contract and the driver request.

Derivation, not regeneration: the recovery plan is the failed attempt's independently reviewed
implementation plan (same science, schedule, models, exports, profiles, goldens, placement, limits)
with only these fields changed:
  * worker_inputs / source_inputs: the old closure plus every recovery module, the recovery source
    bridge record, the recovery adapter bridge, the failed-attempt record and its evidence, and the
    predecessor plan and freeze;
  * execution_authority: the recovery execution.py;
  * source_bridge: the recovery adapter bridge (same unchanged decision semantics, recovery paths);
  * live_recovery: a new descriptive key binding the evidence and the user's decisions.
The contract is built by the unchanged contracts.live_contract and must equal the failed freeze in
every mode, CPU, allowance and purpose field. The qualified future-endpoint binding review is not
repeated: the endpoints were bound by it before the failed attempt and are unchanged here; the
recovery stage takes an ordinary independent review instead.

usage: python -B -m tools.splendorust_cycle2_live_recovery_20261201.prepare_recovery failed
       python -B -m ...prepare_recovery plan|contract <attempt number>
       python -B -m ...prepare_recovery request <frozen stage path> scientific_driverNN
Each preparation attempt has its own folder PREP/live_recovery_20261201/prepared<NN>; nothing is overwritten.
"""
from copy import deepcopy
import json
import sys
from pathlib import Path

from . import common as c, contracts, execution, failed_attempt, inventory, provenance, recovery_bridge, source_bridge

OLD_PREPARED = c.root.PREP / 'live/downstream_c201_01/prepared'
OLD_FREEZE = OLD_PREPARED / 'scientific_freeze.json'
OLD_FREEZE_SHA = 'ff1d2b372252a32161f619d75f2451e93dec4a69e85ebe5bfdedcbcf7124fd5a'
OLD_REQUEST = c.root.PREP / 'live/downstream_c201_01/scientific_driver/driver_request.json'
SAME_CONTRACT_KEYS = ('schema', 'purpose', 'plan', 'allowed_modes', 'cacheable_modes', 'driver_operations', 'controller_cpus',
                      'original_clocks_required', 'stage_seconds', 'observed_exit_required', 'automatic_retries', 'runtime_rebindings')
CHANGED_PLAN_KEYS = {'worker_inputs', 'source_inputs', 'execution_authority', 'source_bridge', 'live_recovery'}
USER_AUTHORIZATION = dict(date='2026-12-01', words=['Yes, plan the fix', 'Yes, build it here'],
    decisions=dict(
        live_phase='A fresh unchanged 168 h live phase clock from the recovery launch; every original study cutoff '
                   '(model 14 Dec 20:09 Paris, total 16 Dec 20:09) unchanged and binding.',
        reboot='No reboot until the live stage ends; the original boot-bound release is reused unchanged.',
        builder='Claude Code advisor builds the recovery; an independent read-only reviewer approves the stage.'),
    plan_document='docs/engineering/cycle2_live_clock_recovery_plan_20261201.md')


def _json(value):
    """The value as it reads back from its published JSON file (string keys)."""
    return json.loads(c.canonical(value))


def folder(attempt):
    c.require(type(attempt) is int and 1 <= attempt <= 99, 'Numbered preparation attempt')
    return c.PREP / f'prepared{attempt:02d}'


def predecessor():
    item = c.artifact(OLD_FREEZE)
    c.require(item['sha256'] == OLD_FREEZE_SHA, 'Exact failed-attempt scientific freeze')
    freeze = c.read(OLD_FREEZE)
    return item, freeze


def record_failed():
    path = c.PREP / 'failed_attempt.json'
    if path.exists():
        c.require(c.read(path) == _json(failed_attempt.verify()), 'Existing failed-attempt record re-derives exactly')
        return c.artifact(path)
    return failed_attempt.record()


def record_failed_r1():
    path = c.PREP / 'failed_recovery01.json'
    if path.exists():
        c.require(c.read(path) == _json(failed_attempt.verify_recovery01()), 'Existing R1 record re-derives exactly')
        return c.artifact(path)
    return failed_attempt.record_recovery01()


def build_plan(attempt):
    FOLDER = folder(attempt)
    c.require(not FOLDER.exists(), 'Fresh preparation attempt folder')
    freeze_item, freeze = predecessor()
    old_item = freeze['implementation_plan']
    old = c.read_bound(old_item)
    failed_item = c.artifact(c.PREP / 'failed_attempt.json')
    failed = c.read_bound(failed_item)
    c.require(failed == _json(failed_attempt.verify()), 'Failed-attempt record re-derives exactly')
    r1_item = c.artifact(c.PREP / 'failed_recovery01.json')
    r1 = c.read_bound(r1_item)
    c.require(r1 == _json(failed_attempt.verify_recovery01()), 'R1 record re-derives exactly')
    c.require(not c.OUT.exists() and c.OUT.is_relative_to(c.PREP), 'Fresh live output root inside the recovery folder')
    c.require(not (FOLDER / 'implementation_plan.json').exists(), 'Recovery plan is built once')
    bridge = c.save(FOLDER / 'recovery_source_bridge.json', recovery_bridge.verify())
    adapter = c.save(FOLDER / 'adapter_bridge.json', source_bridge.verify())
    sources = provenance.merge(old['source_inputs'], inventory.candidate_sources(),
                               [bridge, adapter, failed_item, r1_item, old_item, freeze_item], failed['evidence'], r1['evidence'])
    plan = deepcopy(old)
    plan.update(worker_inputs=sources, source_inputs=sources,
                execution_authority=c.artifact(c.ROOT / 'tools/splendorust_cycle2_live_recovery_20261201/execution.py'),
                source_bridge=adapter,
                live_recovery=dict(schema='cycle2_live_clock_recovery_v1', move_clock='perf_counter',
                    move_clock_implementation='QueryPerformanceCounter()', failed_attempt=failed_item,
                    predecessor_implementation=old_item, predecessor_scientific_freeze=freeze_item,
                    recovery_source_bridge=bridge, user_authorization=USER_AUTHORIZATION,
                    reserved_schedule_reused_without_redraw=True, operational_games_restart_from_ply_zero=True,
                    main_games_previously_dispatched=0, failed_recovery_attempts=[r1_item],
                    live_output_root=c.OUT.relative_to(c.ROOT).as_posix(), preparation_attempt=attempt))
    c.require(set(plan) == set(old) | {'live_recovery'} and
              {k for k in plan if plan[k] != old.get(k)} == CHANGED_PLAN_KEYS, 'Only declared plan fields change')
    c.require(all(x in sources for x in old['source_inputs']), 'Every predecessor source retained')
    c.validate_plan(plan)
    return c.save(FOLDER / 'implementation_plan.json', plan)


def build_contract(attempt):
    FOLDER = folder(attempt)
    freeze_item, freeze = predecessor()
    plan_item = c.artifact(FOLDER / 'implementation_plan.json')
    plan = c.read_bound(plan_item)
    complete = provenance.merge(plan['source_inputs'])
    expanded = dict(sources=[x for x in complete if not Path(x['path']).is_absolute()],
                    runtime_inputs=[x for x in complete if Path(x['path']).is_absolute()],
                    runtime_rebindings=freeze['runtime_rebindings'])
    contract = contracts.live_contract(plan_item, expanded)
    contract['live_recovery'] = plan['live_recovery']
    for key in SAME_CONTRACT_KEYS:
        c.require(contract[key] == freeze[key], 'Unchanged stage field: ' + key)
    c.require(set(contract) == set(freeze) - {'independent_review', 'independent_review_execution',
              'binding_review_stage', 'binding_review_template'} | {'live_recovery'}, 'Exact recovery contract key set')
    c.require(all(x in contract['sources'] for x in freeze['sources']) and
              all(x in contract['runtime_inputs'] for x in freeze['runtime_inputs']), 'Predecessor closure retained')
    inventory.require_candidate_sources(contract)
    return c.save(FOLDER / 'scientific_contract.json', contract)


def driver_request(stage_item, name):
    import re
    from . import launcher
    c.require(re.fullmatch(r'scientific_driver\d{2}', name) is not None and not (c.PREP / name).exists(),
              'Fresh numbered recovery driver folder')
    old = c.read(OLD_REQUEST)
    release = c.read_bound(old['release_item'])
    c.require(release == old['release'], 'Original boot-bound release reused unchanged')
    return launcher.prepare_driver(c.PREP / name, stage_item, 'live', release)


if __name__ == '__main__':
    from tools.future_training_rules_20261021 import verify_runtime_sources
    verify_runtime_sources()
    command = sys.argv[1]
    if command == 'failed':
        print(json.dumps(record_failed()))
        print(json.dumps(record_failed_r1()))
    elif command == 'plan':
        print(json.dumps(build_plan(int(sys.argv[2]))))
    elif command == 'contract':
        print(json.dumps(build_contract(int(sys.argv[2]))))
    elif command == 'request':
        item = c.artifact(Path(sys.argv[2]).absolute())
        print(json.dumps(driver_request(item, sys.argv[3])))
    else:
        raise SystemExit(__doc__)
