"""Detached observer -> owner -> saved-evidence worker; never dispatch a game."""
import argparse
import os
from pathlib import Path
import sys
import time
import traceback

import psutil
from . import control as c


def run(role, plan_path, expected):
    c.require(role in ('observer', 'owner', 'worker'), 'Only fixed finalization roles')
    plan_path = Path(plan_path).absolute()
    plan, scientific, original = c.load_plan(plan_path, expected)
    root = c.directory(plan['output_root'])
    plan_item = c.old.artifact(plan_path)
    parent = None
    if role == 'observer':
        local = dict(monotonic_start=time.monotonic(), unix_start=time.time())
        c.save(root, 'claim.json', dict(identity=c.identity(), plan=plan_item, local=local,
            original_claim=plan['original_claim'], original_deadlines_unchanged=True, operation=plan['operation']))
    else:
        release = c.wait_release(root, role, plan_item)
        local, parent = release['local'], release['parent']
        claim = c.read(root / 'claim.json')
        c.require(claim['plan'] == plan_item and claim['local'] == local, 'All roles retain the exact local claim')
    boundary = c.Boundary(plan, scientific, original, local, root, role, parent)
    error = payload = None
    try:
        boundary()
        c.old.verify(plan['inputs'], boundary)
        if role == 'worker':
            from tools.future_training_rules_20261021 import verify_runtime_sources
            sources = verify_runtime_sources()
            c.require(sources == plan['corrected_source_receipt'], 'Actual frozen corrected-source startup guard')
            os.environ['LIVE4096_PLAN_PATH'] = str(c.old.PLAN)
            psutil.Process().cpu_affinity(scientific['placement']['audit_cpus'])
            c.require('torch' not in sys.modules, 'No learned model imported')
            if plan['operation'] == 'fixture_failure':
                raise ValueError('Intentional saved-only detached fixture failure')
            if plan['operation'] == 'fixture_success':
                payload = dict(status='passed', fixture=True, model_calls=0, new_games=0)
            else:
                from .acceptance import verify_study
                summary = c.read(c.old.resolve(plan['summary']))
                payload = verify_study(summary, scientific, boundary=boundary)
                c.require(payload['status'] == 'passed' and payload['games'] == 2000,
                    'Entire unchanged two-thousand-game acceptance passed')
            boundary()
            c.require(psutil.Process().cpu_affinity() == scientific['placement']['audit_cpus'] and
                'torch' not in sys.modules, 'Saved-only audit affinity retained; no Torch loaded')
            payload = dict(payload, corrected_source_receipt=sources, original_summary=plan['summary'],
                model_calls=0, new_games=0, automatic_promotion=False, owner_exit_verified=False,
                recovered_verification=plan['operation'] == 'acceptance',
                failed_acceptance_attempt_preserved=True, prior_scientific_exceptions=12,
                additional_scientific_exceptions=0, original_failed_owner_exit_relabelled=False)
        else:
            child_role = 'owner' if role == 'observer' else 'worker'
            receipt, observed = c.owned_child(root, child_role, plan_path, expected, local, boundary)
            c.require(observed['status'] == 'passed' and observed['actual_exit_code'] == 0 and
                observed['cleanup_errors'] == [], 'Actual child success and exact cleanup required')
            payload = dict(status='passed', observed_child_exit=receipt, actual_child_exit=0,
                exact_owned_cleanup=True, model_calls=0, new_games=0)
        boundary()
        c.old.verify(plan['inputs'], boundary)
    except BaseException:
        error = traceback.format_exc()
    result = dict(status='passed' if error is None else 'failed', identity=c.identity(), role=role,
        plan=plan_item, operation=plan['operation'], payload=payload, error=error, time=c.old.now(),
        original_deadlines_unchanged=True, local=local, model_calls=0, new_games=0,
        peak_rss=boundary.peak_rss, retries=0)
    c.save(root, role + '/result.json', result)
    return 0 if error is None else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--role', required=True, choices=('observer', 'owner', 'worker'))
    parser.add_argument('--plan', required=True)
    parser.add_argument('--plan-sha256', required=True)
    args = parser.parse_args()
    return run(args.role, args.plan, args.plan_sha256)


if __name__ == '__main__':
    raise SystemExit(main())
