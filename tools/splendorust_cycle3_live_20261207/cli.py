"""Cycle-3 live CLI (new module, 7 Dec 2026). Every command first runs verify_runtime_sources() (corrected rules).

Order (runbook docs/engineering/splendorust_cycle3_live_runbook_20261207.md; nothing here before training acceptance):
  verify                                   the LV3 bridge (copies = R2 originals + declared edits; pins)
  cpu-map                                  read-only: the CPU map and the A0 performance-core check of this host
  package-review-template                  the fields the independent package reviewer writes (the package pin)
  closeout-template --check K              the training closeout fields (PREP3/reviews/training_scientific_closeout01)
  admit --check K --closeout R             PREP3/live/admission01/admission.json
  shakedown-schedule                       PREP3/live/shakedown_schedule01/{live_pair_schedule,seed_check}.json
  prepare --kind shakedown|scientific --admission A --package-review P [--attempt N]
  stage-review-template --contract C       the fields the independent stage reviewer writes
  freeze --kind K --contract C --review R
  request --kind K --stage S --name shakedown_driverNN|scientific_driverNN
  launch --request Q --sha256 H            hash pin, Job pre-check, every request check, LV3 launcher (Terminal tab)
  accept-shakedown --exit E                shakedown self-check (never counts toward the cycle-3 test)
  accept --request Q                       scientific self-check (acceptance_recovery.record): PREP3/live/live_acceptance_*.json
  preflight                                read-only: clock, latest start, disk, TR3, bridge, CPUs, shell Job
Paths are repository-relative POSIX paths of existing records.
"""
import argparse
import json
import shutil
import sys
import time

GB = 10 ** 9
LIVE_DISK = 53 * GB          # GL3 C.4 estimate for the live stage (42-53 GB), plus the shakedown's small share


def _item(path):
    from tools.splendorust_cycle3_20261206 import common as c
    return c.artifact(c.ROOT / path)


def preflight():
    from tools.splendorust_cycle3_20261206 import collection_stage as cs, common as c, cycle_clock
    from . import bridge, stage
    release = cycle_clock.release()
    rows = dict(cycle_clock='valid_same_boot', seconds_to_latest_scientific_start=stage.latest_start(release) - time.time(),
                latest_scientific_start_unix=stage.latest_start(release),
                free_bytes=shutil.disk_usage(c.ROOT).free, needed_bytes=c.read(c.PLAN)['limits']['final_reserve'] + LIVE_DISK,
                tr3_present=(c.ROOT / stage.TR3).is_dir(), cpu_map=stage.check_cpus(), shell=cs.shell_job())
    rows['bridge'] = bridge.summary(bridge.verify())['status']
    rows['can_launch'] = (rows['free_bytes'] >= rows['needed_bytes'] and rows['tr3_present'] and rows['shell']['can_launch']
                          and rows['seconds_to_latest_scientific_start'] > 0)
    return rows


def main(argv):
    from tools import future_training_rules_20261021 as guard
    guard.verify_runtime_sources()
    from tools.splendorust_cycle3_20261206 import common as c
    from . import admission, bridge, route, shakedown, stage
    parser = argparse.ArgumentParser(prog='python -B -m tools.splendorust_cycle3_live_20261207.cli')
    parser.add_argument('command', choices=['verify', 'cpu-map', 'package-review-template', 'closeout-template', 'admit',
                                            'shakedown-schedule', 'prepare', 'stage-review-template', 'freeze', 'request',
                                            'launch', 'accept-shakedown', 'accept', 'preflight'])
    for flag in ('--check', '--closeout', '--kind', '--admission', '--package-review', '--contract', '--review', '--stage',
                 '--name', '--request', '--sha256', '--exit'):
        parser.add_argument(flag)
    parser.add_argument('--attempt', type=int, default=1)
    args = parser.parse_args(argv)
    command = args.command
    if command == 'verify':
        value = bridge.summary(bridge.verify())
    elif command == 'cpu-map':
        value = stage.check_cpus()
    elif command == 'package-review-template':
        value = stage.review_template()
    elif command == 'closeout-template':
        item = _item(args.check)
        value = admission.closeout_template(item, admission.read_bound(item))
    elif command == 'admit':
        value = admission.admit(_item(args.check), _item(args.closeout))
    elif command == 'shakedown-schedule':
        value = shakedown.write_schedule()
    elif command == 'prepare':
        value = stage.prepare(args.kind, _item(args.admission), _item(args.package_review), attempt=args.attempt)
    elif command == 'stage-review-template':
        value = stage.stage_review_template(_item(args.contract))
    elif command == 'freeze':
        value = stage.freeze(args.kind, _item(args.contract), _item(args.review))
    elif command == 'request':
        value = stage.request(args.kind, _item(args.stage), args.name)
        value = dict(request=value, launch='python -B -m tools.splendorust_cycle3_live_20261207.cli launch --request '
                     + value['path'] + ' --sha256 ' + value['sha256'])
    elif command == 'launch':
        value = stage.launch(_item(args.request), args.sha256)
    elif command == 'accept-shakedown':
        value = shakedown.accept(_item(args.exit))
    elif command == 'accept':
        from . import acceptance_recovery
        value = acceptance_recovery.record(_item(args.request))
    else:
        value = preflight()
    print(json.dumps(value, indent=1, default=str))
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
