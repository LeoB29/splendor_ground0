"""Cycle-3 launch preparation: the original cycle clock, its same-boot identity and the stage release.

Run once, just before the first cycle-3 launch and after any reboot (a later reboot makes every stage refuse:
execution.check_release compares the recorded boot identity with the current one). Writes under PREP3/cycle/ and
never overwrites.

How cycle 2 produced the same three things (read from tools/ and the cycle-2 files):
- cycle_clock.json (schema cycle2_original_clock_v1): tools/splendorust_cycle2_20261125/qualify_execution.py
  original_clock(), on the first excluded engineering launch: time.time() and time.monotonic() origins, deadlines =
  origin + plan limits total_seconds / model_seconds, and the plan descriptor.
- cycle_boot_identity.json (schema cycle2_clock_boot_binding_v1): no writer exists in tools/ (it was written outside
  the frozen packages). Its fields: boot_id (future_pause coordinator.boot_id(), the kernel boot identity), captured_at,
  clock (descriptor of cycle_clock.json), original_clocks_changed False, utc_monotonic_elapsed_delta (time.time()
  and time.monotonic() elapsed since the origins, differenced: about 0.02 s in cycle 2).
- the stage release: qualify_v2.release(): the six clock fields plus the descriptors of both files; the copied
  execution.check_release() validates it at every stage, driver and worker start.

Cycle 3 uses the same formats (internal labels unchanged), with 21-day overall and 19-day model ceilings taken from
the validated cycle-3 plan, and writes the boot identity here instead of outside the packages.

CLI (not run during the build):  python -B -m tools.splendorust_cycle3_20261206.cycle_clock write|release
"""
import math
import sys
import time

from . import common as c, execution, plan as science

FIELDS = ('unix_origin', 'monotonic_origin', 'unix_deadline', 'monotonic_deadline',
          'model_unix_deadline', 'model_monotonic_deadline')


def clock_path():
    return c.OUT / 'cycle_clock.json'


def boot_path():
    return c.OUT / 'cycle_boot_identity.json'


def deadline(origin, seconds):
    """origin + seconds, rounded down if needed so that deadline - origin never exceeds the ceiling."""
    value = origin + seconds
    while value - origin > seconds:
        value = math.nextafter(value, -math.inf)
    return value


def release():
    """The release every cycle-3 stage carries; validated exactly as the stages validate it."""
    clock = c.read(clock_path())
    value = {**{k: clock[k] for k in FIELDS}, 'clock': c.artifact(clock_path()), 'boot_identity': c.artifact(boot_path())}
    execution.check_release(value, c.read(c.PLAN))
    return value


def write():
    from tools.splendorust_future_pause_20261122.coordinator import boot_id
    c.require(not clock_path().exists() and not boot_path().exists(), 'The original cycle-3 clock is written once')
    plan = science.validate_plan(c.read(c.PLAN))
    total, model = plan['limits']['total_seconds'], plan['limits']['model_seconds']
    c.require(total == science.TOTAL_SECONDS and model == science.MODEL_SECONDS and model < total,
              '21-day overall and 19-day model ceilings')
    mono, wall = time.monotonic(), time.time()
    clock = c.publish(clock_path(), dict(
        schema='cycle2_original_clock_v1', plan=c.artifact(c.PLAN),
        unix_origin=wall, monotonic_origin=mono,
        unix_deadline=deadline(wall, total), monotonic_deadline=deadline(mono, total),
        model_unix_deadline=deadline(wall, model), model_monotonic_deadline=deadline(mono, model),
        purpose='Original bounded cycle-3 clock, written just before the first cycle-3 launch'))
    c.publish(boot_path(), dict(
        schema='cycle2_clock_boot_binding_v1', boot_id=boot_id(), captured_at=c.now(), clock=clock,
        original_clocks_changed=False, utc_monotonic_elapsed_delta=(time.time() - wall) - (time.monotonic() - mono)))
    return release()


def main(argv):
    from tools import future_training_rules_20261021 as guard
    guard.verify_runtime_sources()
    if argv == ['write']:
        print(c.canonical(write()))
        return 0
    if argv == ['release']:
        print(c.canonical(release()))
        return 0
    print('usage: python -B -m tools.splendorust_cycle3_20261206.cycle_clock write|release', file=sys.stderr)
    return 2


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
