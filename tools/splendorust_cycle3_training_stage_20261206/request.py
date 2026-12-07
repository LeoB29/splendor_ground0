"""The scientific training driver request (design B.2 R3/pipeline.py:212, B.6 request.py, B.8 item 2).

The frozen launch.prepare_driver (R3/launch.py:45-66) cannot write the 'inputs' that pipeline.train_all reads
(R3/pipeline.py:212), and launch.request (:19-42) does not refuse extra keys. So this module writes the request itself:
prepare_driver's fields for a fresh (never resumed) driver, plus inputs = {training_qualification_exit,
collection_acceptance, collection_acceptance_exit}, and then validates the written request with the frozen
launch.request. Every check runs before anything is written:
- the scientific stage is frozen (validate_stage), binds this qualification, its freeze, result and closeout;
- the qualification exit passed, is training/qualification under exactly that qualification freeze, and its
  independent closeout passed;
- the qualified and scientific stages bind the same implementation plan, sources, runtime inputs, rebindings and modes
  (cycle 2's queue.qualified_trainer, which the frozen train_all lacks);
- the collection admission (and its closeout) is valid and is the one the stage binds; no rerun is pending.
Review 01 fixes: B1, check_request (so launch and accept too) requires the request's inputs to equal exactly the
admitted collection's acceptance and exit plus the stage's qualification exit; N11, the driver root is
P3/training/scientific_driverNN only; N3, the launch command is hash-pinned (--request P --sha256 H).
"""
from pathlib import Path
import re
import sys
import time

from tools.splendorust_cycle3_20261206 import common as c, cycle_clock, execution, launch
from . import admission, stage as st

OPERATION = 'training'
INPUT_KEYS = ('collection_acceptance', 'collection_acceptance_exit', 'training_qualification_exit')
FIELDS = ('schema', 'plan', 'stage', 'root', 'operation', 'release', 'stage_clock', 'seconds', 'controller_cpus',
          'resume_from', 'inputs')
DRIVER_NAME = re.compile(r'^scientific_driver\d{2}$')   # N11: P3/training/scientific_driverNN only


def driver_root(name):
    c.require(type(name) is str and DRIVER_NAME.match(name) is not None, 'Driver root training/scientific_driverNN only')
    return c.PREP / 'training' / name


def check_stage(stage_item, qualification_exit, admission_item):
    plan_item = c.artifact(c.PLAN)
    stage = execution.validate_stage(stage_item, plan_item)
    c.require(stage['purpose'] == 'scientific' and stage['driver_operations'] == [OPERATION]
              and stage['stage_seconds'] == st.SCIENTIFIC_SECONDS and stage['allowed_modes'] == st.training_modes()
              and all(k in stage for k in st.BINDINGS + st.EXTRA), 'Frozen scientific training stage')
    c.require(stage['training_qualification_exit'] == qualification_exit, 'The qualification this stage binds')
    request, result_item, _ = st.check_qualification(qualification_exit, stage['training_qualification_freeze'])
    c.require(stage['training_qualification_result'] == result_item, 'The qualification result this stage binds')
    qualified = execution.validate_stage(stage['training_qualification_freeze'], plan_item)
    c.require(qualified['purpose'] == 'qualification', 'A frozen qualification stage')
    st.same_stage(qualified, stage)
    st.check_qualification_closeout(stage['training_qualification_closeout'], qualification_exit, result_item,
                                    stage['training_qualification_freeze'])
    c.require(stage['collection_admission'] == admission_item, 'The admitted collection this stage binds')
    admitted = admission.check(admission_item)
    st.check_package_review(stage['training_package_review'])
    st.check_source_bridge(stage['training_source_bridge'])
    return stage, admitted


def inputs_for(admitted, qualification_exit):
    return dict(training_qualification_exit=qualification_exit, collection_acceptance=admitted['collection_acceptance'],
                collection_acceptance_exit=admitted['collection_acceptance_exit'])


def check_request(item):
    """The frozen launch.request, then the training-only shape: exactly the three inputs, never a resume, a
    P3/training/scientific_driverNN root, and (B1) inputs equal to the admitted collection and the bound qualification."""
    value = launch.request(item)
    c.require(value['operation'] == OPERATION and value['resume_from'] is None and set(value) == set(FIELDS)
              and type(value['inputs']) is dict and set(value['inputs']) == set(INPUT_KEYS),
              'Training driver request with exactly the three train_all inputs')
    c.require(value['root'] == driver_root(Path(value['root']).name).relative_to(c.ROOT).as_posix(),
              'Driver root training/scientific_driverNN only')
    stage = execution.read_bound(value['stage'])
    c.require(value['inputs']['training_qualification_exit'] == stage['training_qualification_exit']
              and value['seconds'] == stage['stage_seconds'], 'Request inputs and clock bound by the frozen stage')
    admitted = admission.check(stage['collection_admission'])
    c.require(value['inputs'] == inputs_for(admitted, stage['training_qualification_exit']),
              'Request inputs are exactly the admitted collection and the bound qualification (B1)')
    return value


def write(stage_item, qualification_exit, admission_item, *, root=None):
    """Publish phase_clock.json and driver_request.json for a fresh scientific training driver. The phase clock starts
    now: launch right after (from the user's Terminal tab)."""
    relative = st.DRIVER_ROOT if root is None else root
    c.require(type(relative) is str and Path(relative).parent.as_posix() == 'training',
              'Driver root training/scientific_driverNN only')
    root = driver_root(Path(relative).name)
    stage, admitted = check_stage(stage_item, qualification_exit, admission_item)
    inputs = inputs_for(admitted, qualification_exit)
    c.require(set(inputs) == set(INPUT_KEYS), 'Exactly the three train_all inputs')
    c.require(not root.exists(), 'Fresh driver attempt')
    st.check_outputs(root)
    release = cycle_clock.release()
    qualified_release = execution.read_bound(execution.read_bound(qualification_exit)['request'])['release']
    c.require(qualified_release == release, "Training runs under the qualification's original cycle clock")
    plan_item = c.artifact(c.PLAN)
    clock = c.publish(root / 'phase_clock.json', dict(plan=plan_item, stage=stage_item, operation=OPERATION,
                                                      seconds=stage['stage_seconds'], unix_start=time.time(),
                                                      monotonic_start=time.monotonic(),
                                                      boot_identity=release['boot_identity']))
    value = dict(schema='cycle2_driver_request_v1', plan=plan_item, stage=stage_item,
                 root=root.relative_to(c.ROOT).as_posix(), operation=OPERATION, release=release, stage_clock=clock,
                 seconds=stage['stage_seconds'], controller_cpus=stage['controller_cpus'], resume_from=None,
                 inputs=inputs)
    item = c.publish(root / 'driver_request.json', value)
    check_request(item)
    return item


def launch_command(request_item):
    """N3: the exact hash-pinned command (the collection convention)."""
    return [sys.executable, '-B', '-m', 'tools.splendorust_cycle3_training_stage_20261206.cli', 'launch',
            '--request', request_item['path'], '--sha256', request_item['sha256']]


def frozen_launch_command(request_item):
    """The frozen launcher's own command line; same launch, without this package's checks."""
    return [sys.executable, '-B', '-m', 'tools.splendorust_cycle3_20261206.launch', 'launch',
            '--request', str(c.resolve(request_item)), '--sha256', request_item['sha256']]
