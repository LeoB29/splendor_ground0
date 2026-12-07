"""Shared helpers for the qualification entry modules: run folders, runtime receipt, placement, teacher
records, capture profiles, worker source inputs and a qualification-only release (deadlines).

Writes go through the collector's own ``common.save`` (exclusive create, never overwrite) after
binding.bind_output_root has confined them to binding.QUAL.
"""
from copy import deepcopy
import hashlib
import time

import psutil

from tools.splendorust_cycle3_collection_20261206 import common as cc
from . import binding

ROOT = cc.ROOT
COLLECTOR_DIR = ROOT / 'tools/splendorust_cycle3_collection_20261206'
COLLECTOR_MODULES = ('__init__', 'adapters', 'audit', 'collector', 'common', 'data', 'qualification', 'replay',
                     'schedule', 'service', 'teacher')
ROOT_PACKAGE_MODULES = ('__init__', 'custody')
OWN_MODULES = ('__init__', 'binding', 'common', 'compare', 'same_play_teacher', 'teacher_identity',
               'collector_cases', 'same_play')
FROZEN_INPUTS = ('tools/future_training_rules_20261021.py',
                 'tools/splendorust_cycle2_live_recovery_20261201/checkpoint.py',
                 'tools/splendorust_live4096_resume3_20261123/checkpoint.py',
                 'tools/splendorust_selfplay_pilot_budget_20261102/capture_adapter.py',
                 'tools/splendorust_cycle2_collection_20261125_v3/qualification.py',
                 'tools/splendorust_cycle2_20261125/reproduction_20261128.py')
CAPTURE_NATIVE_SHA256 = '2fb73d91b75cfcf4fdfcbc3505a3954ea6a562f94a8363a269f2f170b0575218'


def run_folder(name):
    folder = binding.QUAL / name
    cc.require(cc.PREP == cc.OUT == binding.QUAL, 'Qualification output root bound')
    cc.require(not folder.exists(), 'New qualification run folder (never reuse or overwrite)')
    return folder


def startup_sources():
    """verify_runtime_sources() once, at process startup (AGENTS.md); the receipt is saved by save_receipt."""
    from tools.future_training_rules_20261021 import verify_runtime_sources
    return verify_runtime_sources()


def save_receipt(folder, receipt):
    from tools.splendorust_cycle3_collection_20261206.service import identity
    return cc.save(folder / 'runtime_sources.json', dict(identity=identity(), sources=receipt))


def placement():
    """Topology-selected cores as the collector's preparation does; pin this controller to 12-19."""
    from tools.splendorust_live4096_resume3_20261123 import topology
    observed = topology.read_topology()
    chosen = topology.choose_placement(observed)
    cc.require(chosen['model_cpus'] == [0, 2, 4, 6] and chosen['controller_cpus'] == list(range(12, 20)),
               'Frozen host placement')
    psutil.Process().cpu_affinity(chosen['controller_cpus'])
    return observed, chosen


def worker_inputs():
    paths = ([COLLECTOR_DIR / f'{name}.py' for name in COLLECTOR_MODULES] +
             [ROOT / f'tools/splendorust_cycle3_20261206/{name}.py' for name in ROOT_PACKAGE_MODULES] +
             [ROOT / f'tools/splendorust_cycle3_qualification_20261206/{name}.py' for name in OWN_MODULES] +
             [ROOT / path for path in FROZEN_INPUTS])
    return [cc.artifact(path) for path in paths]


def release(hours=3.):
    """Qualification-only deadlines (not a scientific release): model and total cutoffs from now."""
    now = time.time()
    return dict(schema='cycle3_qualification_only_release_v1', unix_origin=now, model_unix_deadline=now + hours * 3600,
                unix_deadline=now + hours * 3600 + 1800, qualification_only=True)


def native():
    from tools.splendorust_gpu_collector_20261105.backend import capture_provenance
    provenance = capture_provenance()
    cc.require(provenance['binary']['sha256'] == CAPTURE_NATIVE_SHA256, 'Cycle-2 capture native reused')
    return provenance['binary']


def capture_profile(folder, *, model_id, weights, source_checkpoint, purpose, artifacts):
    """The collector preparation's capture-profile construction (preparation.py:22-27), explicit values."""
    from tools.splendorust_search512_20261101 import adapters as original
    profile = original.profile(512)
    source_profile = deepcopy(profile)
    profile.update(model_id=model_id, weights_sha256=weights, internal_budget_seconds=119., complete_budget_seconds=120.,
                   checkpoint=source_checkpoint['path'], checkpoint_sha256=source_checkpoint['sha256'], purpose=purpose,
                   execution_policy=dict(internal_seconds=119., complete_seconds=120., parent_admitted_deadline=True,
                                         original_source_profile_sha256=cc.digest(source_profile)))
    profile['artifacts'] = list(artifacts)
    return cc.save(folder / 'capture_profile.json', profile)


def cycle3_teacher(folder, capture_native):
    """Cycle-3 teacher record for qualification: the bound cycle2_r0 export (teacher.py constants), the
    adoption research profile, and a capture profile built as preparation.py builds it. The scientific
    global plan does not exist yet, so the profile's first artifact is the adoption record instead."""
    from tools.splendorust_cycle3_collection_20261206 import teacher
    cc.require(cc.TEACHER == teacher.MODEL_ID and cc.WEIGHTS == teacher.WEIGHTS, 'Scientific cycle-3 teacher constants')
    profile = capture_profile(folder, model_id=teacher.MODEL_ID, weights=teacher.WEIGHTS,
                              source_checkpoint=teacher.SOURCE_CHECKPOINT,
                              purpose='cycle3_corrected_cycle2_r0_selfplay_capture',
                              artifacts=[teacher.ADOPTION, teacher.STATE_EXPORT, teacher.SOURCE_CHECKPOINT, capture_native])
    return dict(architecture_unchanged=True, capture_native=capture_native, capture_profile=profile,
                complete_seconds=120., cpuct=.4, depth=64, export_manifest=teacher.STATE_EXPORT, internal_seconds=119.,
                model_id=teacher.MODEL_ID, precision='float32', research_profile=teacher.RESEARCH_PROFILE,
                simulations=512, source_checkpoint=teacher.SOURCE_CHECKPOINT, weights_sha256=teacher.WEIGHTS, worlds=3)


def plan(teacher, observed, chosen, **extra):
    """Only the fields Service/service_options and qualification.run read; not a scientific plan."""
    return dict(schema='cycle3_qualification_only_plan_v1', qualification_only=True, teacher=teacher,
                worker_inputs=worker_inputs(), topology=observed, placement=chosen, cpus=chosen['model_cpus'], **extra)


def read_exact(item):
    """Exact bytes of a descriptor (path, bytes, sha256); returns raw bytes."""
    path = cc.safe_path(item['path'])
    raw = path.read_bytes()
    cc.require(len(raw) == item['bytes'] and hashlib.sha256(raw).hexdigest() == item['sha256'], 'Exact bytes: ' + item['path'])
    return raw
