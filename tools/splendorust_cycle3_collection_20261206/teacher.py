"""Cycle-3 teacher loader: the adopted cycle2_r0 state-only export, and nothing else (design 7.1).

adapters.initialize() and adapters.initialize_reference() import this module as ``checkpoint`` and call
``load_candidate(item, boundary=...)`` exactly as they called the frozen RES3 loader
(tools/splendorust_live4096_resume3_20261123/checkpoint.py). The return value has the same shape:
``(model, manifest)``, an eval-mode EntityTransformer and the export manifest (the adapters read
manifest['model_id'], manifest['checkpoint'] and manifest['source_checkpoint']). The RES3 loader refuses
cycle2_r0 (its weights table names only parent, larger_r0 and larger_r1). The R2 live loader
(tools/splendorust_cycle2_live_recovery_20261201/checkpoint.py) accepts cycle2_r0, but it also accepts the
prepared_clone03 "cycle2_r0" clone, which holds larger_r0's bytes. So this module binds exact constants
(taken from the adoption record 0be3dc5a... and the export files) around the R2 loader.

load_candidate runs five steps in this order; a refusal names its step:
  1. read the adoption record by exact bytes and require each bound field to equal the constants;
  2. require the item to be exactly the adopted export manifest descriptor (path, bytes, sha256);
  3. read the manifest and require model_id == source_model_id == 'cycle2_r0', qualification_only False,
     the weights and group digests and every descriptor equal to the constants;
  4. load through the R2 loader (it re-reads model.bin and walks the training-record chain);
  5. re-check the loaded manifest, the restored weights digest and the three group digests.
Errors raised while reading (missing files, a boundary/deadline stop) propagate unchanged.
"""
import hashlib
from pathlib import Path

from . import common as c
from tools import future_training_rules_20261021 as guard
from tools.splendorust_collection4096_resume_20261118_v2.collection.storage import parse_bytes
from tools.splendorust_cycle2_live_recovery_20261201 import checkpoint as _r2

MODEL_ID = 'cycle2_r0'
WEIGHTS = 'b1cfd8a0b8aa839dd365524d93878b467145d00b4c87adaeae79d1362ff1a323'
GROUPS = dict(shared='53849c3bf5678277b46dbd078aac6fa3601a3e99c55790c74700c6a86efe0572',
              policy='776fb94089c45195cefe1025e48b5571ede3b07850986f3fc4d9ecb7e38df31f',
              value='be2287498a1faa8de17e7ca0a3b6c645c3f45dca9bae250c6f8087b9ba5665b8')

ADOPTION = dict(path='outputs/splendorust_cycle2_adoption_20261204_01/adoption.json', bytes=6721,
                sha256='0be3dc5aa7ad22659cbcfbc59544a44f4cf2cada007fc56f20a3826a6daeed0b')
ADOPTION_FILE = c.ROOT / ADOPTION['path']
ADOPTION_SCHEMA = 'splendor_working_reference_adoption_v2'

_PREP2 = 'outputs/splendorust_cycle2_preparation_20261125_01/'
_EXPORT = _PREP2 + 'live/downstream_c201_01/prepared/effective/checkpoints/cycle2_r0/' + WEIGHTS + '/'
_FIT = _PREP2 + 'training/downstream_c201_01/scientific_driver/phases/fit_r0/worker/checkpoints/7111/'
STATE_EXPORT = dict(path=_EXPORT + 'checkpoint_manifest.json', bytes=5340,
                    sha256='bbe30d7e7456ca047c81dbfc1a0a980da7d44714e9b436be05f6f23f1fda516b')
MODEL_BIN = dict(path=_EXPORT + 'model.bin', bytes=19123540,
                 sha256='0a342b31de640b441ef8ae449286e16f40a3d570d62a7c3537bcb709766ac1e1')
STATE_TENSORS = dict(path=_EXPORT + 'state_tensors.json', bytes=16728,
                     sha256='3e725db690746be9a7722e049c1314591fa10224a58a363289a49c4ca012473a')
SOURCE_CHECKPOINT = dict(path=_FIT + 'checkpoint.pt', bytes=57480552,
                         sha256='71670d7e2e0f55b7e2890652ddf8741c48521b3549d9c1c2518d917ba91ea2d2')
SOURCE_MANIFEST = dict(path=_FIT + 'checkpoint_manifest.json', bytes=4025,
                       sha256='8e7d7584a69eb5d3aea16f40bdabbc3dc72ce425435b8975afc56c4fa32d5f74')
SOURCE_TENSOR_MANIFEST = dict(path=_FIT + 'tensor_manifest.json', bytes=108338,
                              sha256='1311825e8ec31e4e5e996112197477cc90d1de0486667595c3d3ad7c82d3664d')
SOURCE_COMMITMENT = dict(
    path=_PREP2 + 'training/downstream_c201_01/scientific_driver/phases/commit_both_models/worker/all_models_committed.json',
    bytes=6575, sha256='0c667954ee8e0a47fc937aa392830cdbce0e41c467f360d5afeafcc40c9806aa')
MODEL_DEFINITION = dict(path='outputs/external_opponent_search_20261018_02/splendorust/research/architecture_pivots/models.py',
                        bytes=10059, sha256='0a554cd2a7b21b76a00add1157ab10b9cbdadd94b2b0e82097da2d9c06054417')
RESEARCH_PROFILE = dict(
    path=_PREP2 + 'live/downstream_c201_01/prepared/effective/profiles/cycle2_r0/research/legacy_p3_q512.json',
    bytes=16748, sha256='1601c2ed3b8f4a9ece8d8a22e624ad5916091a9da535192a7a47d82f311c1dee')

STATE_SCHEMA = 'cycle2_state_only_checkpoint_v1'
MANIFEST_KEYS = frozenset({'schema', 'model_id', 'checkpoint', 'tensor_manifest', 'source_commitment', 'source_manifest',
                           'source_checkpoint', 'source_tensor_manifest', 'metadata', 'source_model_id',
                           'model_definition', 'only_model_tensor_bytes', 'optimizer_or_rng_in_live_state',
                           'qualification_only'})
MANIFEST_DESCRIPTORS = dict(checkpoint=MODEL_BIN, tensor_manifest=STATE_TENSORS, source_checkpoint=SOURCE_CHECKPOINT,
                            source_manifest=SOURCE_MANIFEST, source_tensor_manifest=SOURCE_TENSOR_MANIFEST,
                            source_commitment=SOURCE_COMMITMENT, model_definition=MODEL_DEFINITION)
ADOPTION_DESCRIPTORS = dict(state_export=STATE_EXPORT, model_checkpoint=MODEL_BIN, source_checkpoint=SOURCE_CHECKPOINT,
                            source_commitment=SOURCE_COMMITMENT, research_profile=RESEARCH_PROFILE)


class TeacherRefusal(ValueError):
    """A cycle-3 teacher binding check failed; ``step`` is the load_candidate step (1-5) that refused."""
    def __init__(self, step, message):
        super().__init__(f'CYCLE3_TEACHER step {step}: {message}')
        self.step = step


def _require(step, value, message):
    if not value:
        raise TeacherRefusal(step, message)


def _descriptor(value):
    return (type(value) is dict and set(value) == {'path', 'bytes', 'sha256'} and type(value['path']) is str
            and type(value['bytes']) is int and type(value['sha256']) is str)


def check_adoption(boundary=lambda: None):
    """Step 1: the adoption record by exact bytes, and each bound field equal to the constants."""
    _require(1, c.TEACHER == MODEL_ID and c.WEIGHTS == WEIGHTS, 'Collector teacher constants equal the binding')
    boundary()
    raw = Path(ADOPTION_FILE).read_bytes()
    _require(1, len(raw) == ADOPTION['bytes'] and hashlib.sha256(raw).hexdigest() == ADOPTION['sha256'],
             'Exact adoption record bytes')
    record = parse_bytes(raw)
    _require(1, record['schema'] == ADOPTION_SCHEMA, 'Adoption record schema')
    _require(1, record['working_reference'] == record['data_teacher'] == record['designated_candidate'] == MODEL_ID,
             'Adopted working reference and data teacher')
    _require(1, record['weights_sha256'] == WEIGHTS, 'Adopted weights')
    for key, expected in ADOPTION_DESCRIPTORS.items():
        _require(1, record[key] == expected, 'Adopted descriptor ' + key)
    _require(1, record['identity'] == dict(catalogue_sha256=guard.CATALOGUE_SHA256, origin='generated_under_declared_rules',
                                           ruleset_id=guard.RULESET_ID, turn_contract=guard.TURN_CONTRACT),
             'Adopted corrected-rules identity')
    played = record['live_played_weights_by_cell']
    _require(1, type(played) is dict and played and all(value == [WEIGHTS] for value in played.values()),
             'Adopted live-played weights')
    return record


def check_item(item):
    """Step 2: the item is exactly the adopted export manifest descriptor."""
    _require(2, _descriptor(item) and item == STATE_EXPORT, 'Exact adopted cycle2_r0 export manifest descriptor')


def check_manifest(item, boundary=lambda: None):
    """Step 3: the manifest's identity, weights, groups and every descriptor equal the constants."""
    manifest = c.read_artifact(item, boundary)
    _require(3, type(manifest) is dict and set(manifest) == MANIFEST_KEYS and manifest['schema'] == STATE_SCHEMA,
             'Exact state-only export schema')
    _require(3, manifest['model_id'] == manifest['source_model_id'] == MODEL_ID, 'model_id == source_model_id == cycle2_r0')
    _require(3, manifest['qualification_only'] is False, 'Not a qualification-only clone')
    _require(3, manifest['only_model_tensor_bytes'] is True and manifest['optimizer_or_rng_in_live_state'] is False,
             'Model tensor bytes only')
    meta = manifest['metadata']
    _require(3, meta['weights_sha256'] == WEIGHTS and meta['group_sha256'] == GROUPS, 'Exact weights and group digests')
    _require(3, meta['fit_id'] == MODEL_ID and meta['qualification_only'] is False, 'Exact committed cycle2_r0 fit')
    for key, expected in MANIFEST_DESCRIPTORS.items():
        _require(3, manifest[key] == expected, 'Exact export descriptor ' + key)
    return manifest


def load_r2(item, boundary=lambda: None):
    """Step 4: the R2 live loader (bit-preserving state-only construction and training-record chain)."""
    return _r2.load_candidate(item, boundary=boundary)


def check_loaded(model, loaded, manifest):
    """Step 5: the loaded manifest is the checked one; restored weights and groups equal the constants."""
    _require(5, loaded == manifest, 'Loaded manifest equals the checked manifest')
    _require(5, _r2.architecture.state_digest(model) == WEIGHTS, 'Restored weights digest')
    _require(5, _r2.architecture.group_digests(model) == GROUPS, 'Restored group digests')
    _require(5, model.training is False, 'Restored model in eval mode')


def load_candidate(item, *, boundary=lambda: None):
    check_adoption(boundary)
    check_item(item)
    manifest = check_manifest(item, boundary)
    model, loaded = load_r2(item, boundary)
    check_loaded(model, loaded, manifest)
    return model, loaded
