"""Explicit cycle identity and exclusive evidence paths; no model execution."""
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

from tools.splendorust_future_pause_20261122.receipts import safe_path, _path_parts, _not_link

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = 'tools.splendorust_cycle2_training_downstream_20261129'
STUDY = 'splendorust_cycle2_20261125_v1'
OUTPUT = 'outputs/splendorust_cycle2_training_20261125_01'
PREPARATION = 'outputs/splendorust_cycle2_preparation_20261125_01/training'
FIT_IDS = ('cycle2_r0', 'cycle2_r1')
SEEDS = (202611071, 202611072)
IDENTITY = dict(ruleset_id='splendor_base_qualified_rules_20261018_v1',
    catalogue_sha256='db4776918e612eee5a6f2617719c85ec5f413d592bbab0a64058babc83a70312',
    turn_contract='atomic_prereveal_completed_turn_v1', origin='generated_under_declared_rules')
PARENT_WEIGHTS = '1965afb0043dfb5a49d2e18aa3f4417c3d147331336af739b3c4051c69125aeb'
PARENT_MANIFEST = dict(path='outputs/splendorust_training4096_20261120_01/jobs/larger_r0/worker/checkpoints/7101/checkpoint_manifest.json',
    bytes=3547, sha256='559c0e9093816b24ae5014e9fdc0196f7b7dfdd3ee41c471f9a405b488d9fea0')
PARENT_CHECKPOINT = dict(path='outputs/splendorust_training4096_20261120_01/jobs/larger_r0/worker/checkpoints/7101/checkpoint.pt',
    bytes=57480232, sha256='8cbd1eafa6742a52474eb777dd0365e7092ec4cc7b36ea41e949808a20f598a0')
PARENT_EXPORT = dict(path='outputs/splendorust_live4096_preparation_20261120_02/checkpoints/larger_r0/'+PARENT_WEIGHTS+'/checkpoint_manifest.json',
    bytes=4589, sha256='98c0cb03809798401d0536fc55bae1e56b0816e67065e8635ad05ee070691c76')
EF8A_ANCHOR = 'ef8a4521cd6c03c7075f15efee23f4cde6ec94d1b5398765cf0c24a09ad745cb'
MODEL_SOURCE_SHA = '0a554cd2a7b21b76a00add1157ab10b9cbdadd94b2b0e82097da2d9c06054417'
PARAMETERS = 4780883
RECIPE = dict(optimizer='AdamW', learning_rate=1e-5, betas=[.9,.999], epsilon=1e-8,
    weight_decay=1e-4, amsgrad=False, foreach=False, fused=False, gradient_norm_cap=1.,
    batch_size=32, passes=1, scope='joint', policy_loss_weight=1., value_loss_weight=1.,
    value_reduction='mean_of_two_signed_outputs', batch_reduction='mean_actual_batch_size_equal_record_weights',
    precision='float32', device='cpu', optimizer_initialization='fresh',
    checkpoint_selection='fixed_final_update_only', order='seeded_hash_permutation_all_eligible_roots_once')


def require(condition, message):
    if not condition: raise ValueError('CYCLE2 TRAINING: '+message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value): return hashlib.sha256(canonical(value).encode()).hexdigest()


def _unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, 'Duplicate JSON key'); result[key] = value
    return result


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=_unique,
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError('Nonfinite JSON constant')))


def resolve(item):
    require(type(item) is dict and set(item)=={'path','bytes','sha256'}, 'Exact file descriptor')
    require(type(item['bytes']) is int and item['bytes'] >= 0 and type(item['sha256']) is str
        and len(item['sha256'])==64 and all(x in '0123456789abcdef' for x in item['sha256']), 'Strict descriptor values')
    return safe_path(ROOT, item['path'])


def artifact(path):
    path=Path(path).absolute(); name=path.relative_to(ROOT).as_posix(); path=safe_path(ROOT,name)
    with path.open('rb') as stream: sha=hashlib.file_digest(stream,'sha256').hexdigest()
    return dict(path=name,bytes=path.stat().st_size,sha256=sha)


def verify(items,boundary=lambda:None):
    for item in items:
        boundary(); require(artifact(resolve(item))==item, 'Authenticated unchanged input '+item['path'])


def read_bound(item,boundary=lambda:None):
    verify([item],boundary); return read(resolve(item))


def destination(path):
    path=Path(path).absolute(); name=path.relative_to(ROOT).as_posix(); _path_parts(name)
    require(any(name.startswith(prefix+'/') for prefix in (OUTPUT,PREPARATION)), 'New training/preparation output only')
    parent=ROOT
    for part in name.split('/')[:-1]:
        parent=parent/part
        if not parent.exists(): parent.mkdir()
        _not_link(parent)
    return safe_path(ROOT,name,existing=False)


def save(path,value):
    path=destination(path); require(not path.exists(),'Exclusive evidence publication')
    pending=path.with_name(path.name+'.pending')
    with pending.open('xb') as stream:
        stream.write((canonical(value)+'\n').encode()); stream.flush(); os.fsync(stream.fileno())
    require(not path.exists(),'Never replace evidence'); os.rename(pending,path)
    return artifact(path)


def now(): return datetime.now(timezone.utc).isoformat()


def validate_plan(plan):
    require(plan['schema']=='cycle2_plan_v1' and plan['identity']==IDENTITY, 'Exact corrected cycle2 plan')
    teacher=plan['teacher']; training=plan['training']
    require(teacher['model_id']=='larger_r0' and teacher['weights_sha256']==PARENT_WEIGHTS
        and teacher['source_checkpoint']==PARENT_CHECKPOINT and teacher['export_manifest']==PARENT_EXPORT,
        'Adopted larger_r0 is the only initializer and teacher; EF8A is an anchor only')
    require(training['games']==4096 and type(training['games']) is int and training['assessment_games']==256
        and type(training['assessment_games']) is int and training['fit_ids']==list(FIT_IDS)
        and training['seeds']==list(SEEDS) and training['recipe']==RECIPE, 'Fixed two-fit one-pass recipe')
    require(type(plan['source_inputs']) is list and plan['source_inputs'], 'Frozen implementation inputs')
    require(type(plan['adoption']) is dict, 'Explicit user-authorized adoption receipt')
    return plan


def dimensions(n):
    require(type(n) is int and 1<=n<=4096*2000, 'Bounded actual eligible training roots')
    steps=(n+31)//32
    return dict(rows=n,steps=steps,final_batch=(n-1)%32+1,retained_steps=sorted({0,steps-1,steps}))


def fit_identity(fit_id):
    require(fit_id in FIT_IDS,'Only two prospectively fixed fits')
    repetition=FIT_IDS.index(fit_id)
    return dict(fit_id=fit_id,repetition=repetition,seed=SEEDS[repetition])
