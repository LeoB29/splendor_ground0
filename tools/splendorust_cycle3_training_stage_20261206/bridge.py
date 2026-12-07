"""Declared-edit source bridge for the cycle-3 trainer TR3 (6 December 2026).

Design: docs/engineering/splendorust_cycle3_training_design_20261206.md, B.3, B.6, B.7 and G.2. Pattern:
tools/splendorust_cycle3_20261206/bridge.py (frozen) and tools/splendorust_cycle3_rerun_20261206/bridge.py.

TR3 = tools/splendorust_cycle3_training_20261206/ is forced by the frozen root (R3/execution.py:28 names its worker).
Every TR3 module is a copy of the frozen cycle-2 trainer TR2 (tools/splendorust_cycle2_training_downstream_20261129/)
with ONLY the replacements declared below. TR3 has no new module; its tests live in this package (tests/).

render() refuses an original whose sha256 differs from its pin, or a replacement whose site count is not exactly the
declared count, and keeps each original's line endings. write(base) renders all eight copies in memory first (any
refusal writes nothing), then creates a FRESH TR3 folder and each file with open 'xb'; it never completes or overwrites
an existing folder, and refuses the repository itself unless allow_repository=True: only cli.render passes that, after
the collection admission and the no-pending-rerun check (B.7: TR3 must not exist at its forced path before then).
verify(base) first checks the folder layout (review 01, N1/N2): exactly the eight rendered .py files, no other file,
no subfolder, no __pycache__ (always run python with -B), and names a partial TR3 left by a failed write. It then proves
every copy equals render(original), that every module imported unchanged and every file this package relies on still
has its pinned bytes, that the frozen cycle-3 and rerun bridges still verify, and that the rendered TR3 keeps no
cycle-2 string except the deliberately kept ones (regrep, D2). package_files() refuses a __pycache__ in GL3 and binds
every other GL3 file (any extra file then differs from the package review).

Standard library only (its CLI also calls verify_runtime_sources() first). CLI (from the repository root):
  python -B -m tools.splendorust_cycle3_training_stage_20261206.bridge verify [--base DIR]
  python -B -m tools.splendorust_cycle3_training_stage_20261206.bridge render --base DIR   (DIR outside the repository)
"""
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = 'cycle3_training_source_bridge_v1'
PACKAGE = 'tools/splendorust_cycle3_training_20261206'          # TR3, forced by R3/execution.py:28
MODULE = 'tools.splendorust_cycle3_training_20261206'
GL3 = 'tools/splendorust_cycle3_training_stage_20261206'       # this package
GL3_MODULES = ('__init__.py', 'admission.py', 'bridge.py', 'cli.py', 'request.py', 'same_training.py', 'stage.py')
NEW_MODULES = ()                                                # TR3 holds copies only
TR2 = 'tools/splendorust_cycle2_training_downstream_20261129/'

ORIGINALS = {name: TR2 + name for name in ('__init__.py', 'common.py', 'corpus.py', 'fit.py', 'offline.py',
                                           'qualification.py', 'seal.py', 'worker.py')}

ORIGINAL_SHA256 = {
    TR2 + '__init__.py': 'e3dffe00365f3f50b755c8b7fb164f751d94d0c1448f4ec0997a63c33b3a11f2',
    TR2 + 'common.py': '7c7f187f52b88d1ab848eb74401f778b433c83b65228b40ca06a92d0fa53ba52',
    TR2 + 'corpus.py': '5c8be22b85ea2d38f3af59c461f1e241484397a22b37ab1c041f79a344b72249',
    TR2 + 'fit.py': 'c2af3778077f4567870ca2b4bf8551492c94a32fa35b734bc016b5ec8f92a82b',
    TR2 + 'offline.py': '97608c59f04b74ea1fd51fdc8a1129f723650d4d8c52e395483a1aea1a9d54f0',
    TR2 + 'qualification.py': 'e3343c271942eb1f2326e51cfb1329acb9eb00589eeee408aa7581305c9f0d41',
    TR2 + 'seal.py': '12adab0a69c327f2ea0007088310bb8e445fa261abf4efd46a4e9516eeabd7ff',
    TR2 + 'worker.py': 'da8f88ed9eb6c8081b684963770a1f5afbcbc69ad62f634a6ad534a2960cc431',
}

# Imported unchanged by TR3 (directly, or on the parent route through R2), hash-bound here, never copied.
IMPORTED_UNCHANGED = {
    'tools/splendorust_future_pause_20261122/receipts.py':
        '6d6fbf4bc01f8ecb7474167aecfeccaa0eb6a9388ca13a59fa8c32e8e5d72433',      # common: safe paths
    'tools/splendorust_full_corpus_20261110/targets.py':
        'da05958adbf9cd36576db189bc2f8f716b5ee5417f39c0702206e51b39ae69b0',      # corpus/fit/offline: targets
    'tools/splendorust_full_corpus_20261110/fit.py':
        '63234a14bc5b75314552832814e1719f7a4d70162406c2397404aa1225b73c71',      # fit: optimizer, tensor trees
    'tools/splendorust_data_size_20261113/fit.py':
        'cce25b1f00ef7d0a574f43359698a0b060dcd348cfd2de1527f7f0fd23dbc81e',      # fit: recorded_step, compare_update
    'tools/splendorust_selfplay_pilot_resume2_20261103/training.py':
        'f34d4f17dda9b10a849ba18ff974f0a1906d243c1fda20e615030837c20ddafe',      # fit: architecture
    'tools/splendorust_live4096_20261120/checkpoint.py':
        '0ade38d22256a2710b34fe04ffa9a39b339d7b30dd4462c6a2c06348cdffc0da',      # fit/offline: the EF8A anchor route
    'tools/splendorust_cycle2_live_recovery_20261201/checkpoint.py':
        'd24e6384d3c5fd854d4bc8d780118df84d2d079bbe603dcd5bd674e698864851',      # fit/offline: the cycle2_r0 parent route
    'tools/splendorust_cycle2_live_recovery_20261201/common.py':
        '34ed7fb78707be9bb63830230da379df77ce449dc6df80fcc24e662bca034685',      # R2 MODEL_IDS (accepts cycle2_r0)
    'tools/splendorust_cycle2_downstream_20261129/training_execution.py':
        '8c7e10fc5b2ef09c83d641bbe4448b088ad338bb982bf80fd17cf2bfa4491441',      # R2 -> TR2 seal: cycle-2 commitment exits
    'tools/future_training_rules_20261021.py':
        '04648ad21ebe1f568e853f0c9d5590788cb5e4b404158d7d088e37b7f253b177',      # worker: SOURCE_HASHES
    'tools/splendorust_cycle3_collection_20261206/data.py':
        'fbf9d2ba7d9aa3f30fe51a36216d9175ebb56a46d9f155443611d3310d358a02',      # corpus/qualification: loader (= v3 bytes)
    'tools/splendorust_cycle3_collection_20261206/schedule.py':
        '435f7eb40c8c6a1f2de4792b5b1ea1ccc51bfe3f3b747a30582211fc38b00621',      # corpus/qualification: cycle-3 schedule
    'tools/splendorust_cycle3_20261206/execution.py':
        '77319219027b47437d6236dae3431688390f06551b22cf3e8ba908f450ae7dbb',      # validate_exit, worker
}

# Frozen files the glue (this package) relies on. R3/C3 new modules are not pinned by the frozen bridge (review N8).
R3 = 'tools/splendorust_cycle3_20261206/'
C3 = 'tools/splendorust_cycle3_collection_20261206/'
RR3 = 'tools/splendorust_cycle3_rerun_20261206/'
RELIED_ON = {
    R3 + '__init__.py': '1aa686a3951e35165f95d9d20e3296f9c14dbdd35d6535e57300c450da943045',
    R3 + 'audit_cache.py': '9b90f6784b5e11a8726282ec287c534284aa36fbe9f84861c25f8995f3212c39',
    R3 + 'bridge.py': 'c7938766d71c17abd7eb3de63f00e862660009ed9dbbf7883173cab2683823e4',
    R3 + 'collection_stage.py': '328f7a08e246f5a9e852423039d542c89a767afcf608623fe8521b2fd4e2e081',
    R3 + 'common.py': 'e1519162199303b88610796de91b668c0759cae6a3db1376077a0d61c18aef22',
    R3 + 'custody.py': '9438f657c65c345331afac58791d3cc1d439761ce3cc94023f6fbefefd2bad12',
    R3 + 'cycle_clock.py': '91e06b73aae239e413880889ea5d62a97999b7ed878f939a7a0e042732adae28',
    R3 + 'execution.py': '77319219027b47437d6236dae3431688390f06551b22cf3e8ba908f450ae7dbb',
    R3 + 'launch.py': '1c096f2ad830e074a14cb9eca911b2ee6d912193fc7e92860bc6ede94b116392',
    R3 + 'pipeline.py': '4632db1ffaa1aea87d0b452db2f68c18ab221c9cbceea96d55d70f88d683d352',
    R3 + 'plan.py': '9b3d3d689c63e8bca7ddd0b2ccc5fd4966390ab901f71625850185f7be598054',
    R3 + 'reservation.py': '92ccd8221b7bce073acfc9d830e6e125d35e53cce932d8f878d68b7fcba9e9d1',
    R3 + 'stage_preparation.py': 'd2f6b984f009b8e2d4460409fea3b19777f4e4949636389a6722ec094dd07990',
    C3 + '__init__.py': '87dd5fd7f01066d0db11ffd3698012a8e78b707e5bcc1bc3cede773423f7b882',
    C3 + 'adapters.py': '43fec78850497f2af9e5d8e65ab22ed784e1eaf4fcb5de7ee3bd4691d5c4404a',
    C3 + 'audit.py': '4286cb2ff30780b2f2887ada827dd560e643c42ba63a6795efebb88056fecb74',
    C3 + 'collector.py': '7f48d04dcd6bc53620d0c2a370614301886ae682bf1f14d5b92ebcbf1a3650b2',
    C3 + 'common.py': '59959785ddba9f2f5a571e3bdb2b155b0852e0d3682891af31151feb5f0d2661',
    C3 + 'control.py': '2bc889a08fd192ff039187a70e59b8517dd406a8c57459af38947581716ea6bb',
    C3 + 'data.py': 'fbf9d2ba7d9aa3f30fe51a36216d9175ebb56a46d9f155443611d3310d358a02',
    C3 + 'owner.py': 'd3ee2e8bdace6a0a6cdbfe013082843e84e99188edfe44138d8eeb10c2b01ecf',
    C3 + 'preparation.py': '7fc79643841787289f406f68dd1c811b5c6d63c1accb8c388a44cf9602642f3b',
    C3 + 'qualification.py': '5d22373107d29af25ead247c68a6786fd1ddb52b32850eadd72b898fb45ab6d2',
    C3 + 'replay.py': '014353cca8137b283c3488ba2c0b54b4ebe518b37b0c4aada47fce96020a7153',
    C3 + 'schedule.py': '435f7eb40c8c6a1f2de4792b5b1ea1ccc51bfe3f3b747a30582211fc38b00621',
    C3 + 'service.py': 'affd7a08f6cd8763041b24a2eb1972f67d02cc9b5afe4c6fcba20df6ce960950',
    C3 + 'teacher.py': '1fc2ebafd801d74cb4850a7c7527729008e3b9d96913ffdafebd280e5ed3bfb5',
    RR3 + '__init__.py': '8da1b7431228c4c12852cf4cb2d44c0de8d10041de7e86203ce114d1cbb81630',
    RR3 + 'bridge.py': '338a9e07adac5438f9c9aeb93600b889fb4aee441ea55fd9962ba40d88d2b4f7',
    RR3 + 'cli.py': '5624210dc40d56b2aec4324dd04cb53eee9e1c74ceed7a399bb52ec1360ae266',
    RR3 + 'diagnose.py': 'b3a7fd8705062f857abbf9167bfa717c328fadf74b2e84a925a2a2d2e47bf7b4',
    RR3 + 'launch.py': 'd0b845afc48929d3141fe93640db177ef5b7633503819673dca0d6fb4d8cc4d8',
    RR3 + 'pipeline.py': '2a9b97eeb24f0580e9b34566e4d7a68bef99c78f1fe2fdc409ed7d73c05e39f1',
    RR3 + 'rerun.py': '79e916cb6e6fd0aba00c7db27bcb7e7d751cde5aa4235e9e4225c6156ede8700',
    'tools/splendorust_phased_verification_20261124/content.py':
        '1561a8bb589569d994e413212aaa33d237651db952bf089a23f87920e44a9cba',
}

# The roots TR3 writes (common.OUTPUT and common.PREPARATION after the edits below).
TRAINER_OUTPUT = 'outputs/splendorust_cycle3_training_20261206_01'
TRAINER_PREPARATION = 'outputs/splendorust_cycle3_preparation_20261206_01/training'

# Parent: the adopted cycle2_r0 (adoption 0be3dc5a...), the cycle-2 fit_r0 endpoint at step 7111.
PARENT_WEIGHTS = 'b1cfd8a0b8aa839dd365524d93878b467145d00b4c87adaeae79d1362ff1a323'
OLD_WEIGHTS = '1965afb0043dfb5a49d2e18aa3f4417c3d147331336af739b3c4051c69125aeb'  # larger_r0 (lineage only)
PREP2 = 'outputs/splendorust_cycle2_preparation_20261125_01/'
INITIALIZATION = 'adopted_cycle2_r0_model_only_fresh_AdamW_and_seeded_RNG'

OLD_R3_EXECUTION = '    from tools.splendorust_cycle2_20261125.execution_v4 import validate_exit\n'
NEW_R3_EXECUTION = '    from tools.splendorust_cycle3_20261206.execution import validate_exit  # cycle 3: the frozen R3 executor\n'
OLD_LOADER = 'from tools.splendorust_cycle2_collection_20261125_v3 import data as source, schedule\n'
NEW_LOADER = ('from tools.splendorust_cycle3_collection_20261206 import data as source, schedule'
              '  # cycle 3: C3 (data.py = v3 bytes)\n')
OLD_TEACHER = "accepted['teacher']['model_id']=='larger_r0'"
NEW_TEACHER = "accepted['teacher']['model_id']==c.PARENT_MODEL"

# copy -> [(before, after, exact occurrence count)]; '\n' stands for the original's own line ending.
EDITS = {
    '__init__.py': [
        ('"""Separate corrected-rules training cycle from the adopted larger_r0 state."""\n',
         '"""Separate corrected-rules training cycle (cycle 3, 6 Dec 2026) from the adopted cycle2_r0 state."""\n', 1),
    ],
    'common.py': [
        # C1 package, study (order key), roots, fit ids and seeds (plan 32768a6a...; B.5).
        ("PACKAGE = 'tools.splendorust_cycle2_training_downstream_20261129'\n"
         "STUDY = 'splendorust_cycle2_20261125_v1'\n"
         "OUTPUT = 'outputs/splendorust_cycle2_training_20261125_01'\n"
         "PREPARATION = 'outputs/splendorust_cycle2_preparation_20261125_01/training'\n"
         "FIT_IDS = ('cycle2_r0', 'cycle2_r1')\n"
         "SEEDS = (202611071, 202611072)\n",
         "PACKAGE = '" + MODULE + "'\n"
         "STUDY = 'splendorust_cycle3_20261206_v1'\n"
         "OUTPUT = '" + TRAINER_OUTPUT + "'\n"
         "PREPARATION = '" + TRAINER_PREPARATION + "'\n"
         "FIT_IDS = ('cycle3_r0', 'cycle3_r1')\n"
         "SEEDS = (202612061, 202612062)\n", 1),
        # C2 the parent: adopted cycle2_r0 (B.4), its commitment, the adoption and the warm-start lineage.
        ("PARENT_WEIGHTS = '" + OLD_WEIGHTS + "'\n"
         "PARENT_MANIFEST = dict(path='outputs/splendorust_training4096_20261120_01/jobs/larger_r0/worker/checkpoints/7101/checkpoint_manifest.json',\n"
         "    bytes=3547, sha256='559c0e9093816b24ae5014e9fdc0196f7b7dfdd3ee41c471f9a405b488d9fea0')\n"
         "PARENT_CHECKPOINT = dict(path='outputs/splendorust_training4096_20261120_01/jobs/larger_r0/worker/checkpoints/7101/checkpoint.pt',\n"
         "    bytes=57480232, sha256='8cbd1eafa6742a52474eb777dd0365e7092ec4cc7b36ea41e949808a20f598a0')\n"
         "PARENT_EXPORT = dict(path='outputs/splendorust_live4096_preparation_20261120_02/checkpoints/larger_r0/'+PARENT_WEIGHTS+'/checkpoint_manifest.json',\n"
         "    bytes=4589, sha256='98c0cb03809798401d0536fc55bae1e56b0816e67065e8635ad05ee070691c76')\n",
         "# Cycle 3: the adopted cycle2_r0 (adoption 0be3dc5a...) is the explicitly identified warm start (its lineage is\n"
         "# PARENT_LINEAGE). Model tensors come through the R2 route (fit.load_parent), never an old optimizer.\n"
         "PARENT_MODEL = 'cycle2_r0'\n"
         "PARENT_WEIGHTS = '" + PARENT_WEIGHTS + "'\n"
         "_PREP2 = '" + PREP2 + "'\n"
         "_FIT = _PREP2+'training/downstream_c201_01/scientific_driver/phases/fit_r0/worker/checkpoints/7111/'\n"
         "PARENT_MANIFEST = dict(path=_FIT+'checkpoint_manifest.json',\n"
         "    bytes=4025, sha256='8e7d7584a69eb5d3aea16f40bdabbc3dc72ce425435b8975afc56c4fa32d5f74')\n"
         "PARENT_CHECKPOINT = dict(path=_FIT+'checkpoint.pt',\n"
         "    bytes=57480552, sha256='71670d7e2e0f55b7e2890652ddf8741c48521b3549d9c1c2518d917ba91ea2d2')\n"
         "PARENT_EXPORT = dict(path=_PREP2+'live/downstream_c201_01/prepared/effective/checkpoints/cycle2_r0/'+PARENT_WEIGHTS+'/checkpoint_manifest.json',\n"
         "    bytes=5340, sha256='bbe30d7e7456ca047c81dbfc1a0a980da7d44714e9b436be05f6f23f1fda516b')\n"
         "PARENT_COMMITMENT = dict(path=_PREP2+'training/downstream_c201_01/scientific_driver/phases/commit_both_models/worker/all_models_committed.json',\n"
         "    bytes=6575, sha256='0c667954ee8e0a47fc937aa392830cdbce0e41c467f360d5afeafcc40c9806aa')\n"
         "ADOPTION = dict(path='outputs/splendorust_cycle2_adoption_20261204_01/adoption.json',\n"
         "    bytes=6721, sha256='0be3dc5aa7ad22659cbcfbc59544a44f4cf2cada007fc56f20a3826a6daeed0b')\n"
         "INITIALIZATION = '" + INITIALIZATION + "'\n"
         "BOOTSTRAP_SEED = 202612063\n"
         "PARENT_LINEAGE = dict(model_id=PARENT_MODEL, weights_sha256=PARENT_WEIGHTS, source_manifest=PARENT_MANIFEST,\n"
         "    source_checkpoint=PARENT_CHECKPOINT, commitment=PARENT_COMMITMENT, adoption=ADOPTION,\n"
         "    fitted_from=dict(model_id='larger_r0', weights_sha256='" + OLD_WEIGHTS + "'),\n"
         "    role='explicitly identified corrected-rules warm start; model tensors only')\n", 1),
        # C3 error prefix.
        ("    if not condition: raise ValueError('CYCLE2 TRAINING: '+message)\n",
         "    if not condition: raise ValueError('CYCLE3 TRAINING: '+message)\n", 1),
        # C4 validate_plan: the approved cycle-3 plan (P3/cycle/plan.json), study id included.
        ("    require(plan['schema']=='cycle2_plan_v1' and plan['identity']==IDENTITY, 'Exact corrected cycle2 plan')\n",
         "    require(plan['schema']=='cycle3_plan_v1' and plan['identity']==IDENTITY and plan['study_id']==STUDY,\n"
         "        'Exact corrected cycle3 plan')\n", 1),
        # C5 teacher = parent = cycle2_r0.
        ("    require(teacher['model_id']=='larger_r0' and teacher['weights_sha256']==PARENT_WEIGHTS\n",
         "    require(teacher['model_id']==PARENT_MODEL and teacher['weights_sha256']==PARENT_WEIGHTS\n", 1),
        ("        'Adopted larger_r0 is the only initializer and teacher; EF8A is an anchor only')\n",
         "        'Adopted cycle2_r0 is the only initializer and teacher; EF8A is an anchor only')\n", 1),
        # C6 parent, initialization, no selection or refit, assessment models, bootstrap and the permanent anchor.
        ("        and training['seeds']==list(SEEDS) and training['recipe']==RECIPE, 'Fixed two-fit one-pass recipe')\n",
         "        and training['seeds']==list(SEEDS) and training['recipe']==RECIPE, 'Fixed two-fit one-pass recipe')\n"
         "    require(training['parent']==PARENT_MODEL and training['parent_weights_sha256']==PARENT_WEIGHTS\n"
         "        and training['parent_source_checkpoint']==PARENT_CHECKPOINT and training['parent_export']==PARENT_EXPORT\n"
         "        and training['initialization']==INITIALIZATION and all(training[k] is False for k in\n"
         "            ('checkpoint_selection','best_seed_selection','refit_after_assessment')),\n"
         "        'Explicitly identified cycle2_r0 warm start; fixed endpoints, no selection or refit')\n"
         "    assessment=plan['assessment']\n"
         "    require(assessment['models']==[PARENT_MODEL,*FIT_IDS,'EF8A_anchor'] and assessment['bootstrap_draws']==20000\n"
         "        and type(assessment['bootstrap_seed']) is int and assessment['bootstrap_seed']==BOOTSTRAP_SEED\n"
         "        and plan['permanent_anchor']['sha256']==EF8A_ANCHOR,\n"
         "        'Fixed descriptive models, bootstrap and permanent anchor')\n", 1),
        # C7 the exact adoption receipt.
        ("    require(type(plan['adoption']) is dict, 'Explicit user-authorized adoption receipt')\n",
         "    require(plan['adoption']==ADOPTION, 'Explicit user-authorized adoption receipt (cycle2_r0)')\n", 1),
    ],
    'corpus.py': [
        # K1 the cycle-3 collector's loader and schedule.
        (OLD_LOADER, NEW_LOADER, 1),
        # K2 collection exits are validated by the frozen R3 executor.
        (OLD_R3_EXECUTION, NEW_R3_EXECUTION, 1),
        # K3 the accepted collection's teacher is the parent cycle2_r0 (status label unchanged; C3 writes it).
        (OLD_TEACHER, NEW_TEACHER, 1),
    ],
    'fit.py': [
        # F1 the cycle2_r0 parent route (R2); the live4096 import stays: it is offline's EF8A anchor route.
        ("from tools.splendorust_live4096_20261120 import checkpoint as parent_export\n",
         "from tools.splendorust_live4096_20261120 import checkpoint as parent_export  # EF8A anchor route (offline)\n"
         "from tools.splendorust_cycle2_live_recovery_20261201 import checkpoint as parent_source  # cycle 3: cycle2_r0\n", 1),
        # F2 load_parent: the committed cycle2_r0 endpoint through R2 (validates the cycle-2 commitment first).
        ("    c.validate_plan(plan); c.verify([c.PARENT_MANIFEST,c.PARENT_CHECKPOINT,c.PARENT_EXPORT],boundary)\n"
         "    manifest,entries,raw=parent_export.source_model_bytes('larger_r0',boundary=boundary)\n"
         "    c.require(manifest['checkpoint']==c.PARENT_CHECKPOINT and manifest['metadata']['weights_sha256']==c.PARENT_WEIGHTS,\n"
         "        'Exact explicitly adopted source state')\n",
         "    c.validate_plan(plan)\n"
         "    c.verify([c.PARENT_MANIFEST,c.PARENT_CHECKPOINT,c.PARENT_EXPORT,c.PARENT_COMMITMENT,c.ADOPTION],boundary)\n"
         "    manifest,entries,raw=parent_source.source_model_bytes(c.PARENT_MODEL,c.PARENT_COMMITMENT,boundary=boundary)\n"
         "    c.require(manifest['source_model_id']==c.PARENT_MODEL and manifest['source_manifest']==c.PARENT_MANIFEST\n"
         "        and manifest['source_checkpoint']==c.PARENT_CHECKPOINT and manifest['metadata']['weights_sha256']==c.PARENT_WEIGHTS,\n"
         "        'Exact explicitly adopted source state')\n", 1),
        # F3 metadata and validate_metadata: the initialization label comes from common (cycle2_r0).
        ("        initialization='adopted_larger_r0_model_only_fresh_AdamW_and_seeded_RNG',\n",
         "        initialization=c.INITIALIZATION,\n", 2),
    ],
    'offline.py': [
        # O1 the plan's model order; the reference is the parent cycle2_r0.
        ("MODEL_IDS=('larger_r0',*c.FIT_IDS,'EF8A_anchor')", "MODEL_IDS=(c.PARENT_MODEL,*c.FIT_IDS,'EF8A_anchor')", 1),
        ("    if model_id=='larger_r0':return fit.load_parent(plan,boundary)\n",
         "    if model_id==c.PARENT_MODEL:return fit.load_parent(plan,boundary)\n", 1),
        ("summaries['larger_r0']['games']", "summaries[c.PARENT_MODEL]['games']", 1),
        ("        if model=='larger_r0':continue\n", "        if model==c.PARENT_MODEL:continue\n", 1),
        ("    for anchor in ('larger_r0','EF8A_anchor'):\n", "    for anchor in (c.PARENT_MODEL,'EF8A_anchor'):\n", 1),
        # O2 saved_state: EF8A keeps the live4096 route; cycle2_r0 uses the R2 route.
        ("    if model_id in ('larger_r0','EF8A_anchor'):\n"
         "        import numpy as np\n"
         "        import torch\n"
         "        _,entries,raw=fit.parent_export.source_model_bytes('parent' if model_id=='EF8A_anchor' else model_id,boundary=boundary)\n",
         "    if model_id in (c.PARENT_MODEL,'EF8A_anchor'):\n"
         "        import numpy as np\n"
         "        import torch\n"
         "        if model_id=='EF8A_anchor':_,entries,raw=fit.parent_export.source_model_bytes('parent',boundary=boundary)\n"
         "        else:_,entries,raw=fit.parent_source.source_model_bytes(c.PARENT_MODEL,c.PARENT_COMMITMENT,boundary=boundary)\n", 1),
        ("        reference='larger_r0',permanent_anchor='EF8A_anchor',", "        reference=c.PARENT_MODEL,permanent_anchor='EF8A_anchor',", 1),
        ("and value['reference']=='larger_r0' and", "and value['reference']==c.PARENT_MODEL and", 1),
        ("parent=saved_state('larger_r0',commitment,boundary)", "parent=saved_state(c.PARENT_MODEL,commitment,boundary)", 1),
        # O3 the plan's bootstrap seed (default argument, the fixed-settings check and the plan check).
        ('202611251', 'c.BOOTSTRAP_SEED', 3),
    ],
    'qualification.py': [
        (OLD_LOADER, NEW_LOADER, 1),
        (OLD_R3_EXECUTION, NEW_R3_EXECUTION, 1),
    ],
    'seal.py': [
        # S1 fit/audit exits are validated by the frozen R3 executor.
        ('    from tools.splendorust_cycle2_downstream_20261129.training_execution import validate_exit\n',
         '    from tools.splendorust_cycle3_20261206.execution import validate_exit  # cycle 3: the frozen R3 executor\n', 1),
        # S2 the sealed population's teacher is cycle2_r0.
        (OLD_TEACHER, NEW_TEACHER, 1),
        # S3 the commitment records and re-checks the warm-start lineage (cycle2_r0 <- larger_r0).
        ("        study_id=c.STUDY,models=models,parent_checkpoint=c.PARENT_CHECKPOINT,parent_weights_sha256=c.PARENT_WEIGHTS,\n",
         "        study_id=c.STUDY,models=models,parent_checkpoint=c.PARENT_CHECKPOINT,parent_weights_sha256=c.PARENT_WEIGHTS,\n"
         "        parent_lineage=c.PARENT_LINEAGE,\n", 1),
        ("        and value['parent_checkpoint']==c.PARENT_CHECKPOINT and value['parent_weights_sha256']==c.PARENT_WEIGHTS\n",
         "        and value['parent_checkpoint']==c.PARENT_CHECKPOINT and value['parent_weights_sha256']==c.PARENT_WEIGHTS\n"
         "        and value['parent_lineage']==c.PARENT_LINEAGE\n", 1),
    ],
    'worker.py': [
        ('"""Explicit component API for the native-owned cycle2 worker.\n',
         '"""Explicit component API for the native-owned cycle-3 training worker (frozen R3 execution.worker).\n', 1),
        # W1 fit ids cycle3_r0/r1 (R3/pipeline.py:228 and the plan).
        ("'cycle2_'+mode[-2:]", "'cycle3_'+mode[-2:]", 2),
        # W2 the startup receipt records the warm-start lineage.
        ("        parent_weights_sha256=c.PARENT_WEIGHTS,**c.IDENTITY))\n",
         "        parent_weights_sha256=c.PARENT_WEIGHTS,parent_lineage=c.PARENT_LINEAGE,**c.IDENTITY))\n", 1),
        # W3 the CLI delegates to the frozen R3 worker (the real entry is R3's _command, R3/execution.py:170-172).
        ('    from tools.splendorust_cycle2_downstream_20261129.training_execution import worker\n',
         '    from tools.splendorust_cycle3_20261206.execution import worker  # cycle 3: the frozen R3 executor\n', 1),
    ],
}

# D2: words of the rendered TR3 that still name cycle 2 or older studies, each kept on purpose.
REGREP = re.compile(r'larger_r0|cycle2_|20261[01]\d\d|execution_v4|splendorust_(cycle2|live4096|training4096)')
DELIBERATELY_KEPT = {
    # internal schema labels (design F6 / cycle-3 design 7.4) and the C3 acceptance status
    **{label: 'cycle2_* schema label kept (F6)' for label in (
        'cycle2_cache_v1', 'cycle2_cache_acceptance_v1', 'cycle2_checkpoint_v1', 'cycle2_checkpoint_manifest_v1',
        'cycle2_fit_result_v1', 'cycle2_fit_audit_v1', 'cycle2_one_pass_order_v1', 'cycle2_offline_result_v1',
        'cycle2_offline_audit_v1', 'cycle2_training_qualification_v1', 'cycle2_assessment_opened_v1',
        'cycle2_models_committed_v1')},
    'accepted_cycle2_collection': 'status written by the frozen C3 acceptance (owner.py:88)',
    'cycle2_r0': 'the parent and teacher id (plan training.parent)',
    'splendorust_cycle2_preparation_20261125_01': 'path of the parent files (cycle-2 fit_r0 endpoint, export, commitment)',
    'splendorust_cycle2_live_recovery_20261201': 'R2 parent route (B.4)',
    'splendorust_cycle2_adoption_20261204_01': 'the adoption receipt path',
    'splendorust_live4096_20261120': 'EF8A anchor route (offline)',
    'splendorust_full_corpus_20261110': 'qualified numerics import (targets, optimizer)',
    'splendorust_data_size_20261113': 'qualified numerics import (recorded_step)',
    'splendorust_selfplay_pilot_resume2_20261103': 'qualified architecture import',
    'splendorust_future_pause_20261122': 'safe-path receipts import',
    'larger_r0': 'lineage only (common.PARENT_LINEAGE fitted_from)',
    'splendor_base_qualified_rules_20261018_v1': 'the corrected ruleset id (IDENTITY, unchanged)',
    'future_training_rules_20261021': 'the corrected-rules guard (AGENTS.md)',
    INITIALIZATION: 'the cycle-3 initialization label (plan training.initialization)',
}
LINEAGE_ONLY = 'larger_r0'


def _require(value, message):
    if not value:
        raise ValueError('CYCLE3_TRAINING_BRIDGE: ' + message)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _artifact(path, root):
    raw = Path(path).read_bytes()
    return dict(path=Path(path).relative_to(root).as_posix(), bytes=len(raw), sha256=_sha(raw))


def copy_path(name, base=ROOT):
    _require(name in ORIGINALS, 'Declared copy: ' + name)
    return Path(base) / PACKAGE / name


def render(name, *, source_root=ROOT):
    """The exact bytes of a copy: its frozen original plus only the declared replacements."""
    _require(name in ORIGINALS, 'Declared copy: ' + name)
    original = ORIGINALS[name]
    raw = (Path(source_root) / original).read_bytes()
    _require(_sha(raw) == ORIGINAL_SHA256[original], 'Frozen original bytes: ' + original)
    text = raw.decode('utf-8')
    newline = '\r\n' if '\r\n' in text else '\n'
    _require(newline == '\n' or text.count('\n') == text.count('\r\n'), 'Uniform original line endings: ' + original)
    for before, after, count in EDITS.get(name, ()):
        before, after = before.replace('\n', newline), after.replace('\n', newline)
        _require(type(count) is int and count > 0 and text.count(before) == count,
                 f'Declared replacement site present exactly {count}x in {original}: {before[:70]!r}')
        text = text.replace(before, after)
        _require(text.count(after) >= count, f'Declared replacement applied in {name}: {after[:70]!r}')
    return text.encode('utf-8')


def rendered():
    return {name: render(name) for name in sorted(ORIGINALS)}


def is_repository(base):
    return Path(base).resolve() == ROOT.resolve()


def write(base, *, source_root=ROOT, allow_repository=False):
    """Render every copy in memory, then create a fresh TR3 folder and its files ('xb'). An existing folder (complete,
    partial or other) is never completed or overwritten: verify judges it. The repository needs allow_repository."""
    _require(not is_repository(base) or allow_repository is True,
             'TR3 is rendered into the repository only by cli.render, after admission (B.7)')
    data = {name: render(name, source_root=source_root) for name in ORIGINALS}
    folder = Path(base) / PACKAGE
    _require(not folder.exists() and not folder.is_symlink(),
             f'Fresh TR3 folder only: {folder} exists (verify it; a partial TR3 is never completed in place)')
    folder.parent.mkdir(parents=True, exist_ok=True)
    folder.mkdir()
    written = []
    for name, raw in data.items():
        with open(folder / name, 'xb') as stream:
            stream.write(raw)
        written.append(name)
    return written


def regrep(text_by_name):
    """D2: every cycle-2 or older-study word left in the rendered TR3, and the ones not deliberately kept."""
    hits, unexplained = [], []
    for name, text in sorted(text_by_name.items()):
        for number, line in enumerate(text.splitlines(), 1):
            for match in REGREP.finditer(line):
                start, end = match.start(), match.end()
                while start > 0 and (line[start - 1].isalnum() or line[start - 1] == '_'):
                    start -= 1
                while end < len(line) and (line[end].isalnum() or line[end] == '_'):
                    end += 1
                word = line[start:end]
                row = dict(module=name, line=number, word=word)
                hits.append(row)
                kept = word in DELIBERATELY_KEPT and (word != LINEAGE_ONLY or (
                    name == 'common.py' and "fitted_from=dict(model_id='larger_r0'" in line))
                if not kept:
                    unexplained.append(row)
    return hits, unexplained


def pinned(table, source_root=ROOT):
    rows = []
    for path, expected in sorted(table.items()):
        item = _artifact(Path(source_root) / path, source_root)
        _require(item['sha256'] == expected, 'Pinned frozen bytes unchanged: ' + path)
        rows.append(item)
    return rows


def frozen_summaries():
    """The frozen cycle-3 bridge and the rerun bridge verify over the real tree (their packages unchanged)."""
    from tools.splendorust_cycle3_20261206 import bridge as frozen
    from tools.splendorust_cycle3_rerun_20261206 import bridge as rerun
    first = {k: v for k, v in frozen.verify().items() if k != 'modules'}
    second = {k: v for k, v in rerun.verify().items() if k not in ('modules', 'frozen_cycle3')}
    _require(first['status'] == 'passed' and second['status'] == 'passed', 'Frozen cycle-3 and rerun bridges verify')
    return dict(cycle3=first, rerun=second)


def package_files(root=ROOT):
    """GL3's own files (modules, tests and any other file), as a package review binds them; no __pycache__ (N1)."""
    base = Path(root) / GL3
    every = sorted(base.rglob('*'))
    cache = [p.relative_to(base).as_posix() for p in every if '__pycache__' in p.relative_to(base).parts]
    _require(cache == [], f'No __pycache__ in {GL3} (run python with -B and PYTHONDONTWRITEBYTECODE=1): {cache[:5]}')
    return [_artifact(p, root) for p in every if p.is_file()]


def layout(base=ROOT):
    """N1/N2: the TR3 folder holds exactly the rendered top-level .py files and nothing else."""
    folder = Path(base) / PACKAGE
    _require(folder.is_dir() and not folder.is_symlink(), f'TR3 folder present: {folder}')
    every = sorted(p.relative_to(folder).as_posix() for p in folder.rglob('*'))
    cache = [x for x in every if '__pycache__' in x.split('/')]
    _require(cache == [], f'No __pycache__ in {PACKAGE} (a stale .pyc could shadow a module; run python with -B): '
                          f'{cache[:5]}')
    folders = [x for x in every if (folder / x).is_dir()]
    _require(folders == [], f'No subfolder in {PACKAGE}: {folders[:5]}')
    files = [x for x in every if '/' not in x]
    extra = sorted(set(files) - set(ORIGINALS) - set(NEW_MODULES))
    _require(extra == [], f'No undeclared file in {PACKAGE} (only the {len(ORIGINALS)} rendered .py files): {extra}')
    missing = sorted(set(ORIGINALS) - set(files))
    _require(missing == [], f'Partial TR3 at {folder}: missing {missing} (a failed write; never completed in place)')
    _require(all((folder / x).is_file() and not (folder / x).is_symlink() for x in files), 'Regular TR3 files only')
    return files


def verify(base=ROOT, *, source_root=ROOT, frozen=True):
    names = layout(base)
    rows, texts = [], {}
    for name in sorted(ORIGINALS):
        candidate = copy_path(name, base)
        expected = render(name, source_root=source_root)
        _require(candidate.is_file() and candidate.read_bytes() == expected,
                 'Copied module equals its frozen original plus only declared replacements: ' + name)
        texts[name] = expected.decode('utf-8')
        rows.append(dict(copy=name, original=_artifact(Path(source_root) / ORIGINALS[name], source_root),
                         candidate=dict(_artifact(candidate, base), path=PACKAGE + '/' + name),
                         replacements=[dict(before_sha256=_sha(b.encode()), after_sha256=_sha(a.encode()), count=n)
                                       for b, a, n in EDITS.get(name, ())]))
    hits, unexplained = regrep(texts)
    _require(unexplained == [], f'Only deliberately kept cycle-2 strings remain in TR3: {unexplained[:5]}')
    unchanged = pinned(IMPORTED_UNCHANGED, source_root)
    relied = pinned(RELIED_ON, source_root)
    result = dict(schema=SCHEMA, status='passed', package=PACKAGE, modules=rows, edited=sorted(EDITS),
                  replacement_sites=sum(n for v in EDITS.values() for _, _, n in v), present_modules=names,
                  rendered_sha256={r['copy']: r['candidate']['sha256'] for r in rows},
                  regrep=dict(hits=len(hits), words=sorted({h['word'] for h in hits}), unexplained=[]),
                  imported_unchanged=unchanged, relied_on=len(relied), base_is_repository=is_repository(base),
                  bridge=_artifact(Path(__file__), ROOT))
    if frozen:
        result['frozen'] = frozen_summaries()
    return result


def summary(result):
    return {k: v for k, v in result.items() if k not in ('modules', 'imported_unchanged')}


def main(argv):
    from tools import future_training_rules_20261021 as guard
    guard.verify_runtime_sources()  # review 01 N15: the bridge CLI checks the corrected-rules sources first too
    if len(argv) == 3 and argv[0] == 'render' and argv[1] == '--base':
        base = Path(argv[2]).absolute()
        _require(not base.resolve().is_relative_to(ROOT.resolve()), 'The bridge CLI renders outside the repository only')
        written = write(base)
        print(json.dumps(dict(written=written, verify=summary(verify(base))), indent=1))
        return 0
    if argv[:1] == ['verify'] and len(argv) in (1, 3) and (len(argv) == 1 or argv[1] == '--base'):
        base = ROOT if len(argv) == 1 else Path(argv[2]).absolute()
        print(json.dumps(summary(verify(base)), indent=1))
        return 0
    print('usage: python -B -m tools.splendorust_cycle3_training_stage_20261206.bridge verify [--base DIR] | '
          'render --base DIR', file=sys.stderr)
    return 2


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
