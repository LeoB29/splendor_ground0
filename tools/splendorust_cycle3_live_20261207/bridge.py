"""Declared-edit source bridge for the cycle-3 live route LV3 (7 December 2026).

Design: docs/engineering/splendorust_cycle3_live_design_20261207.md (the stage contract text). Pattern:
tools/splendorust_cycle2_live_recovery_20261201/recovery_bridge.py (R2, the accepted cycle-2 live route) and
tools/splendorust_cycle3_20261206/bridge.py.

LV3 = this package. Every copied module is a FROZEN R2 module (at its accepted bytes, pinned below), or the cycle-2
root's sequential rebinding, with ONLY the replacements declared in EDITS. Each edit is one of:
  identity  cycle-3 reference/candidates/designated candidate, roots, package and module names, R3 root imports;
  a0        the A0 read helpers bound as source edits (common.read, shared_records._read_bound), so every process of
            the route (check phases, game-record rebuild, final acceptance and lane closing) reads through them;
  cpu       check phases verify at start that they run on the A0-identified performance core named by the plan;
  shakedown the bound shakedown geometry (short blocks, its own seed domain and cells root, every record marked
            shakedown-only); the scientific geometry stays exactly R2's (route.SCIENTIFIC).
Nothing else changes: same sequential rule and looks, audits, replays, byte-integrity closures and fail-closed checks.

render() refuses an original whose sha256 differs from its pin or a replacement whose site count is not exactly the
declared count, and keeps each original's line endings (database.py is CRLF). write() renders every copy in memory and
creates missing copies only ('xb'), never overwriting. verify() proves every copy equals render(original), the package
layout (only declared modules, no __pycache__), that every relied-on frozen file still has its pinned bytes, and that
the copies keep no cycle-2 identity string except the deliberately kept ones (regrep).

Standard library only. CLI (repository root):  python -B -m tools.splendorust_cycle3_live_20261207.bridge verify|write
"""
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SCHEMA = 'cycle3_live_source_bridge_v1'
PACKAGE = 'tools/splendorust_cycle3_live_20261207'
MODULE = 'tools.splendorust_cycle3_live_20261207'
R2 = 'tools/splendorust_cycle2_live_recovery_20261201/'
R2_MODULE = 'tools.splendorust_cycle2_live_recovery_20261201'
C2_SEQUENTIAL = 'tools/splendorust_cycle2_20261125/sequential.py'

# New modules written for cycle 3 (not copies). Tests live in tests/ (not modules here).
NEW_MODULES = ('bridge.py', 'inventory.py', 'route.py', 'admission.py', 'shakedown.py', 'stage.py', 'cli.py')

# copy -> frozen original. The 31 R2 modules R2 copied from the downstream route, R2's own outer acceptance, and the
# cycle-2 root's sequential rebinding. Not copied: R2's recovery-only modules (recovery_bridge, failed_attempt,
# prepare_recovery, smoke) and R2's inventory (LV3 has its own, new).
_R2_COPIES = ('__init__.py', 'acceptance.py', 'acceptance_recovery.py', 'adapters.py', 'audit.py', 'cache.py',
              'checkpoint.py', 'clock.py', 'closure.py', 'common.py', 'compression.py', 'contracts.py', 'control.py',
              'database.py', 'driver.py', 'execution.py', 'lane.py', 'launcher.py', 'owner.py', 'ownership.py',
              'preparation_v2.py', 'protocol_bridge.py', 'provenance.py', 'qualification.py', 'replay.py',
              'schedule.py', 'service.py', 'service_audit.py', 'shared_records.py', 'source_bridge.py',
              'transport.py', 'verifier.py')
ORIGINALS = dict({name: R2 + name for name in _R2_COPIES}, **{'sequential.py': C2_SEQUENTIAL})

ORIGINAL_SHA256 = {
    R2 + '__init__.py': 'd066d9c6c5de8f7bd6bbf6a712472c6ec20f2e51190ab88e25678b99146db5df',
    R2 + 'acceptance.py': '96c91d1f67c1dab1a55cbed9e6395a934cd79a1ca0b0e8d1a42222dae362316c',
    R2 + 'acceptance_recovery.py': '7aba640e24e6c5de4d24b0416c248de479348e06304301210b3e5ce182ca6310',
    R2 + 'adapters.py': '02e0997947241aaf4311c2a1844375440566439035298f511454f677137d7aeb',
    R2 + 'audit.py': 'ff3accb25bb55f4060fbcfd8a16c279eab907b6702d67645368e6888d5b42e32',
    R2 + 'cache.py': '534f1a5b316af16754f5ef2245b6fc646c8145148a8d7f066efa285b585df956',
    R2 + 'checkpoint.py': 'd24e6384d3c5fd854d4bc8d780118df84d2d079bbe603dcd5bd674e698864851',
    R2 + 'clock.py': '0416384b0a28143c367b2530c02f8c7c894aef26b61799765168706883ac6b6a',
    R2 + 'closure.py': '0e035fc9c0a92c92b13e90898416b624f6281c32c6fa2b5c03a05a967e61cb29',
    R2 + 'common.py': '34ed7fb78707be9bb63830230da379df77ce449dc6df80fcc24e662bca034685',
    R2 + 'compression.py': 'a4f5402594fd22ab5fa84798a1610c5d57214c19a6a814dbac25f2eada5adbb0',
    R2 + 'contracts.py': 'f02e7c16762094dff069658996f7789f6fe2ff8c160e53e19313d7314c6ef8a6',
    R2 + 'control.py': '0820c10b16bdccaae11167f646e3f3ea5f78fe11d88bd363602a6ce807709f3e',
    R2 + 'database.py': 'bdc4cf478cd398b694acc53eb041108980fe1d35ba1ff29d2b5a787c9cd08543',
    R2 + 'driver.py': '5073c8e7d3af528ced035462735b96fc7392ca5028a99aff092494ed0e7920db',
    R2 + 'execution.py': 'fe122582c7d73f73620006de431d2d34247346476455321ce88660dfe6427604',
    R2 + 'lane.py': 'bc5c9b75c4e8613302a2d2ed0efedc7c656df2aab678cc0064449cbe0a168ec5',
    R2 + 'launcher.py': 'e0c6540366873a797478dd8acb2ded6214e3a8d05676b9e0feb0bc7c32e1a6f4',
    R2 + 'owner.py': 'f3129b44982a4d177b110dd4540a1a04b199085785c3ba30df719be1dd8136f4',
    R2 + 'ownership.py': 'd2a7153bde574911e1fde2017a5cc71e352cad949a4d542031478f85ad261890',
    R2 + 'preparation_v2.py': '62058181414cd6b0f017e4e2ee88af7aa1c15b3fda75da6b9add2ed127ea1f84',
    R2 + 'protocol_bridge.py': 'd9d7c61d31a20da7ed806c5c95b043d3540d10722add90b2c6c66b98e9211de3',
    R2 + 'provenance.py': '77107a534db3855b639531cf09c86410f53bdffea4eb37c3bc10507995166012',
    R2 + 'qualification.py': '997e9bedf8a50656e86c1766f023fc2fd609643f089397782e5b58f4fa78e8cb',
    R2 + 'replay.py': 'd96f16013d188f7f3fee4b4282b90adec6a71c97f7144d0b7e9fb83d29d38f53',
    R2 + 'schedule.py': '361ad3b7bb76f04d737b0c330b5138fbcd39ff903658e57922ebf23d0340936d',
    R2 + 'service.py': '9944ecb8bc9433933887d3960dd8a290ad422eab96dd45ec63f6a4cb3dd998e6',
    R2 + 'service_audit.py': 'bf9f129fb57e0e2fea677e67609a59318b753e55483b6a60f2fe296af836f341',
    R2 + 'shared_records.py': 'e500377ec785cb253c20bc9ba486c840d5caed62dfa446b6d43e8a844d9209d9',
    R2 + 'source_bridge.py': '7f92ee7f5886588f31601340dea909915c300307bcf57ba9e479febb18d5b7a5',
    R2 + 'transport.py': '313e24d70bdbe1ba2441e89019ae0541f3a377ee71b3525a1e15c57db93b1a37',
    R2 + 'verifier.py': '140a23a7d5a129f766db4cef60a327e0cfb7d9cad6fe8e4b90ff35c69ee3d600',
    C2_SEQUENTIAL: '96a7aadbcabd8b17af8dd49f26a085aae1e5f5d2c90d9cc0d3d42c3db9fcc732',
}

# Frozen files LV3 imports or relies on unchanged (hash-bound here, never copied).
A0 = 'tools/splendorust_checks_v2_20261205/'
R3 = 'tools/splendorust_cycle3_20261206/'
GL3 = 'tools/splendorust_cycle3_training_stage_20261206/'
RELIED_ON = {
    A0 + '__init__.py': '05ca3a0c5ed94aeadd64513996cd95c1179ffccb3e7f3a94616325987ef8ee17',
    A0 + 'reads.py': '04f29e5731c87a6a634d6c469685d06dd7381339b76d87aabda223a0e811d227',      # the A0 read helpers
    A0 + 'placement.py': '4efba0d8467e1a6317dc57744cde62c867fd19929836cf32aaea129323314ece',  # performance cores
    R3 + 'common.py': 'e1519162199303b88610796de91b668c0759cae6a3db1376077a0d61c18aef22',     # root: PLAN, publish
    R3 + 'execution.py': '77319219027b47437d6236dae3431688390f06551b22cf3e8ba908f450ae7dbb',
    R3 + 'launch.py': '1c096f2ad830e074a14cb9eca911b2ee6d912193fc7e92860bc6ede94b116392',     # training driver exits
    R3 + 'plan.py': '9b3d3d689c63e8bca7ddd0b2ccc5fd4966390ab901f71625850185f7be598054',       # live section
    R3 + 'reservation.py': '92ccd8221b7bce073acfc9d830e6e125d35e53cce932d8f878d68b7fcba9e9d1',  # live pairs
    R3 + 'cycle_clock.py': '91e06b73aae239e413880889ea5d62a97999b7ed878f939a7a0e042732adae28',  # release
    R3 + 'stage_preparation.py': 'd2f6b984f009b8e2d4460409fea3b19777f4e4949636389a6722ec094dd07990',  # closure
    R3 + 'collection_stage.py': '328f7a08e246f5a9e852423039d542c89a767afcf608623fe8521b2fd4e2e081',  # shell_job
}

OLD_ROOT = 'from tools.splendorust_cycle2_20261125 import common as c\n'
NEW_ROOT = 'from tools.splendorust_cycle3_20261206 import common as c  # cycle 3: the frozen cycle-3 root (R3)\n'

# copy -> [(before, after, exact occurrence count)]; '\n' stands for the original's own line ending.
EDITS = {
    '__init__.py': [
        ('"""Prospective second-cycle matched live comparison, clock-domain recovery of 1 Dec 2026; no execution on import."""',
         '"""Cycle-3 matched live comparison (7 Dec 2026): the accepted R2 route with declared edits; no execution on import."""', 1),
    ],
    'common.py': [
        ('"""Recovery live namespace (clock-domain recovery of 1 Dec 2026); exact descriptors and exclusive output publication."""',
         '"""Cycle-3 live namespace (copy of the accepted R2 route, 7 Dec 2026); exact descriptors and exclusive output publication."""', 1),
        ('from tools.splendorust_cycle2_20261125 import common as root\n',
         'from tools.splendorust_cycle3_20261206 import common as root  # cycle 3: the frozen R3 root (PLAN, publish)\n'
         'from tools.splendorust_checks_v2_20261205 import reads as a0  # cycle 3: A0, bound below as a source edit\n', 1),
        # identity: roots inside PREP3 (R3 publish admits PREP3; R1's lesson), the cycle-3 model family and package.
        ("OUT=root.PREP/'live_recovery_20261201'/'live_r02'\n"
         "PREP=root.PREP/'live_recovery_20261201'\n"
         "MODEL_IDS=('larger_r0','cycle2_r0','cycle2_r1')\n"
         "PACKAGE='tools.splendorust_cycle2_live_recovery_20261201'\n",
         "PREP=root.PREP/'live'\n"
         "OUT=PREP/'live01'\n"
         "SHAKEDOWN_OUT=PREP/'shakedown01'\n"
         "MODEL_IDS=('cycle2_r0','cycle3_r0','cycle3_r1')\n"
         "PACKAGE='tools.splendorust_cycle3_live_20261207'\n", 1),
        # a0: common.read -> the qualified A0 equivalent (same bytes, same cap, gzip detection and strict JSON).
        ("def read(path):\n"
         "    path=normalized(path)\n"
         "    with path.open('rb') as stream:compressed=stream.read(2)==b'\\x1f\\x8b'\n"
         "    with (gzip.open(path,'rb') if compressed else path.open('rb')) as stream:raw=stream.read(256*MiB+1)\n"
         "    return decode_bytes(raw)\n",
         "def read(path):\n"
         "    # Cycle 3, A0 (docs/engineering/splendorust_check_overhead_brief_20261205.md): the qualified equivalent of the\n"
         "    # R2 body. Same path checks, gzip detection, 256 MiB cap and refusal, strict JSON; no 256 MiB read request.\n"
         "    return a0.read(sys.modules[__name__],path)\n", 1),
        ("    require(scientific['live']['candidates']==['cycle2_r0','cycle2_r1'] and\n"
         "        scientific['live']['reference']=='larger_r0' and scientific['live']['max_games']==3600 and",
         "    require(scientific['live']['candidates']==['cycle3_r0','cycle3_r1'] and scientific['live']['designated_candidate']=='cycle3_r0' and\n"
         "        scientific['live']['reference']=='cycle2_r0' and scientific['live']['max_games']==3600 and", 1),
        ("        'Four explicitly separate model and supervisor cores')\n    return plan\n",
         "        'Four explicitly separate model and supervisor cores')\n"
         "    from .route import of_plan\n"
         "    of_plan(plan)  # cycle 3: R2's scientific geometry, or the exactly bound shakedown geometry\n"
         "    return plan\n", 1),
    ],
    'shared_records.py': [
        ('from .adapters import unpack_result\n',
         'from .adapters import unpack_result\n'
         'from tools.splendorust_checks_v2_20261205 import reads as a0  # cycle 3: A0, bound below as a source edit\n', 1),
        # a0: the lane-closing compaction (compact, verify, delete) and every service audit read through this helper.
        ('    """Hash the bytes actually decoded, so a verify/read race cannot substitute data."""\n'
         "    boundary(); _descriptor(item)\n"
         "    c.require(0<item['bytes']<=MAX_JSON, 'Bounded retained JSON artifact')\n"
         "    with c.resolve(item).open('rb') as stream:\n"
         "        physical = stream.read(MAX_JSON+1)\n"
         "    c.require(len(physical)==item['bytes'] and hashlib.sha256(physical).hexdigest()==item['sha256'],\n"
         "              'Changed retained shared-record input: '+item['path'])\n"
         "    if physical.startswith(b'\\x1f\\x8b'):\n"
         "        with gzip.GzipFile(fileobj=io.BytesIO(physical), mode='rb') as stream:\n"
         "            raw = stream.read(MAX_JSON+1)\n"
         "    else:\n"
         "        raw = physical\n"
         "    return c.decode_bytes(raw), raw\n",
         '    """Hash the bytes actually decoded, so a verify/read race cannot substitute data.\n\n'
         '    Cycle 3, A0: the qualified equivalent (reads.read_bound_record): the same boundary, descriptor, bound, hash\n'
         '    and gzip checks on exactly the same bytes, without the 256 MiB read request."""\n'
         "    return a0.read_bound_record(c, sys.modules[__name__], item, boundary)\n", 1),
    ],
    'checkpoint.py': [
        ('"""Explicit dynamic-final-step exports; no optimizer or RNG in live models.\n',
         '"""Explicit dynamic-final-step exports; no optimizer or RNG in live models.\n\n'
         'Cycle 3: candidates cycle3_r0/r1 come from the TR3 commitment; the reference cycle2_r0 is extracted exactly\n'
         'as R2 extracts it (R2 checkpoint.source_model_bytes from its cycle-2 commitment).\n', 1),
        ('from tools.splendorust_cycle2_training_downstream_20261129 import common as training,fit,seal\n',
         'from tools.splendorust_cycle3_training_20261206 import common as training,fit,seal  # cycle 3: TR3 endpoints\n'
         'from tools.splendorust_cycle2_live_recovery_20261201 import checkpoint as reference_route  # cycle 3: R2 route\n', 1),
        ("    if model_id=='larger_r0' or qualification_reference_clone:\n"
         "        source,entries,raw=accepted.source_model_bytes('larger_r0',boundary=boundary)\n"
         "        c.require(source['checkpoint']==training.PARENT_CHECKPOINT\n"
         "            and source['metadata']['weights_sha256']==training.PARENT_WEIGHTS,'Exact adopted working reference bytes')\n"
         "        return dict(source_manifest=training.PARENT_MANIFEST,source_checkpoint=source['checkpoint'],\n"
         "            source_tensor_manifest=source['tensor_manifest'],metadata=source['metadata'],source_model_id='larger_r0'),entries,raw\n",
         "    if model_id=='cycle2_r0' or qualification_reference_clone:\n"
         "        source,entries,raw=reference_route.source_model_bytes('cycle2_r0',training.PARENT_COMMITMENT,boundary=boundary)\n"
         "        c.require(source['source_manifest']==training.PARENT_MANIFEST and source['source_checkpoint']==training.PARENT_CHECKPOINT\n"
         "            and source['metadata']['weights_sha256']==training.PARENT_WEIGHTS and source['source_model_id']=='cycle2_r0',\n"
         "            'Exact adopted working reference bytes')\n"
         "        return source,entries,raw\n", 1),
        ("        if model_id=='larger_r0':\n", "        if model_id=='cycle2_r0':\n", 1),
        ("'Reference export unchanged from accepted r0 binary')",
         "'Reference export unchanged from the R2 cycle2_r0 binary (the cycle-3 teacher export)')", 1),
        ("    if manifest['source_model_id']=='larger_r0':\n"
         "        from tools.splendorust_training4096_20261120 import fit as source_fit\n"
         "        payload,_=source_fit.checkpoint_payload(training.PARENT_MANIFEST,boundary=boundary)\n",
         "    if manifest['source_model_id']=='cycle2_r0':\n"
         "        source_fit=reference_route.fit  # cycle 3: cycle2_r0 was written by the cycle-2 trainer TR2\n"
         "        payload,_=source_fit.checkpoint_payload(training.PARENT_MANIFEST,boundary)\n", 1),
    ],
    'provenance.py': [
        ("    # The accepted parent extractor reads its original all-model commitment.\n"
         "    prior=c.artifact(checkpoint.accepted.c.COMMITMENT)\n"
         "    c.require(prior['sha256']==checkpoint.accepted.COMMIT_SHA,'Exact accepted parent commitment')\n"
         "    inv.add(prior);inv.add(parent.PARENT_MANIFEST);inv.add(parent.PARENT_CHECKPOINT)\n",
         "    # Cycle 3: the reference cycle2_r0 is extracted through R2 from its cycle-2 commitment, walked below.\n"
         "    inv.add(parent.PARENT_MANIFEST);inv.add(parent.PARENT_CHECKPOINT)\n", 1),
        ("    if commitment_item is not None:\n        committed=inv.read(commitment_item)\n",
         "    for current in [parent.PARENT_COMMITMENT]+([] if commitment_item is None else [commitment_item]):\n"
         "        committed=inv.read(current)\n", 1),
    ],
    'qualification.py': [
        ("            if model_id=='larger_r0':\n", "            if model_id=='cycle2_r0':\n", 1),
        ("archived_parent_exact=model_id=='larger_r0'))", "archived_parent_exact=model_id=='cycle2_r0'))", 1),
    ],
    'service.py': [
        ("    c.require(plan['model_weights']['larger_r0']=='1965afb0043dfb5a49d2e18aa3f4417c3d147331336af739b3c4051c69125aeb',\n"
         "        'Unchanged adopted r0 is the live reference')",
         "    c.require(plan['model_weights']['cycle2_r0']=='b1cfd8a0b8aa839dd365524d93878b467145d00b4c87adaeae79d1362ff1a323',\n"
         "        'Unchanged adopted cycle2_r0 is the live reference')", 1),
    ],
    'schedule.py': [
        ('from tools.splendorust_cycle2_20261125 import reservation\n',
         'from . import route  # cycle 3: the R3 live reservation (science) or the bound shakedown pairs\n', 1),
        ("    c.require(value==dict(schema='cycle2_live_pairs_v1',domain=reservation.DOMAIN,pairs=reservation.live_pairs()),\n"
         "        'Only the already-reserved original 1,800 main and four operational pairs')\n"
         "    pairs=value['pairs'];c.require(len({p['seed_decimal'] for p in pairs})==1804,'All independently reserved setup seeds unique')\n",
         "    geometry=route.of_domain(value.get('domain') if type(value) is dict else None)\n"
         "    c.require(value==dict(schema='cycle2_live_pairs_v1',domain=geometry['domain'],pairs=route.live_pairs(geometry)),\n"
         "        'Only the already-reserved original 1,800 main and four operational pairs (or the bound shakedown pairs)')\n"
         "    pairs=value['pairs'];c.require(len({p['seed_decimal'] for p in pairs})==geometry['pair_count'],'All independently reserved setup seeds unique')\n", 1),
        ("    c.require(pair in reservation.live_pairs(),'Exact reserved prospective pair')\n",
         "    c.require(pair in route.pairs_for(pair),'Exact reserved prospective pair')\n", 1),
        ("candidate_seat=seat,reference='larger_r0',seed_decimal=pair['seed_decimal'],start_player=0,\n"
         "            simulations=512,world_pool=3,internal_seconds=119.,complete_seconds=120.))",
         "candidate_seat=seat,reference='cycle2_r0',seed_decimal=pair['seed_decimal'],start_player=0,\n"
         "            simulations=512,world_pool=3,internal_seconds=119.,complete_seconds=120.,**route.spec_marker(pair)))", 1),
        ("    c.require(type(index) is int and 0<=index<9,'Only the nine frozen 400-game looks')\n"
         "    pairs=[p for p in load(item,boundary) if p['stage']=='main' and p['block']==index]\n"
         "    c.require(len(pairs)==200 and all(sum(p['candidate']==candidate for p in pairs)==100 for candidate in c.MODEL_IDS[1:]),",
         "    pairs=load(item,boundary);geometry=route.of_pairs(pairs)\n"
         "    c.require(type(index) is int and 0<=index<geometry['blocks'],'Only the nine frozen 400-game looks (or the bound shakedown blocks)')\n"
         "    pairs=[p for p in pairs if p['stage']=='main' and p['block']==index]\n"
         "    c.require(len(pairs)==geometry['pairs_per_block'] and all(sum(p['candidate']==candidate for p in pairs)==geometry['pairs_per_block']//2 for candidate in c.MODEL_IDS[1:]),", 1),
        ("    c.require(spec in expand(next(p for p in reservation.live_pairs() if p['stage']==spec['stage']",
         "    c.require(spec in expand(next(p for p in route.pairs_for(spec) if p['stage']==spec['stage']", 1),
        ("    matches=[p for p in reservation.live_pairs() if p['stage']==spec['stage'] and p['pair_index']==spec['pair_index']]",
         "    matches=[p for p in route.pairs_for(spec) if p['stage']==spec['stage'] and p['pair_index']==spec['pair_index']]", 1),
    ],
    'lane.py': [
        ("    model=spec['candidate'] if actor==spec['candidate_seat'] else 'larger_r0'",
         "    model=spec['candidate'] if actor==spec['candidate_seat'] else 'cycle2_r0'", 1),
    ],
    'verifier.py': [
        ("    model_id=spec['candidate'] if actor==spec['candidate_seat'] else 'larger_r0'",
         "    model_id=spec['candidate'] if actor==spec['candidate_seat'] else 'cycle2_r0'", 1),
    ],
    'replay.py': [
        ("{s['candidate'] for s in selected}=={'cycle2_r0','cycle2_r1'}",
         "{s['candidate'] for s in selected}=={'cycle3_r0','cycle3_r1'}", 1),
    ],
    'owner.py': [
        ('from . import common as c,control,lane,audit,replay,qualification,transport,service_audit\n',
         'from . import common as c,control,lane,audit,replay,qualification,transport,service_audit,route\n', 1),
        ("    c.require(len(games)==(8 if config['stage']=='operational' else 400),'Exact balanced complete block')",
         "    c.require(len(games)==(8 if config['stage']=='operational' else route.of_plan(plan)['games_per_block']),'Exact balanced complete block')", 1),
        ("        plan=config['plan'],original_deadlines=release,scientific_acceptance=False)",
         "        plan=config['plan'],original_deadlines=release,scientific_acceptance=False,**route.markers(plan))", 1),
        ("    folder=c.safe_path(folder,output=True);folder.mkdir(parents=True,exist_ok=False)\n"
         "    c.validate_plan(plan,qualification=mode in ('qualification','qualification_audit'))\n",
         "    folder=c.safe_path(folder,output=True);folder.mkdir(parents=True,exist_ok=False)\n"
         "    c.validate_plan(plan,qualification=mode in ('qualification','qualification_audit'))\n"
         "    route.require_check_placement(plan,mode)  # cycle 3: check modes only on the A0-verified performance core\n", 1),
        ("look['game_count']==config['block']*400 and",
         "look['game_count']==config['block']*route.of_plan(plan)['games_per_block'] and", 1),
    ],
    'driver.py': [
        ('from . import common as c,execution,owner,control,audit,closure,cache,schedule\n',
         'from . import common as c,execution,owner,control,audit,closure,cache,schedule,route\n', 1),
        ("        root=c.OUT/'cells'/cell['cell_id'];self.current_cell=root",
         "        root=route.of_plan(self.plan)['cells']/cell['cell_id'];self.current_cell=root", 1),
        ("        for index in range(len(self.state['blocks']),9):",
         "        for index in range(len(self.state['blocks']),route.of_plan(self.plan)['blocks']):", 1),
        ("            look,actual,_=self.phase(f'look_{(index+1)*400:04d}','look',inputs)",
         "            look,actual,_=self.phase('look_%04d'%((index+1)*route.of_plan(self.plan)['games_per_block']),'look',inputs)", 1),
    ],
    'acceptance.py': [
        ('    from tools.splendorust_cycle2_20261125 import sequential\n',
         '    from . import sequential,route  # cycle 3: the cycle-3 rebinding of the unchanged rule; block geometry\n'
         '    geometry=route.of_plan(plan)\n', 1),
        ("<=9,'Only planned complete400-game looks')", "<=geometry['blocks'],'Only planned complete400-game looks')", 1),
        ("len(value['games'])==400,'Exact ordered frozen prefix')",
         "len(value['games'])==geometry['games_per_block']\n"
         "            and route.markers(plan)=={k:value[k] for k in route.MARKER_KEYS if k in value},'Exact ordered frozen prefix')", 1),
        ("list(range(index*200,(index+1)*200))",
         "list(range(index*geometry['pairs_per_block'],(index+1)*geometry['pairs_per_block']))", 1),
        ("==['cycle2_r0','cycle2_r1']*100,", "==['cycle3_r0','cycle3_r1']*(geometry['pairs_per_block']//2),", 1),
        ("last=sequential.analyze([p['score'] for p in pairs])",
         "last=(sequential.analyze([p['score'] for p in pairs]) if geometry['profile']=='scientific'\n"
         "            else route.shakedown_look(pairs,index+1,geometry))", 1),
        ("    value=dict(status='passed_final_live_science' if final else 'passed_live_look',blocks=blocks,game_count=400*len(blocks),\n"
         "        pairs=pairs,sequential=last,reference='larger_r0',designated_candidate='cycle2_r0',automatic_promotion=False)",
         "    value=dict(status=route.status(plan,final),blocks=blocks,game_count=geometry['games_per_block']*len(blocks),\n"
         "        pairs=pairs,sequential=last,reference='cycle2_r0',designated_candidate='cycle3_r0',automatic_promotion=False,\n"
         "        **route.markers(plan))", 1),
    ],
    'sequential.py': [
        ('from . import common as c\n', NEW_ROOT, 1),
        ("LABEL_MAP = {'larger_r0': 'cycle2_r0', 'larger_r1': 'cycle2_r1'}",
         "LABEL_MAP = {'larger_r0': 'cycle3_r0', 'larger_r1': 'cycle3_r1'}  # cycle 3 (R3 plan.LABEL_MAP)", 1),
        ("                label_map=LABEL_MAP, reference='larger_r0',\n"
         "                designated_candidate='cycle2_r0', automatic_promotion=False,",
         "                label_map=LABEL_MAP, reference='cycle2_r0',\n"
         "                designated_candidate='cycle3_r0', automatic_promotion=False,", 1),
    ],
    'execution.py': [
        (OLD_ROOT, NEW_ROOT, 1),
        ("    'live': 'tools.splendorust_cycle2_live_recovery_20261201.owner',",
         "    'live': 'tools.splendorust_cycle3_live_20261207.owner',", 1),
        ("    return [sys.executable, '-B', '-u', '-m', 'tools.splendorust_cycle2_live_recovery_20261201.execution',",
         "    return [sys.executable, '-B', '-u', '-m', 'tools.splendorust_cycle3_live_20261207.execution',", 1),
        ("    c.require(stage['purpose'] in ('qualification', 'scientific'), 'Declared stage purpose')",
         "    c.require(stage['purpose'] in ('qualification', 'scientific', 'shakedown'), 'Declared stage purpose')", 1),
    ],
    'launcher.py': [
        (OLD_ROOT, NEW_ROOT, 1),
        ("OPERATIONS=('live','live_qualification','detached_fixture')",
         "OPERATIONS=('live','live_qualification','detached_fixture','live_shakedown')", 1),
        ("            'One unchanged original168h scientific live phase')\n    else:\n",
         "            'One unchanged original168h scientific live phase')\n"
         "    elif value['operation']=='live_shakedown':\n"
         "        from .route import SHAKEDOWN_SECONDS\n"
         "        c.require(stage['purpose']=='shakedown' and value['seconds']==stage['stage_seconds']==SHAKEDOWN_SECONDS,\n"
         "            'Cycle 3: one bounded excluded shakedown phase; its games never count toward the cycle-3 test')\n"
         "    else:\n", 1),
        ("            c.require(original['operation']=='live' and nested['mode']=='play', 'Retirement allowance is scientific PLAY only')",
         "            c.require(original['operation'] in ('live','live_shakedown') and nested['mode']=='play', 'Retirement allowance is scientific PLAY only')", 1),
        ("    module = 'tools.splendorust_cycle2_live_recovery_20261201.launcher'",
         "    module = 'tools.splendorust_cycle3_live_20261207.launcher'", 1),
        ("                'Reference-clone qualification can never enter scientific play')\n",
         "                'Reference-clone qualification can never enter scientific play')\n"
         "            c.require(('shakedown' in effective)==(value['operation']=='live_shakedown'),\n"
         "                'Cycle 3: a shakedown plan runs only as the excluded shakedown operation, never as science')\n", 1),
    ],
    'contracts.py': [
        ('from . import common as c,provenance\n', 'from . import common as c,provenance,route\n', 1),
        ("    c.require(purpose in ('qualification','scientific'),'Explicit prospective contract purpose')",
         "    c.require(purpose in ('qualification','scientific','shakedown'),'Explicit prospective contract purpose')", 1),
        ("'Excluded clone contract or real committed endpoints')\n",
         "'Excluded clone contract or real committed endpoints')\n"
         "    c.require(('shakedown' in plan)==(purpose=='shakedown'),'Cycle 3: shakedown contract if and only if a shakedown plan')\n", 1),
        ("    if purpose=='scientific':\n", "    if purpose in ('scientific','shakedown'):\n", 1),
        ("        driver_operations=['live_qualification' if purpose=='qualification' else 'live'],controller_cpus=controller,\n"
         "        original_clocks_required=True,stage_seconds=(6 if purpose=='qualification' else 168)*3600,",
         "        driver_operations=[dict(qualification='live_qualification',scientific='live',shakedown='live_shakedown')[purpose]],controller_cpus=controller,\n"
         "        original_clocks_required=True,stage_seconds=dict(qualification=6*3600,scientific=168*3600,shakedown=route.SHAKEDOWN_SECONDS)[purpose],", 1),
    ],
    'preparation_v2.py': [
        ("            execution_authority,folder,qualification_reference_clone=False):",
         "            execution_authority,folder,qualification_reference_clone=False,extra=None):", 1),
        ("        raw_integrity_required=True,original_active_clock_reset=False,failed_decision_retries=0)",
         "        raw_integrity_required=True,original_active_clock_reset=False,failed_decision_retries=0,\n"
         "        **(extra or {}))  # cycle 3: the cycle3_live binding (and the shakedown geometry); never an existing key", 1),
    ],
    'cache.py': [(OLD_ROOT, NEW_ROOT, 1)],
    'acceptance_recovery.py': [
        (OLD_ROOT, NEW_ROOT, 1),
        ("payload['scientific_result'] is not None, 'Final scientific acceptance, not clone completion')\n",
         "payload['scientific_result'] is not None, 'Final scientific acceptance, not clone completion')\n"
         "    c.require(payload['scientific_result']['status']=='passed_final_live_science' and\n"
         "              'shakedown_only' not in payload['scientific_result'], 'Cycle 3: shakedown records never count as science')\n", 1),
        ("    return dict(schema='cycle2_live_recovery_acceptance_v1',", "    return dict(schema='cycle3_live_acceptance_v1',", 1),
        ("live.PREP / f'recovery_acceptance_{name}.json'", "live.PREP / f'live_acceptance_{name}.json'", 1),
    ],
}

# regrep: no cycle-2 identity string may remain in a copy except the deliberately kept ones listed in regrep().
FORBIDDEN = re.compile(r"larger_r[01]|'cycle2_r1'|splendorust_cycle2_20261125|splendorust_cycle2_training_downstream_20261129"
                       r"|splendorust_cycle2_live_recovery_20261201")


def _require(value, message):
    if not value:
        raise ValueError('CYCLE3_LIVE_BRIDGE: ' + message)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _artifact(path, root=ROOT):
    raw = Path(path).read_bytes()
    return dict(path=Path(path).relative_to(root).as_posix(), bytes=len(raw), sha256=_sha(raw))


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


def write(base=ROOT):
    """Create absent copies only; never overwrite. Every copy is rendered first, so a refusal writes nothing."""
    data = {name: render(name) for name in ORIGINALS}
    folder = Path(base) / PACKAGE
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for name, raw in sorted(data.items()):
        target = folder / name
        if target.exists():
            continue
        with open(target, 'xb') as stream:
            stream.write(raw)
        written.append(name)
    return written


def regrep(text_by_name):
    """Every cycle-2 identity hit in a copy, minus the deliberately kept ones (none may remain)."""
    hits = []
    for name, text in sorted(text_by_name.items()):
        if name in ('source_bridge.py', 'protocol_bridge.py'):
            continue  # unchanged R2 bridges: their tables name live4096 originals they verify, not LV3 identities
        for number, line in enumerate(text.splitlines(), 1):
            stripped = line.strip()
            if not FORBIDDEN.search(line) or stripped.startswith('#'):
                continue
            if name == 'sequential.py' and 'LABEL_MAP' in line:
                continue  # the historical labels of the qualified rule are the map's keys
            if name == 'checkpoint.py' and 'import checkpoint as reference_route' in line:
                continue
            if name == 'acceptance_recovery.py' and 'splendorust_cycle2_downstream_20261129/queue.py' in line:
                continue  # docstring: what R2 mirrored
            hits.append(f'{name}:{number}: {stripped[:100]}')
    return hits


def pinned(table=RELIED_ON, source_root=ROOT):
    rows = []
    for path, expected in sorted(table.items()):
        item = _artifact(Path(source_root) / path, Path(source_root))
        _require(item['sha256'] == expected, 'Relied-on frozen bytes unchanged: ' + path)
        rows.append(item)
    return rows


def layout(base=ROOT):
    folder = Path(base) / PACKAGE
    present = sorted(p.name for p in folder.iterdir())
    allowed = set(ORIGINALS) | set(NEW_MODULES) | {'tests'}
    _require(set(present) <= allowed, 'No undeclared file or folder in LV3: ' + str(sorted(set(present) - allowed)))
    _require(not any(p.name == '__pycache__' for p in folder.rglob('*')), 'No __pycache__ under LV3 (run python -B)')
    _require(all((folder / name).is_file() for name in ORIGINALS), 'Every declared copy present')
    return present


def verify(base=ROOT):
    layout(base)
    rows = []
    texts = {}
    for name in sorted(ORIGINALS):
        candidate = Path(base) / PACKAGE / name
        expected = render(name)
        _require(candidate.is_file() and candidate.read_bytes() == expected,
                 'Copied module equals its frozen original plus only declared replacements: ' + name)
        texts[name] = expected.decode('utf-8')
        rows.append(dict(name=name, original=_artifact(ROOT / ORIGINALS[name]), candidate=_artifact(candidate, Path(base)),
                         replacements=[dict(before_sha256=_sha(b.encode()), after_sha256=_sha(a.encode()), count=n)
                                       for b, a, n in EDITS.get(name, ())]))
    hits = regrep(texts)
    _require(not hits, 'No undeclared cycle-2 identity left in a copy: ' + '; '.join(hits[:5]))
    relied = pinned()
    unchanged = sorted(n for n in ORIGINALS if n not in EDITS)
    return dict(schema=SCHEMA, status='passed', package=MODULE, modules=rows, byte_identical=unchanged,
                edited=sorted(EDITS), edit_sites=sum(n for v in EDITS.values() for _, _, n in v),
                new_modules=[n for n in NEW_MODULES if (Path(base) / PACKAGE / n).exists()], relied_on=relied,
                bridge=_artifact(Path(__file__)))


def summary(result):
    return {k: v for k, v in result.items() if k not in ('modules', 'relied_on')}


def main(argv):
    from tools import future_training_rules_20261021 as guard
    guard.verify_runtime_sources()
    if argv == ['write']:
        print('written:', write())
    if argv in (['write'], ['verify']):
        print(json.dumps(summary(verify()), indent=1))
        return 0
    print('usage: python -B -m ' + MODULE + '.bridge verify|write', file=sys.stderr)
    return 2


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
