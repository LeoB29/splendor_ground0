"""Exact source bridge for the cycle-2 live clock-domain recovery (1 December 2026).

The failed live attempt (1 Dec 10:12 Paris) stopped at its first admitted move: the frozen
live code assumed time.monotonic() and time.perf_counter() are one clock. On the route's
interpreter (Anaconda Python 3.12.7, Windows) monotonic is GetTickCount64() and perf_counter is
QueryPerformanceCounter(); they differ by tens of milliseconds and never share an implementation.

This package is the frozen live package `splendorust_cycle2_live_downstream_20261129` plus the
frozen move database `splendorust_cycle2_downstream_20261129/database.py`, copied with ONLY the
replacements declared below. Every move clock (token dispatch and deadline, database meta
deadlines, receipts, lane observations, replay tokens, pause snapshots) uses perf_counter, the
clock of the original trusted receipts. Cycle and phase cutoffs (release monotonic origin and
deadlines) stay on time.monotonic() and are never compared with move clocks.

verify() proves: every original has its frozen bytes; every copied file equals its original
with exactly the declared replacements (each found exactly `count` times); no undeclared module
exists at the package top level. Standard library only, so it can also materialize the copies.
"""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PACKAGE = 'tools.splendorust_cycle2_live_recovery_20261201'
ORIGINAL_LIVE = 'tools/splendorust_cycle2_live_downstream_20261129'
ORIGINAL_DATABASE = 'tools/splendorust_cycle2_downstream_20261129/database.py'

ORIGINAL_SHA256 = {
    '__init__.py': '8a882d1a8f01fb9f622a4e979557e761b056b69240a7965c4df3c28540a85fc6',
    'acceptance.py': '96c91d1f67c1dab1a55cbed9e6395a934cd79a1ca0b0e8d1a42222dae362316c',
    'adapters.py': '02e0997947241aaf4311c2a1844375440566439035298f511454f677137d7aeb',
    'audit.py': 'be1ccb10e869de221c18f43d843bcbdb4e7149a93e1b0dd2fe7b98558fe090a4',
    'cache.py': '534f1a5b316af16754f5ef2245b6fc646c8145148a8d7f066efa285b585df956',
    'checkpoint.py': 'd24e6384d3c5fd854d4bc8d780118df84d2d079bbe603dcd5bd674e698864851',
    'clock.py': '8bd6dd3f15096633a0f4e50b2b09447ae4dbc5f443bcefc6027ba035158363f1',
    'closure.py': '0e035fc9c0a92c92b13e90898416b624f6281c32c6fa2b5c03a05a967e61cb29',
    'common.py': '774b3abf0674d44a4e7a8d7e64ded14c1172494b505235adbe2bfcaf00eacdf7',
    'compression.py': 'a4f5402594fd22ab5fa84798a1610c5d57214c19a6a814dbac25f2eada5adbb0',
    'contracts.py': 'f02e7c16762094dff069658996f7789f6fe2ff8c160e53e19313d7314c6ef8a6',
    'control.py': 'cbd7e8d410154efca352a671f956440d66eb996d949b589927f2ac18e4fc53bb',
    'driver.py': '5073c8e7d3af528ced035462735b96fc7392ca5028a99aff092494ed0e7920db',
    'execution.py': 'c90c36bedb482168fd844107b72dbe8037b14517443e3fea2ebfbffcb216f24b',
    'lane.py': '616fbea7e604e33a085e82343c70dd386466fc79931c201af04377085850bc0a',
    'launcher.py': '4c43e7832f385a5c954b51b688933be4d8d401c346c666e3c679cd3ba3d507b5',
    'owner.py': 'f3129b44982a4d177b110dd4540a1a04b199085785c3ba30df719be1dd8136f4',
    'ownership.py': 'd2a7153bde574911e1fde2017a5cc71e352cad949a4d542031478f85ad261890',
    'preparation_v2.py': '62058181414cd6b0f017e4e2ee88af7aa1c15b3fda75da6b9add2ed127ea1f84',
    'protocol_bridge.py': 'd9d7c61d31a20da7ed806c5c95b043d3540d10722add90b2c6c66b98e9211de3',
    'provenance.py': '77107a534db3855b639531cf09c86410f53bdffea4eb37c3bc10507995166012',
    'qualification.py': '997e9bedf8a50656e86c1766f023fc2fd609643f089397782e5b58f4fa78e8cb',
    'replay.py': '91b4c4d72ef930a1ce30ed8e0c9251701c33b24f71c8faa961de0a9e5b82e8a2',
    'schedule.py': '361ad3b7bb76f04d737b0c330b5138fbcd39ff903658e57922ebf23d0340936d',
    'service_audit.py': 'bf9f129fb57e0e2fea677e67609a59318b753e55483b6a60f2fe296af836f341',
    'service.py': '9944ecb8bc9433933887d3960dd8a290ad422eab96dd45ec63f6a4cb3dd998e6',
    'shared_records.py': 'e500377ec785cb253c20bc9ba486c840d5caed62dfa446b6d43e8a844d9209d9',
    'source_bridge.py': '7f92ee7f5886588f31601340dea909915c300307bcf57ba9e479febb18d5b7a5',
    'transport.py': '313e24d70bdbe1ba2441e89019ae0541f3a377ee71b3525a1e15c57db93b1a37',
    'verifier.py': '140a23a7d5a129f766db4cef60a327e0cfb7d9cad6fe8e4b90ff35c69ee3d600',
    'database.py': '51327e383e5da53e6727a33181c1ff50e5cec820a31d0cbb5d00c07561982da7',
}

OLD_DATABASE_IMPORT = 'from tools.splendorust_cycle2_downstream_20261129.database import Coordinator'

# file -> [(before, after, exact occurrence count)]
EDITS = {
    '__init__.py': [
        ('"""Prospective second-cycle matched live comparison; no execution on import."""',
         '"""Prospective second-cycle matched live comparison, clock-domain recovery of 1 Dec 2026; no execution on import."""', 1),
    ],
    'common.py': [
        ('"""New live namespace; exact descriptors and exclusive output publication."""',
         '"""Recovery live namespace (clock-domain recovery of 1 Dec 2026); exact descriptors and exclusive output publication."""', 1),
        # Inside the recovery preparation folder: the frozen cycle publisher (cycle2_20261125.common.publish)
        # admits only the cycle OUT, PREP and the three original stage roots. Attempt R1 put OUT at
        # outputs/splendorust_cycle2_live_recovery_20261201_01 and its first cell write was refused.
        ("OUT=ROOT/'outputs/splendorust_cycle2_live_20261125_01'",
         "OUT=root.PREP/'live_recovery_20261201'/'live_r02'", 1),
        ("PREP=root.PREP/'live'", "PREP=root.PREP/'live_recovery_20261201'", 1),
        ("PACKAGE='tools.splendorust_cycle2_live_downstream_20261129'",
         "PACKAGE='tools.splendorust_cycle2_live_recovery_20261201'", 1),
    ],
    'clock.py': [
        ('from tools.splendorust_future_pause_20261122.coordinator import boot_id\n',
         'from tools.splendorust_future_pause_20261122.coordinator import boot_id\n\n'
         '# Clock-domain recovery (1 Dec 2026): tokens, deadlines and receipts all use perf_counter.\n'
         "MOVE_CLOCK='perf_counter'\n"
         "MOVE_CLOCK_IMPLEMENTATION='QueryPerformanceCounter()'\n", 1),
        ("    c.require(time.get_clock_info('monotonic').implementation==time.get_clock_info('perf_counter').implementation,\n"
         "        'Same qualified monotonic/performance hardware clock domain')",
         "    info=time.get_clock_info('perf_counter')\n"
         "    c.require(token.get('move_clock')==MOVE_CLOCK and info.implementation==MOVE_CLOCK_IMPLEMENTATION\n"
         "        and info.monotonic is True and info.adjustable is False,\n"
         "        'Token, deadline and receipt share the qualified perf_counter hardware clock domain')", 1),
        ("and time.monotonic()<token['deadline_monotonic']", "and time.perf_counter()<token['deadline_monotonic']", 1),
    ],
    'lane.py': [
        (OLD_DATABASE_IMPORT, 'from .database import Coordinator', 1),
        ('observed_utc=time.time(),observed_monotonic=time.monotonic())',
         'observed_utc=time.time(),observed_monotonic=time.perf_counter())', 1),
    ],
    'control.py': [
        (OLD_DATABASE_IMPORT, 'from .database import Coordinator', 1),
    ],
    'audit.py': [
        (OLD_DATABASE_IMPORT, 'from .database import Coordinator', 2),
    ],
    'replay.py': [
        ("    mono,wall=time.monotonic(),time.time();ns=time.monotonic_ns()\n"
         "    c.require(min(release['model_unix_deadline']-wall,release['model_monotonic_deadline']-mono)>121.,'Full unchanged replay allowance')\n"
         "    return dict(granted=True,status='ACTIVE',token_id=uuid.uuid4().hex,clock_domain=boot_id(),",
         "    mono,wall=time.perf_counter(),time.time();ns=time.perf_counter_ns()\n"
         "    c.require(min(release['model_unix_deadline']-wall,release['model_monotonic_deadline']-time.monotonic())>121.,'Full unchanged replay allowance')\n"
         "    return dict(granted=True,status='ACTIVE',token_id=uuid.uuid4().hex,clock_domain=boot_id(),move_clock='perf_counter',", 1),
    ],
    'execution.py': [
        ("    'live': 'tools.splendorust_cycle2_live_downstream_20261129.owner',",
         "    'live': 'tools.splendorust_cycle2_live_recovery_20261201.owner',", 1),
        ('from tools.splendorust_cycle2_downstream_20261129.inventory import require_candidate_sources',
         'from .inventory import require_candidate_sources', 1),
        ("'tools.splendorust_cycle2_live_downstream_20261129.execution',",
         "'tools.splendorust_cycle2_live_recovery_20261201.execution',", 1),
    ],
    'launcher.py': [
        ("    module = 'tools.splendorust_cycle2_live_downstream_20261129.launcher'",
         "    module = 'tools.splendorust_cycle2_live_recovery_20261201.launcher'", 1),
    ],
    'database.py': [
        ('"""Future-only cooperative pause coordinator; no player or process control.\n',
         '"""Future-only cooperative pause coordinator; no player or process control.\n\n'
         'Clock-domain recovery copy (1 Dec 2026): every move clock (dispatch, deadline, receipt,\n'
         'forfeit observation, pause snapshot) uses time.perf_counter, the trusted receipt clock.\n', 1),
        ("SCHEMA='cooperative_pause_coordinator_v1'", "SCHEMA='cooperative_pause_coordinator_perf_counter_v1'", 1),
        ('    mono=time.monotonic();utc=time.time()\n'
         '    return dict(utc=utc,monotonic=mono,monotonic_ns=time.monotonic_ns(),boot_id=boot_id())',
         '    mono=time.perf_counter();utc=time.time()\n'
         '    return dict(utc=utc,monotonic=mono,monotonic_ns=time.perf_counter_ns(),boot_id=boot_id())', 1),
        ("status='ACTIVE',clock_domain=now['boot_id'],", "status='ACTIVE',clock_domain=now['boot_id'],move_clock='perf_counter',", 1),
    ],
}

# Modules written new for the recovery (not copies). Tests live in tests/ and are not modules here.
NEW_MODULES = ('recovery_bridge.py', 'inventory.py', 'failed_attempt.py', 'prepare_recovery.py', 'smoke.py',
               'acceptance_recovery.py')


def _require(value, message):
    if not value:
        raise ValueError('CYCLE2_LIVE_RECOVERY: ' + message)


def original_path(name):
    return ROOT / (ORIGINAL_DATABASE if name == 'database.py' else ORIGINAL_LIVE + '/' + name)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _artifact(path):
    raw = Path(path).read_bytes()
    return dict(path=Path(path).relative_to(ROOT).as_posix(), bytes=len(raw), sha256=_sha(raw))


def render(name):
    raw = original_path(name).read_bytes()
    _require(_sha(raw) == ORIGINAL_SHA256[name], 'Frozen original bytes: ' + name)
    text = raw.decode('utf-8')
    # Keep each original's own line endings (database.py is CRLF; the live package is LF).
    newline = '\r\n' if '\r\n' in text else '\n'
    _require(newline == '\n' or text.count('\n') == text.count('\r\n'), 'Uniform original line endings: ' + name)
    for before, after, count in EDITS.get(name, ()):
        before, after = before.replace('\n', newline), after.replace('\n', newline)
        _require(text.count(before) == count, f'Declared replacement site present exactly {count}x in {name}: {before[:60]!r}')
        text = text.replace(before, after)
    return text.encode('utf-8')


def write():
    """Create absent copies only; never overwrite an existing file."""
    written = []
    for name in ORIGINAL_SHA256:
        target = HERE / name
        if target.exists():
            continue
        rendered = render(name)
        with open(target, 'xb') as stream:
            stream.write(rendered)
        written.append(name)
    return written


def verify():
    rows = []
    for name in sorted(ORIGINAL_SHA256):
        candidate = HERE / name
        _require(candidate.is_file() and candidate.read_bytes() == render(name),
                 'Copied module equals its frozen original plus only declared replacements: ' + name)
        rows.append(dict(name=name, original=_artifact(original_path(name)), candidate=_artifact(candidate),
                         replacements=[dict(before_sha256=_sha(b.encode()), after_sha256=_sha(a.encode()), count=n)
                                       for b, a, n in EDITS.get(name, ())]))
    present = sorted(p.name for p in HERE.glob('*.py'))
    _require(set(present) <= set(ORIGINAL_SHA256) | set(NEW_MODULES), 'No undeclared top-level module: ' + str(present))
    unchanged = sorted(n for n in ORIGINAL_SHA256 if n not in EDITS)
    return dict(schema='cycle2_live_recovery_source_bridge_v1', status='passed', package=PACKAGE,
                original_live_package=ORIGINAL_LIVE, original_database=ORIGINAL_DATABASE,
                modules=rows, byte_identical=unchanged, edited=sorted(EDITS),
                new_modules=[n for n in NEW_MODULES if (HERE / n).exists()], bridge=_artifact(Path(__file__)))


if __name__ == '__main__':
    import json
    import sys
    if sys.argv[1:] == ['write']:
        print('written:', write())
    print(json.dumps({k: v for k, v in verify().items() if k != 'modules'}, indent=1))
