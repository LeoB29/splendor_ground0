"""Declared-edit source bridge for the cycle-3 collection packages (6 December 2026).

Design: docs/engineering/splendorust_cycle3_collection_design_20261206.md, sections 2-4. Pattern:
tools/splendorust_cycle2_live_recovery_20261201/recovery_bridge.py (the accepted R2 live route).

Two new packages are copies of frozen cycle-2 modules with ONLY the replacements declared below:
- root orchestration  tools/splendorust_cycle3_20261206/            from tools/splendorust_cycle2_20261125/
- collector           tools/splendorust_cycle3_collection_20261206/ from tools/splendorust_cycle2_collection_20261125_v3/
Child processes apply nothing at startup: command lines, module tables and relative imports inside the
copies name the cycle-3 packages.

render() refuses an original whose sha256 differs from its pin, or a replacement whose site count is not
exactly the declared count, and keeps each original's line endings (the originals are mixed: CRLF and LF).
write() creates missing copies only, never overwrites. verify() proves every copy equals render(original),
that no undeclared top-level module exists in either package and that the modules imported unchanged
still have their pinned bytes. Standard library only, so it can also materialize the copies.

CLI (from the repository root):  python -B -m tools.splendorust_cycle3_20261206.bridge write|verify
"""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = 'cycle3_collection_source_bridge_v1'

PACKAGES = {
    'root': 'tools/splendorust_cycle3_20261206',
    'collector': 'tools/splendorust_cycle3_collection_20261206',
}
ROOT_PACKAGE = 'tools.splendorust_cycle3_20261206'
COLLECTOR_PACKAGE = 'tools.splendorust_cycle3_collection_20261206'

# Modules written new for cycle 3 (not copies). Tests live in tests/ and are not modules here.
NEW_MODULES = {
    'root': ('bridge.py', 'collection_stage.py', 'custody.py', 'cycle_clock.py', 'plan.py', 'reservation.py',
             'stage_preparation.py'),
    'collector': ('teacher.py',),
}

C2 = 'tools/splendorust_cycle2_20261125/'
V3 = 'tools/splendorust_cycle2_collection_20261125_v3/'

# copy ('package/name') -> frozen original (repository-relative)
ORIGINALS = {
    'root/__init__.py': C2 + '__init__.py',
    'root/common.py': C2 + 'common.py',
    'root/execution.py': C2 + 'execution_v4.py',
    'root/launch.py': C2 + 'launch_v4.py',
    'root/pipeline.py': C2 + 'pipeline_v4.py',
    'root/audit_cache.py': C2 + 'audit_cache_v4.py',
    # Collector: the 13 v3 modules on the collection route (native_startup_fixture.py is not on it).
    # v3 imports its own schedule.py (relative); it is byte-identical to the base package's schedule.py.
    'collector/__init__.py': V3 + '__init__.py',
    'collector/adapters.py': V3 + 'adapters.py',
    'collector/audit.py': V3 + 'audit.py',
    'collector/collector.py': V3 + 'collector.py',
    'collector/common.py': V3 + 'common.py',
    'collector/control.py': V3 + 'control.py',
    'collector/data.py': V3 + 'data.py',
    'collector/owner.py': V3 + 'owner.py',
    'collector/preparation.py': V3 + 'preparation.py',
    'collector/qualification.py': V3 + 'qualification.py',
    'collector/replay.py': V3 + 'replay.py',
    'collector/schedule.py': V3 + 'schedule.py',
    'collector/service.py': V3 + 'service.py',
}

ORIGINAL_SHA256 = {
    C2 + '__init__.py': '1d5b4c80b9b707e82d6811b1f04f1b5f4333c4bf72c5561892c59364a1389e0e',
    C2 + 'common.py': '0d6e2b8024cf01426a06347fedd2807a6dceb83926b02644122b703e02de769c',
    C2 + 'execution_v4.py': '4e5156cca18a71d7f3bd694aaa53f24a8f1a4b589aa58b5d04ce021f0f7bca57',
    C2 + 'launch_v4.py': '135685b645968cca14eeabeb406f5b7854ca7bd243f13adea025ef64452836b3',
    C2 + 'pipeline_v4.py': '9eecce87fe555a37a7005202229d0e8a5cfc2519ff20433aca489627f729ea7f',
    C2 + 'audit_cache_v4.py': 'b40854ddf1e21660d2e0f27cc061bad8fcbb89e3e6ddc61e854cdd2b215739bb',
    V3 + '__init__.py': '3fa51715ab045391b756dbd446066acf931e2a75a2b8b32403b51e8c77c3c946',
    V3 + 'adapters.py': 'fb1e5f4f39e7e9e775cb96f0032456cc805fb62e054fc5db5eca8824df4c5165',
    V3 + 'audit.py': 'f8c5a3076ac807d87cf9bc5d80032cef5dd88c373176fde70a5358dd9ad5f4fb',
    V3 + 'collector.py': '93b63ceb14ee1ba1fec1c6140693881f0325cb662b5647b496cec15c7878d460',
    V3 + 'common.py': '77023977f90c78753a38d8530b55c2364cf14fc96b5fd5f8f64c53a52e6b369d',
    V3 + 'control.py': '94362857e7e9c396dd2b3e2564483bd46d6e92d7b2e9a829e582be0dec5ea9c8',
    V3 + 'data.py': 'fbf9d2ba7d9aa3f30fe51a36216d9175ebb56a46d9f155443611d3310d358a02',
    V3 + 'owner.py': '0ce3230cb1fcb012aa6b013af90814bb97d0168a08038dd09ba4b4b2a99c7bba',
    V3 + 'preparation.py': '4e0c355f655e0873472acff6711d5adc28de851729168a729573e09ca3ca5c0f',
    V3 + 'qualification.py': '5d22373107d29af25ead247c68a6786fd1ddb52b32850eadd72b898fb45ab6d2',
    V3 + 'replay.py': '0b2eb8beea0ba08b987bb9765a5b6dc12106d9751ae56b51440aa377093c47eb',
    V3 + 'schedule.py': 'f828d7f58c4ee5a127f3584fd512683b8f1e07c82aa7e2bf455d5f445489338c',
    V3 + 'service.py': 'e888107e11fcfdc5f81108b5c47be431c7a1d917a7e6895468fb86d1f13814a6',
}

# Imported unchanged by the copies (frozen, hash-bound here, never copied).
IMPORTED_UNCHANGED = {
    # c157: the reviewed coordinator with the 90 s busy wait, imported instead of future_pause's coordinator.
    'tools/splendorust_cycle2_downstream_20261129/database.py':
        '51327e383e5da53e6727a33181c1ff50e5cec820a31d0cbb5d00c07561982da7',
    # Still imported for boot_id(); its Coordinator is no longer imported by any copy.
    'tools/splendorust_future_pause_20261122/coordinator.py':
        '3585723fe37907d37068bd13f64ed0c69ccc810cacb89a3bfd073a55b25870d1',
    # Base JobKernel/JobCustody of custody.py (observer and driver custodies).
    'tools/splendorust_future_pause_20261122/service.py':
        '6463111d62d78bebbe4cb319c7038a2241300ab3759840317c7c607cf03d3003',
    # ownership.Kernel.members, the read that custody.BoundedMembers repeats (c137).
    'tools/splendorust_collection4096_resume_20261118_v2/ownership.py':
        '205429c471685000b6fff99cc9e8ea3feb7657df8a53e0a372a1f1e59028e399',
    # The R2 live loader that teacher.load_candidate calls at step 4 (design 7.1).
    'tools/splendorust_cycle2_live_recovery_20261201/checkpoint.py':
        'd24e6384d3c5fd854d4bc8d780118df84d2d079bbe603dcd5bd674e698864851',
}

PREP3 = 'outputs/splendorust_cycle3_preparation_20261206_01'
GAMES3 = 'outputs/splendorust_cycle3_collection_20261206_01'
TEACHER = 'cycle2_r0'
TEACHER_WEIGHTS = 'b1cfd8a0b8aa839dd365524d93878b467145d00b4c87adaeae79d1362ff1a323'
OLD_WEIGHTS = '1965afb0043dfb5a49d2e18aa3f4417c3d147331336af739b3c4051c69125aeb'  # larger_r0
ADOPTION = 'outputs/splendorust_cycle2_adoption_20261204_01/adoption.json'
ADOPTION_SHA256 = '0be3dc5aa7ad22659cbcfbc59544a44f4cf2cada007fc56f20a3826a6daeed0b'
EXPORT_DIR = ('outputs/splendorust_cycle2_preparation_20261125_01/live/downstream_c201_01/prepared/effective/'
              'checkpoints/cycle2_r0/')
EXPORT_SHA256 = 'bbe30d7e7456ca047c81dbfc1a0a980da7d44714e9b436be05f6f23f1fda516b'
PROFILE = ('outputs/splendorust_cycle2_preparation_20261125_01/live/downstream_c201_01/prepared/effective/'
           'profiles/cycle2_r0/research/legacy_p3_q512.json')
PROFILE_SHA256 = '1601c2ed3b8f4a9ece8d8a22e624ad5916091a9da535192a7a47d82f311c1dee'

FUTURE_PAUSE_COORDINATOR = 'from tools.splendorust_future_pause_20261122.coordinator import Coordinator'
C157_COORDINATOR = 'from tools.splendorust_cycle2_downstream_20261129.database import Coordinator'
FUTURE_PAUSE_CUSTODY = 'from tools.splendorust_future_pause_20261122.service import JobCustody'
CYCLE3_CUSTODY = 'from .custody import JobCustody  # cycle 3: c137 bounded listing, c201 member records'

# copy -> [(before, after, exact occurrence count)]; '\n' stands for the original's own line ending.
EDITS = {
    'root/__init__.py': [
        ('"""Prospective second learning cycle; prior study sources remain immutable."""',
         '"""Prospective third learning cycle (cycle 3, 6 Dec 2026); prior study sources remain immutable."""', 1),
    ],
    'root/common.py': [
        # (b) roots: the cycle OUT root lies under PREP3, inside the publisher's boundary (R1 lesson).
        ("OUT = ROOT / 'outputs/splendorust_cycle2_20261125_01'\n"
         "PREP = ROOT / 'outputs/splendorust_cycle2_preparation_20261125_01'\n",
         "OUT = ROOT / '" + PREP3 + "/cycle'\n"
         "PREP = ROOT / '" + PREP3 + "'\n", 1),
        # (d) adoption binding and study identity.
        ("ADOPTION = OUT / 'adoption.json'\n"
         "STUDY = 'splendorust_cycle2_20261125_v1'\n",
         "ADOPTION = ROOT / '" + ADOPTION + "'\n"
         "ADOPTION_SHA256 = '" + ADOPTION_SHA256 + "'\n"
         "STUDY = 'splendorust_cycle3_20261206_v1'\n", 1),
        # (d) teacher identity cycle2_r0, values from the adoption record. Not prepared_clone03/.../cycle2_r0:
        # that folder holds larger_r0's weights.
        ("WEIGHTS = '" + OLD_WEIGHTS + "'\n"
         "EXPORT = ROOT / ('outputs/splendorust_live4096_preparation_20261120_02/checkpoints/larger_r0/'\n"
         "                 + WEIGHTS + '/checkpoint_manifest.json')\n"
         "RESEARCH_PROFILE = ROOT / 'outputs/splendorust_live4096_preparation_20261120_02/profiles/larger_r0/research/legacy_p3_q512.json'\n",
         "TEACHER = '" + TEACHER + "'\n"
         "WEIGHTS = '" + TEACHER_WEIGHTS + "'\n"
         "EXPORT = ROOT / ('" + EXPORT_DIR + "'\n"
         "                 + WEIGHTS + '/checkpoint_manifest.json')\n"
         "EXPORT_SHA256 = '" + EXPORT_SHA256 + "'\n"
         "RESEARCH_PROFILE = ROOT / '" + PROFILE + "'\n"
         "RESEARCH_PROFILE_SHA256 = '" + PROFILE_SHA256 + "'\n", 1),
        # (b) the publish allowlist names exactly the cycle-3 roots (OUT lies under PREP).
        ("    allowed = (OUT, PREP,\n"
         "               ROOT / 'outputs/splendorust_cycle2_collection_20261125_01',\n"
         "               ROOT / 'outputs/splendorust_cycle2_training_20261125_01',\n"
         "               ROOT / 'outputs/splendorust_cycle2_live_20261125_01')\n",
         "    allowed = (OUT, PREP,\n"
         "               ROOT / '" + GAMES3 + "')\n", 1),
    ],
    'root/execution.py': [
        # (g) c137/c201: the driver's custody of each stage worker.
        (FUTURE_PAUSE_CUSTODY, CYCLE3_CUSTODY, 1),
        # (a) module table. The training entry names the future cycle-3 training package, which does not
        # exist yet: a training phase fails closed at import until that package is built and bridged.
        ("    'collection': 'tools.splendorust_cycle2_collection_20261125_v3.owner',\n"
         "    'training': 'tools.splendorust_cycle2_training_20261125_v3.worker',\n",
         "    'collection': '" + COLLECTOR_PACKAGE + ".owner',\n"
         "    'training': 'tools.splendorust_cycle3_training_20261206.worker',\n", 1),
        # (a) stage-worker command; validate_exit re-checks it through the same _command().
        ("'tools.splendorust_cycle2_20261125.execution_v4',", "'" + ROOT_PACKAGE + ".execution',", 1),
        # Design 6: every stage binds every module of both cycle-3 packages and carries no qualification prefix
        # (stage_preparation.require_candidate_sources), checked before anything else in validate_stage.
        ("def validate_stage(stage_item, plan_item):\n"
         "    stage = read_bound(stage_item)\n",
         "def validate_stage(stage_item, plan_item):\n"
         "    stage = read_bound(stage_item)\n"
         "    from .stage_preparation import require_candidate_sources  # cycle 3\n"
         "    require_candidate_sources(stage)  # cycle 3: both cycle-3 packages bound; no qualification prefix\n", 1),
    ],
    'root/launch.py': [
        # (a) relative module name; (g) c137/c201: the observer's custody of the driver.
        ('from . import common as c, execution_v4 as execution\n' + FUTURE_PAUSE_CUSTODY + '\n',
         'from . import common as c, execution\n' + CYCLE3_CUSTODY + '\n', 1),
        # (a) observer and driver module strings; validate_driver_exit re-checks them through command().
        ("    module = 'tools.splendorust_cycle2_20261125.'+('launch_v4' if role=='observer' else 'pipeline_v4')",
         "    module = '" + ROOT_PACKAGE + ".'+('launch' if role=='observer' else 'pipeline')", 1),
        # AGENTS.md: the observer checks the corrected-rules runtime sources once at startup, as every worker
        # does. A failure raises before the observer publishes its claim, so no driver starts (fail-closed).
        ("def observer(item):\n"
         "    value=request(item);root=c.ROOT/value['root']\n",
         "def observer(item):\n"
         "    from tools import future_training_rules_20261021 as guard  # cycle 3\n"
         "    runtime_sources=guard.verify_runtime_sources()  # cycle 3: before any claim; raises if changed\n"
         "    value=request(item);root=c.ROOT/value['root']\n", 1),
        # The passed check is recorded in the observer's claim (the claim is not read by any validator).
        ("    c.publish(root/'observer_claim.json',dict(identity=execution.identity(),request=item,time=c.now()))",
         "    c.publish(root/'observer_claim.json',dict(identity=execution.identity(),request=item,time=c.now(),\n"
         "                                            runtime_sources=runtime_sources))", 1),
    ],
    'root/pipeline.py': [
        # (a) relative module names.
        ('from . import common as c, execution_v4 as execution, launch_v4 as launch, audit_cache_v4 as audit_cache',
         'from . import common as c, execution, launch, audit_cache', 1),
        # (a) function-level imports of the collector (lines 53, 72, 76, 91, 150, 156).
        ('tools.splendorust_cycle2_collection_20261125_v3', COLLECTOR_PACKAGE, 6),
        # (f) c157 (unused import in qualify_collection, redirected so no copy names the old coordinator).
        (FUTURE_PAUSE_COORDINATOR, C157_COORDINATOR, 1),
        # (b) literal cell roots inside function bodies (lines 95 and 169).
        ("root=c.ROOT/'outputs/splendorust_cycle2_collection_20261125_01/engineering_retry01/cell'",
         "root=c.ROOT/'" + GAMES3 + "/engineering01/cell'", 1),
        ("root=c.ROOT/'outputs/splendorust_cycle2_collection_20261125_01/cells'/cell['cell_id']",
         "root=c.ROOT/'" + GAMES3 + "/cells'/cell['cell_id']", 1),
        # (e) new fit identifiers (seeds and parent are not carried by any copied module).
        ("records.append(dict(fit_id='cycle2_'+suffix,", "records.append(dict(fit_id='cycle3_'+suffix,", 1),
    ],
    'root/audit_cache.py': [
        # (a) execution_v4 is copied as execution.py, so the one relative import must follow it.
        ('from . import common as c, execution_v4 as execution', 'from . import common as c, execution', 1),
    ],
    'collector/__init__.py': [
        ('"""Prospective corrected r0 self-play collection; imports perform no model work."""',
         '"""Prospective corrected cycle2_r0 self-play collection for cycle 3 (6 Dec 2026); imports perform no model work."""', 1),
    ],
    'collector/common.py': [
        # (b) roots: preparation under PREP3/collection (collection drivers live there), games in GAMES3.
        ("PREP = ROOT/'outputs/splendorust_cycle2_preparation_20261125_01/collection'\n"
         "OUT = ROOT/'outputs/splendorust_cycle2_collection_20261125_01'\n",
         "PREP = ROOT/'" + PREP3 + "/collection'\n"
         "OUT = ROOT/'" + GAMES3 + "'\n", 1),
        # (c) collector plan schema.
        ("SCHEMA = 'splendorust_cycle2_collection_v1'", "SCHEMA = 'splendorust_cycle3_collection_v1'", 1),
        # (d) teacher identity cycle2_r0 (adoption record 0be3dc5a...).
        ("TEACHER = 'larger_r0'\n"
         "WEIGHTS = '" + OLD_WEIGHTS + "'\n",
         "TEACHER = '" + TEACHER + "'\n"
         "WEIGHTS = '" + TEACHER_WEIGHTS + "'\n", 1),
    ],
    'collector/schedule.py': [
        # (c) new seed domain, purpose and schema; split sizes unchanged.
        ("DOMAIN='splendorust_cycle2_collection_20261125_v1'", "DOMAIN='splendorust_cycle3_collection_20261206_v1'", 1),
        ("'fresh_corrected_cycle2_source'", "'fresh_corrected_cycle3_source'", 1),
        ("schema='cycle2_schedule_v1'", "schema='cycle3_schedule_v1'", 1),
    ],
    'collector/preparation.py': [
        # (c) capture-profile purpose string.
        ("purpose='cycle2_corrected_r0_selfplay_capture'", "purpose='cycle3_corrected_cycle2_r0_selfplay_capture'", 1),
    ],
    'collector/service.py': [
        # (g) c137/c201: lane custody (stage worker, via control.py) and service custody (lane) both use
        # the cycle-3 subclasses of this module's own frozen JobKernel/JobCustody.
        ("        self.retained.clear()\n\n\ndef serve(conn,folder,backend,options,deadlines):",
         "        self.retained.clear()\n\n\n"
         "# Cycle 3 (c137, c201): bounded member listing and per-read member records; fail-closed checks unchanged.\n"
         "from tools.splendorust_cycle3_20261206.custody import bounded as _cycle3_bounded\n"
         "JobKernel,JobCustody=_cycle3_bounded(JobKernel,JobCustody)\n\n\n"
         "def serve(conn,folder,backend,options,deadlines):", 1),
    ],
    'collector/control.py': [
        (FUTURE_PAUSE_COORDINATOR, C157_COORDINATOR, 1),
    ],
    'collector/collector.py': [
        (FUTURE_PAUSE_COORDINATOR, C157_COORDINATOR, 1),
    ],
    'collector/owner.py': [
        (FUTURE_PAUSE_COORDINATOR, C157_COORDINATOR, 1),
        # (a) hidden back-reference: phases are validated by the cycle-3 executor, not cycle 2's.
        ('from tools.splendorust_cycle2_20261125.execution_v4 import validate_exit',
         'from ' + ROOT_PACKAGE + '.execution import validate_exit', 1),
    ],
    'collector/audit.py': [
        (FUTURE_PAUSE_COORDINATOR, C157_COORDINATOR, 2),
    ],
    'collector/replay.py': [
        ('__import__("tools.splendorust_future_pause_20261122.coordinator",fromlist=["Coordinator"])',
         '__import__("tools.splendorust_cycle2_downstream_20261129.database",fromlist=["Coordinator"])', 1),
        (FUTURE_PAUSE_COORDINATOR, C157_COORDINATOR, 1),
    ],
    'collector/adapters.py': [
        # (d) design 7.1: the teacher loads through teacher.py (exact adopted cycle2_r0 binding around the R2
        # live loader) instead of the frozen RES3 loader, which refuses cycle2_r0. Lines 101 and 183;
        # ModelOpponent (line 184) stays from RES3.
        ("    from tools.splendorust_live4096_resume3_20261123 import checkpoint\n",
         "    from . import teacher as checkpoint\n", 2),
    ],
}

# Nothing is pending: the teacher loader (design 7.1) is the declared adapters.py edit above.
PENDING = ()


def _require(value, message):
    if not value:
        raise ValueError('CYCLE3_BRIDGE: ' + message)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _artifact(path, root):
    raw = Path(path).read_bytes()
    return dict(path=Path(path).relative_to(root).as_posix(), bytes=len(raw), sha256=_sha(raw))


def _split(key):
    package, name = key.split('/', 1)
    _require(package in PACKAGES and '/' not in name and name.endswith('.py'), 'Top-level module key: ' + key)
    return package, name


def copy_path(key, base=ROOT):
    package, name = _split(key)
    return Path(base) / PACKAGES[package] / name


def render(key, *, source_root=ROOT):
    """The exact bytes of a copy: its frozen original plus only the declared replacements."""
    _split(key)
    original = ORIGINALS[key]
    raw = (Path(source_root) / original).read_bytes()
    _require(_sha(raw) == ORIGINAL_SHA256[original], 'Frozen original bytes: ' + original)
    text = raw.decode('utf-8')
    newline = '\r\n' if '\r\n' in text else '\n'
    _require(newline == '\n' or text.count('\n') == text.count('\r\n'), 'Uniform original line endings: ' + original)
    for before, after, count in EDITS.get(key, ()):
        before, after = before.replace('\n', newline), after.replace('\n', newline)
        _require(type(count) is int and count > 0 and text.count(before) == count,
                 f'Declared replacement site present exactly {count}x in {original}: {before[:70]!r}')
        text = text.replace(before, after)
        _require(text.count(after) >= count, f'Declared replacement applied in {key}: {after[:70]!r}')
    return text.encode('utf-8')


def write(base=ROOT, *, source_root=ROOT):
    """Create absent copies only; never overwrite an existing file."""
    written = []
    for key in ORIGINALS:
        target = copy_path(key, base)
        if target.exists():
            continue
        rendered = render(key, source_root=source_root)
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, 'xb') as stream:
            stream.write(rendered)
        written.append(key)
    return written


def verify(base=ROOT, *, source_root=ROOT):
    rows = []
    for key in sorted(ORIGINALS):
        candidate = copy_path(key, base)
        _require(candidate.is_file() and candidate.read_bytes() == render(key, source_root=source_root),
                 'Copied module equals its frozen original plus only declared replacements: ' + key)
        rows.append(dict(copy=key, original=_artifact(Path(source_root) / ORIGINALS[key], source_root),
                         candidate=_artifact(candidate, base),
                         replacements=[dict(before_sha256=_sha(b.encode()), after_sha256=_sha(a.encode()), count=n)
                                       for b, a, n in EDITS.get(key, ())]))
    present = {}
    for package, folder in PACKAGES.items():
        names = sorted(p.name for p in (Path(base) / folder).glob('*.py'))
        declared = {_split(k)[1] for k in ORIGINALS if k.startswith(package + '/')} | set(NEW_MODULES[package])
        _require(set(names) <= declared, f'No undeclared top-level module in {folder}: {names}')
        present[package] = names
    unchanged = []
    for path, expected in sorted(IMPORTED_UNCHANGED.items()):
        item = _artifact(Path(source_root) / path, source_root)
        _require(item['sha256'] == expected, 'Module imported unchanged keeps its frozen bytes: ' + path)
        unchanged.append(item)
    new = [f'{package}/{name}' for package in PACKAGES for name in NEW_MODULES[package]
           if (Path(base) / PACKAGES[package] / name).is_file()]
    return dict(schema=SCHEMA, status='passed', packages=PACKAGES, modules=rows,
                byte_identical=sorted(k for k in ORIGINALS if k not in EDITS),
                edited=sorted(EDITS), replacement_sites=sum(n for v in EDITS.values() for _, _, n in v),
                new_modules=new, present_modules=present, imported_unchanged=unchanged,
                pending=list(PENDING), bridge=_artifact(Path(__file__), ROOT))


def summary(result):
    return {k: v for k, v in result.items() if k != 'modules'}


def main(argv):
    if argv == ['write']:
        written = write()
        print(json.dumps(dict(written=written, verify=summary(verify())), indent=1))
        return 0
    if argv == ['verify']:
        print(json.dumps(verify(), indent=1))
        return 0
    print('usage: python -B -m tools.splendorust_cycle3_20261206.bridge write|verify', file=sys.stderr)
    return 2


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
