"""Cycle-3 training CLI (design B.6 cli.py, C.2, C.4). Every command checks the corrected-rules sources first.

Order (design C.2, with admission moved before render; see the build notes):
  closeout-template --check K       read-only: the collection closeout fields (and, for a rerun, the manual checks)
  admit --check K --closeout R      the accepted collection (P3/training/admission01/admission.json)
  preflight [--live-gb G] [--quick] read-only: boot/clock, model-cutoff margin, commit headroom, disk, CPUs 0 and 8,
                                    pins and bridges, admission, no pending rerun, TR3 absent or equal to its render
  render                            TR3 into its forced path (only with a valid admission and no pending rerun), verify,
                                    then P3/training/source_bridge01.json
  verify                            the bridge over the repository (TR3 must exist)
  prepare --admission A --package-review P [--folder F] [--implementation I]
  freeze --contract C --review R [--destination D]
  qualify --stage S [--root D]      the one owned qualification phase (CPU 0), from the user's Terminal tab
  qualification-closeout --exit E   prints the closeout fields the independent reviewer must write
  prepare-scientific --exit E --closeout R [--destination D]
  freeze-scientific --contract C --review R [--destination D]
  request --stage S --qualification-exit E --admission A [--root D]
  launch --request Q --sha256 H     hash pin, Job pre-check, request checks, frozen launch.launch (Terminal tab only)
  accept --exit E                   training self-check P3/training/training_check.json (the closeout is independent)
  status [--root D]                 read-only presence of the training records and phase states
Paths are repository-relative POSIX paths of existing records; --folder/--destination/--root are relative to P3.

Review 01 fixes here: B1 accept binds the commitment's sealed population, both cache manifests and the offline result to
the admitted collection (check_population); N3 launch is hash-pinned; N14 preflight refuses only PROJECT processes
pinned to CPU 0 or 8 (pinned_processes states the rule); N15 closeout-template.
"""
import argparse
import ctypes
from ctypes import wintypes
import shutil
import sys
import time

from tools.splendorust_cycle3_20261206 import (collection_stage as cs, common as c, cycle_clock, execution, launch)
from . import admission, bridge, request as rq, stage as st

GB = 10 ** 9
COMMIT_HEADROOM = 12 * GB          # C.4 / F10
TRAINING_DISK = 6 * GB             # A.3: about 5 GB of training evidence
LIVE_DISK = 53 * GB                # C.4: live estimate 42-53 GB (the live team confirms)
MARGIN_SECONDS = 48 * 3600         # C.4: at least 48 h before the model cutoff ...
LIVE_SECONDS = 168 * 3600          # ... and at least the stage time plus 168 h of live
CHECK_SCHEMA = 'cycle3_training_scientific_self_check_v1'
CLOSEOUT = 'reviews/training_scientific_closeout01.json'
BUSY_CPUS = (st.MODEL_CPU, st.OTHER_CPU)


def item_of(relative):
    return c.artifact(c.ROOT / relative)


def admission_item():
    path = c.PREP / admission.DESTINATION
    c.require(path.is_file(), 'The collection is not admitted yet (admit first): no TR3, no training stage')
    return c.artifact(path)


# ---------------------------------------------------------------- read-only system checks

def commit_headroom():
    class Info(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('CommitTotal', ctypes.c_size_t), ('CommitLimit', ctypes.c_size_t),
                    ('CommitPeak', ctypes.c_size_t), ('PhysicalTotal', ctypes.c_size_t),
                    ('PhysicalAvailable', ctypes.c_size_t), ('SystemCache', ctypes.c_size_t),
                    ('KernelTotal', ctypes.c_size_t), ('KernelPaged', ctypes.c_size_t),
                    ('KernelNonpaged', ctypes.c_size_t), ('PageSize', ctypes.c_size_t),
                    ('HandleCount', wintypes.DWORD), ('ProcessCount', wintypes.DWORD), ('ThreadCount', wintypes.DWORD)]
    info = Info()
    info.cb = ctypes.sizeof(info)
    c.require(ctypes.WinDLL('psapi').GetPerformanceInfo(ctypes.byref(info), info.cb), 'Read system commit charge')
    return (info.CommitLimit - info.CommitTotal) * info.PageSize


PROJECT_MARKER = 'splendor'       # N14: in the command line, executable or working folder of every project process


def own_lineage():
    import psutil
    try:
        process = psutil.Process()
        return {process.pid} | {parent.pid for parent in process.parents()}
    except psutil.Error:
        return set()


def is_project(process):
    """N14 rule: a process is a project process when 'splendor' (case-insensitive) appears in its command line,
    executable path or working folder (every collection, rerun, audit and trainer worker runs
    python -B -u -m tools.splendorust_... from the repository). A python process whose command line cannot be read
    counts as a project process (it cannot be cleared); any other unreadable process does not."""
    import psutil
    texts, unreadable = [], False
    for read in (lambda: ' '.join(process.cmdline()), process.exe, process.cwd):
        try:
            texts.append(read() or '')
        except (psutil.Error, OSError):
            unreadable = True
    name = (process.info.get('name') or '').lower()
    return PROJECT_MARKER in ' '.join(texts).lower() or (unreadable and name.startswith('python'))


def pinned_processes(cpus=BUSY_CPUS):
    """Other processes restricted to a strict CPU subset that contains CPU 0 or 8, each marked project (is_project).
    preflight refuses project rows only and reports the others: an unrelated pinned process (a driver, a game, a
    vendor tool) can never false-refuse, while a collection/rerun/audit/trainer leftover on CPU 0 or 8 always does.
    This process and its parents are excluded."""
    import psutil
    every, mine = set(range(psutil.cpu_count())), own_lineage()
    rows = []
    for process in psutil.process_iter(['pid', 'name']):
        if process.info['pid'] in mine:
            continue
        try:
            affinity = set(process.cpu_affinity())
        except (psutil.Error, OSError):
            continue
        if affinity != every and affinity & set(cpus):
            rows.append(dict(pid=process.info['pid'], name=process.info['name'], cpus=sorted(affinity),
                             project=is_project(process)))
    return rows


def tr3_state():
    folder = c.ROOT / bridge.PACKAGE
    if not folder.exists():
        return 'absent'
    bridge.verify(c.ROOT, frozen=False)
    return 'equal_to_render'


def preflight(*, live_bytes=LIVE_DISK, quick=False, now=None):
    item = admission_item()
    admitted = admission.check(item, recompute=not quick)
    report = dict(schema='cycle3_training_preflight_v1', admission=item, case=admitted['case'],
                  pending_reruns=admission.pending_reruns(admitted['rerun'] or 0))
    c.require(report['pending_reruns'] == [], 'No rerun is pending')
    report['tr3'] = tr3_state()
    release = cycle_clock.release()
    report['cycle_clock'] = 'valid_same_boot'
    now = time.time() if now is None else now
    margin = release['model_unix_deadline'] - now
    need = max(MARGIN_SECONDS, st.SCIENTIFIC_SECONDS + LIVE_SECONDS)
    report['model_cutoff_hours'] = round(margin / 3600, 1)
    c.require(margin >= need, f'At least {need / 3600:.0f} h before the model cutoff (C.4)')
    report['commit_headroom_gb'] = round(commit_headroom() / GB, 1)
    c.require(report['commit_headroom_gb'] * GB >= COMMIT_HEADROOM, 'At least 12 GB commit headroom (close Firefox etc.)')
    plan = c.read(c.PLAN)
    free = shutil.disk_usage(c.ROOT).free
    disk_need = plan['limits']['final_reserve'] + TRAINING_DISK + live_bytes
    report.update(free_gb=round(free / GB, 1), disk_need_gb=round(disk_need / GB, 1))
    c.require(free >= disk_need, 'Free disk >= final_reserve + training + live estimate')
    rows = pinned_processes()
    busy = [row for row in rows if row['project'] is not False]
    report['pinned_cpu0_or_8'] = busy
    report['pinned_other'] = [row for row in rows if row['project'] is False]
    c.require(busy == [], 'CPUs 0 and 8 are idle: no project (collection, rerun, audit or trainer) process is pinned '
                          'there: ' + str(busy[:5]))
    report['pins'] = dict(relied_on=len(bridge.pinned(bridge.RELIED_ON)),
                          imported_unchanged=len(bridge.pinned(bridge.IMPORTED_UNCHANGED)),
                          originals=len(bridge.rendered()), frozen=bridge.frozen_summaries()['cycle3']['status'])
    report['shell'] = cs.shell_job()
    report['status'] = 'passed'
    return report


# ---------------------------------------------------------------- TR3 at its forced path (B.7, D10)

def render():
    """TR3 at its forced path, only after the admission (collection accepted and closed out, no pending rerun)."""
    item = admission_item()
    admitted = admission.check(item)
    c.require(admission.pending_reruns(admitted['rerun'] or 0) == [], 'No rerun is pending')
    folder = c.ROOT / bridge.PACKAGE
    if folder.exists():
        c.require(tr3_state() == 'equal_to_render', 'Existing TR3 equals its declared render')
        written = []
    else:
        written = bridge.write(c.ROOT, allow_repository=True)
    verified = bridge.summary(bridge.verify(c.ROOT))
    target = c.PREP / st.SOURCE_BRIDGE
    value = dict(schema=st.SOURCE_BRIDGE_SCHEMA, status='passed', admission=item, verify=verified)
    if target.exists():
        c.require(execution.read_bound(c.artifact(target)) == value, 'One source-bridge record')
        record = c.artifact(target)
    else:
        record = c.publish(target, value)
    return dict(written=written, record=record, rendered_sha256=verified['rendered_sha256'])


def verify():
    return bridge.summary(bridge.verify(c.ROOT))


# ---------------------------------------------------------------- launch and acceptance

def launch_request(request_item, sha256):
    """N3: the request is pinned by its sha256 (the printed command); then the Job pre-check, then every check."""
    c.require(type(sha256) is str and sha256 == request_item['sha256'], 'The request has the pinned sha256 (--sha256)')
    c.verify(request_item)
    shell = cs.shell_job()
    c.require(shell['can_launch'], "This shell is inside a Windows Job without breakaway; launch from the user's "
                                   'Terminal tab (nothing was written)')
    value = rq.check_request(request_item)
    rq.check_stage(value['stage'], value['inputs']['training_qualification_exit'], admission_item())
    return launch.launch(request_item)


def accept(exit_item):
    original, result = launch.validate_driver_exit(exit_item)
    payload = result['payload']
    c.require(original['operation'] == 'training' and payload['status'] == 'passed' and payload['models_fixed'] == 2
              and payload['checkpoint_selection'] is False and payload['best_seed_selection'] is False
              and payload['automatic_promotion'] is False, 'Completed scientific training driver without selection')
    request_item = execution.read_bound(exit_item)['request']
    value = rq.check_request(request_item)
    stage, admitted = rq.check_stage(value['stage'], value['inputs']['training_qualification_exit'], value_admission(value))
    offline_audit = execution.validate_exit(execution.read_bound(payload['offline_audit_exit']))
    c.require(offline_audit['payload']['result'] == payload['offline_audit'], 'Exact final offline audit exit')
    seal = st.trainer('seal')
    commitment = seal.validate_commitment(payload['commitment'])
    population = check_population(payload, commitment, admitted)
    root = c.ROOT / original['root']
    return c.publish(c.PREP / 'training' / 'training_check.json', dict(
        schema=CHECK_SCHEMA, status='passed', actual_driver_exit=exit_item, stage=original['stage'],
        driver_request=request_item, collection_admission=stage['collection_admission'], case=admitted['case'],
        population=population, commitment=payload['commitment'], models=[dict(id=m['id'], weights_sha256=m['weights_sha256'],
                                                       checkpoint=m['checkpoint']) for m in commitment['models']],
        training_cache=payload['training_cache'], assessment_cache=payload['assessment_cache'],
        offline=payload['offline'], offline_audit=payload['offline_audit'], driver_root=st.rel(root),
        models_fixed=2, checkpoint_selection=False, best_seed_selection=False, automatic_promotion=False,
        all_exact_owned_and_observer_absent=True, independent_closeout_required=st.rel(c.PREP / CLOSEOUT)))


def check_population(payload, commitment, admitted):
    """B1: the models were fitted on, and assessed with, the admitted collection. Fields TR3 writes and this binds:
    - commitment (cycle2_models_committed_v1): sealed_population.collection_acceptance and .collection_acceptance_exit
      equal the admission's; corpus_acceptance == sealed_population.training_cache_acceptance == payload training_cache;
    - each cache acceptance (cycle2_cache_acceptance_v1): status independently_verified, role train/assessment, manifest;
    - each cache manifest (cycle2_cache_v1): role, collection_acceptance, collection_acceptance_exit (the admission's),
      commitment (None for train, the payload commitment for assessment), qualification_only False,
      historical_data_relabelled False; the train manifest == sealed_population.training_cache_manifest;
    - the offline result (cycle2_offline_result_v1): commitment, training_cache, assessment_cache == the payload's."""
    source = dict(collection_acceptance=admitted['collection_acceptance'],
                  collection_acceptance_exit=admitted['collection_acceptance_exit'])
    population = commitment.get('sealed_population') or {}
    c.require({k: population.get(k) for k in source} == source,
              'The commitment seals the admitted collection (B1)')
    c.require(commitment.get('corpus_acceptance') == payload['training_cache'] == population.get('training_cache_acceptance'),
              'The committed models were fitted on this driver\'s training cache (B1)')
    manifests = {}
    for role, key, sealed_with in (('train', 'training_cache', None), ('assessment', 'assessment_cache', payload['commitment'])):
        accepted = execution.read_bound(payload[key])
        c.require(accepted.get('schema') == 'cycle2_cache_acceptance_v1' and accepted.get('status') == 'independently_verified'
                  and accepted.get('role') == role, f'An independently verified {role} cache (B1)')
        manifest = execution.read_bound(accepted['manifest'])
        c.require(manifest.get('schema') == 'cycle2_cache_v1' and manifest.get('role') == role
                  and {k: manifest.get(k) for k in source} == source and manifest.get('commitment') == sealed_with
                  and manifest.get('qualification_only') is False and manifest.get('historical_data_relabelled') is False,
                  f'The {role} cache comes from the admitted collection (B1)')
        manifests[role] = accepted['manifest']
    c.require(manifests['train'] == population.get('training_cache_manifest'), 'The sealed training cache manifest (B1)')
    offline = execution.read_bound(payload['offline'])
    c.require(offline.get('commitment') == payload['commitment'] and offline.get('training_cache') == payload['training_cache']
              and offline.get('assessment_cache') == payload['assessment_cache'],
              'The offline result covers this commitment and these caches (B1)')
    return dict(source, training_cache_manifest=manifests['train'], assessment_cache_manifest=manifests['assessment'])


def value_admission(request_value):
    return execution.read_bound(request_value['stage'])['collection_admission']


def status(root=None):
    """Read-only: which training records exist, and each owned phase's state under one driver root."""
    training = c.PREP / 'training'
    names = [admission.DESTINATION, st.SOURCE_BRIDGE, st.PREPARED + '/result.json', st.QUALIFICATION_FREEZE,
             st.QUALIFICATION_ROOT + '/observed_exit.json', st.SCIENTIFIC_CONTRACT, st.SCIENTIFIC_FREEZE,
             'training/training_check.json']
    report = dict(tr3='present' if (c.ROOT / bridge.PACKAGE).exists() else 'absent',
                  present=[n for n in names if (c.PREP / n).exists()], training_folder=training.is_dir())
    if root is not None:
        report['driver'] = cs.status(root)
    return report


def main(argv):
    from tools import future_training_rules_20261021 as guard
    guard.verify_runtime_sources()  # AGENTS.md: every new process checks the corrected-rules sources first
    parser = argparse.ArgumentParser(prog='python -B -m tools.splendorust_cycle3_training_stage_20261206.cli')
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('closeout-template').add_argument('--check', required=True)
    sub = commands.add_parser('admit'); sub.add_argument('--check', required=True); sub.add_argument('--closeout', required=True)
    sub = commands.add_parser('preflight'); sub.add_argument('--live-gb', type=float, default=LIVE_DISK / GB)
    sub.add_argument('--quick', action='store_true')
    commands.add_parser('render')
    commands.add_parser('verify')
    sub = commands.add_parser('prepare'); sub.add_argument('--admission', required=True)
    sub.add_argument('--package-review', required=True); sub.add_argument('--folder'); sub.add_argument('--implementation')
    for name in ('freeze', 'freeze-scientific'):
        sub = commands.add_parser(name); sub.add_argument('--contract', required=True)
        sub.add_argument('--review', required=True); sub.add_argument('--destination')
    sub = commands.add_parser('qualify'); sub.add_argument('--stage', required=True); sub.add_argument('--root')
    commands.add_parser('qualification-closeout').add_argument('--exit', required=True)
    sub = commands.add_parser('prepare-scientific'); sub.add_argument('--exit', required=True)
    sub.add_argument('--closeout', required=True); sub.add_argument('--destination')
    sub = commands.add_parser('request'); sub.add_argument('--stage', required=True)
    sub.add_argument('--qualification-exit', required=True); sub.add_argument('--admission', required=True)
    sub.add_argument('--root')
    sub = commands.add_parser('launch'); sub.add_argument('--request', required=True)
    sub.add_argument('--sha256', required=True)
    commands.add_parser('accept').add_argument('--exit', required=True)
    commands.add_parser('status').add_argument('--root')
    args = parser.parse_args(argv)
    if args.command == 'closeout-template':
        value = admission.closeout_template(item_of(args.check))
    elif args.command == 'admit':
        value = admission.admit(item_of(args.check), item_of(args.closeout))
    elif args.command == 'preflight':
        value = preflight(live_bytes=args.live_gb * GB, quick=args.quick)
    elif args.command == 'render':
        value = render()
    elif args.command == 'verify':
        value = verify()
    elif args.command == 'prepare':
        value = st.prepare(item_of(args.admission), item_of(args.package_review), folder=args.folder,
                           implementation=None if args.implementation is None else item_of(args.implementation))
    elif args.command == 'freeze':
        value = st.freeze(item_of(args.contract), item_of(args.review), args.destination)
    elif args.command == 'qualify':
        value = st.qualify(item_of(args.stage), root=args.root)
    elif args.command == 'qualification-closeout':
        value = st.qualification_closeout_template(item_of(args.exit))
    elif args.command == 'prepare-scientific':
        value = st.prepare_scientific(item_of(args.exit), item_of(args.closeout), args.destination)
    elif args.command == 'freeze-scientific':
        value = st.freeze_scientific(item_of(args.contract), item_of(args.review), args.destination)
    elif args.command == 'request':
        item = rq.write(item_of(args.stage), item_of(args.qualification_exit), item_of(args.admission), root=args.root)
        value = dict(request=item, launch=rq.launch_command(item), frozen_launch=rq.frozen_launch_command(item))
    elif args.command == 'launch':
        value = launch_request(item_of(args.request), args.sha256)
    elif args.command == 'accept':
        value = accept(item_of(args.exit))
    else:
        value = status(args.root)
    print(c.canonical(value))
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
