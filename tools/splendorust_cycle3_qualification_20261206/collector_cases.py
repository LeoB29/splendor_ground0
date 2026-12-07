"""The cycle-3 collector's own qualification (qualification.run, unchanged) run standalone. QUALIFICATION ONLY.

Two cycle-3 Services: r0_capture (cycle2_r0 through teacher.py and the capture native) and r0_reference
(cycle2_r0 through teacher.py and the adoption research profile, research native). Each frozen counterexample
case (build_qualification_cases: the cases and the private hidden variant) is decided by both; the capture is
compared with the research reference by compare_capture_reference; the captured rows go through the accepted
loader (qualify_captured_rows). The plan here carries only the fields qualification.run and service_options
read; it is not a scientific plan and no stage exists.

    python -B -m tools.splendorust_cycle3_qualification_20261206.collector_cases [--name NAME]
"""
import argparse
import json
import sys
import time
import traceback

from tools.splendorust_cycle3_collection_20261206 import common as cc
from . import binding

if __name__ in ('__main__', '__mp_main__'):
    BINDING = binding.bind_output_root(__spec__.name, __name__)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default='collector_cases_01')
    args = parser.parse_args(argv)
    from . import common
    sources = common.startup_sources()
    from tools.splendorust_cycle3_collection_20261206 import qualification
    from tools.splendorust_selfplay_pilot_resume2_20261103.data import build_qualification_cases
    started_wall, started = time.time(), time.perf_counter()
    folder = common.run_folder(args.name)
    receipt = common.save_receipt(folder, sources)
    observed, chosen = common.placement()
    teacher = common.cycle3_teacher(folder, common.native())
    built = build_qualification_cases()
    cases = cc.save(folder / 'qualification_cases.json', built)
    plan = common.plan(teacher, observed, chosen, qualification_cases=cases)
    release = common.release(hours=1.)
    cc.save(folder / 'run.json', dict(schema='cycle3_collector_cases_run_v1', check='collector_qualification_run_standalone',
        qualification_only=True, command=[sys.executable, '-B', '-m', __spec__.name, *sys.argv[1:]], binding=BINDING,
        bound_state=binding.state(), runtime_sources=receipt, plan=plan, release=release,
        case_ids=[case.get('id') for case in built['cases']] + ['private_variant'], started_utc=started_wall))
    try:
        result = qualification.run(plan, folder / 'run', release, lambda: None, receipt)
    except BaseException:
        cc.save(folder / 'failure.json', dict(error=traceback.format_exc(), seconds=time.perf_counter() - started))
        raise
    item = cc.save(folder / 'result.json', dict(result=result, seconds=time.perf_counter() - started,
                                                cases=len(built['cases']) + 1))
    print(json.dumps(dict(status=result['status'], comparisons=len(result['comparisons']),
                          proofs=[c['proof'] for c in result['comparisons']],
                          case_ids=[c['case_id'] for c in result['comparisons']],
                          loader_status=result['loader'].get('status') if isinstance(result['loader'], dict) else None,
                          seconds=time.perf_counter() - started, result_file=item), indent=1, default=str))
    return result


if __name__ == '__main__':
    main()
