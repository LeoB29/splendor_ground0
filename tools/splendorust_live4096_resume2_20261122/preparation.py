"""Model-free reservation, qualification freeze and separately authorized main freeze."""
from copy import deepcopy
import argparse
import math
import os
import shutil
from pathlib import Path
import sys
from . import common as c

PRIOR=c.ROOT/'outputs/splendorust_sixworld512_20261114_02/freeze.json'


def design():
    from . import sequential
    return dict(study=c.STUDY,models=list(c.MODEL_IDS),candidates=list(c.CANDIDATES),reference='parent',
        designated_candidate=c.DESIGNATED_CANDIDATE,outcome_rule=c.OUTCOME_RULE,
        historical_55_percent_and_per_seat_rules='descriptive_only',automatic_promotion=False,
        simulations=512,worlds=3,cpuct=.4,depth=64,dynamic_fpu=True,precision='float32',inference_batch=1,
        sampling_mode='legacy',world_seed_label='A',encoding_seed_label='A',internal_seconds=119.,external_seconds=120.,
        qualification_operational_games=8,main_games_maximum=3600,main_pairs_maximum=1800,
        games_per_interim=400,pairs_per_candidate_per_interim=100,
        serial_replay='all8 operational games and prospectively selected entire main games',
        exact_outputs_and_float32_bits=True,numerical_tolerances=None,timeout_policy='loss_preserve_continue_next_game',
        other_failure_policy='incomplete_stop',automatic_retries=0,replacement_games=0,
        all_games_evaluation_only=True,training=False,main_launch_authorized=False,
        sequential=sequential.configuration(),**c.IDENTITY)


def unique(items):
    values={}
    for item in items:c.require(values.setdefault(item['path'],item)==item,'Consistent artifact binding: '+item['path'])
    return sorted(values.values(),key=lambda x:x['path'])


def source_inputs():
    from tools.splendorust_search512_20261101.preparation import python_dependencies
    root=c.ROOT/c.PACKAGE.replace('.','/')
    files=list(root.rglob('*.py'));paths=python_dependencies(files)
    c.require(not any('splendorust_parallel_throughput' in p.as_posix() for p in paths),
        'Unaccepted parallel pilot cannot be imported as a dependency')
    return [c.artifact(path) for path in sorted(set(paths+[c.BRIEF,c.PROTOCOL,
        c.ROOT/'docs/engineering/splendorust_live4096_execution_20261120.md']))]


def _console(plan):
    """Bind current same-path Windows host separately from historical evidence."""
    inherited=plan['console_executable'];path=c.normalized(Path(os.environ['SystemRoot'])/'System32/conhost.exe')
    c.require(c.normalized(inherited['path'])==path,'Same System32 console host path')
    current=c.artifact(path)
    if current!=inherited:
        plan['console_rebinding']=dict(path=current['path'],inherited_sha256=inherited['sha256'],
            inherited_bytes=inherited['bytes'],current_sha256=current['sha256'],current_bytes=current['bytes'],
            reason='Current same-path Windows-serviced console host is independently bound for this new study')
    plan['console_executable']=current
    plan['inherited_worker_inputs']=[current if c.normalized(x['path'])==path else x for x in plan['inherited_worker_inputs']]


def _reservation():
    item=c.artifact(c.OUT/'reserved/reservation_receipt.json');receipt=c.read(c.resolve(item))
    c.require(receipt['status']=='reserved' and receipt['model_calls']==0
        and receipt['games_played']==0,'Completed model-free schedule reservation')
    c.verify(list(receipt['artifacts'].values()))
    initials=c.read(c.resolve(receipt['artifacts']['initials']))
    c.require(initials['independent_setups']==1804 and len(initials['snapshots'])==1804,
        'All 1800 main and 4 operational setups frozen before models')
    c.verify([row['artifact'] for row in initials['snapshots'].values()])
    inventory=c.read(c.resolve(receipt['artifacts']['seed_inventory']))
    c.require(inventory['status']=='passed' and inventory['collisions']==[] and inventory['target_count']==4,
        'Complete fresh operational registered schedule collision check')
    from . import schedule
    schedules=c.read(c.resolve(receipt['artifacts']['schedules']))
    c.require(schedules=={stage:schedule.stage_specs(stage) for stage in ('operational','main')},'Exact reserved schedules')
    c.require(c.read(c.resolve(receipt['artifacts']['pairs']))==
        {stage:schedule.pair_descriptors(stage,initials) for stage in ('operational','main')},
        'Pair game IDs ordered by candidate seat with identical reserved setups')
    preserved=c.read(c.resolve(receipt['artifacts']['preserved_main']));prior,_=schedule.preserved_main()
    c.require(preserved['status']=='passed' and preserved['artifacts']==prior and
        preserved['changed_main_seeds']==preserved['changed_main_games']==preserved['main_games_played']==0,
        'Main sample preserved without resampling or prior play')
    return item,receipt


def prepare():
    from tools.future_training_rules_20261021 import verify_runtime_sources
    from . import checkpoint,topology
    from .live import adapters,qualification
    c.require(not (c.PREP/'prepared.json').exists() and not c.QUAL_PLAN.exists() and not c.PLAN.exists(),
        'Separate single-use preparation')
    c.require(c.sha(c.TRAINING_OUT/'freeze.json')==c.TRAINING_FREEZE_SHA,'Accepted training freeze preserved')
    sources=verify_runtime_sources();prior=c.read(PRIOR)
    c.require(sources==prior['corrected_source_receipt'],'Unchanged accepted corrected rules and catalogue')
    reservation,reservation_doc=_reservation()
    c.require(reservation_doc['corrected_source_receipt']==sources,'Reservation corrected rules binding')
    exported=checkpoint.prepare();profiles=adapters.prepare_profiles(exported['models'])
    plan=dict(schema='live4096_preparation_v1',study_id=c.STUDY,design=design(),
        outcome_rule=c.OUTCOME_RULE,designated_candidate=c.DESIGNATED_CANDIDATE,
        corrected_source_receipt=sources,model_manifests=exported['models'],checkpoint_bindings=exported['bindings'],
        export_proofs=exported['proofs'],**profiles,graph_parity_plan=prior['graph_parity_plan'],
        console_executable=prior['console_executable'],accepted_runtime_freeze=c.artifact(PRIOR),
        training_freeze=c.artifact(c.TRAINING_OUT/'freeze.json'),source_commitment=c.artifact(c.COMMITMENT),
        predecessor_exits=[c.artifact(c.TRAINING_OUT/'observed_owner_exit.json'),
            c.artifact(c.TRAINING_OUT/'launch/actual_exit.json'),c.artifact(c.TRAINING_OUT/'observed_launcher_exit.json')],
        reservation=reservation,reserved_artifacts=reservation_doc['artifacts'],
        preserved_main=reservation_doc['artifacts']['preserved_main'],
        brief=c.artifact(c.BRIEF),protocol=c.artifact(c.PROTOCOL),
        inherited_worker_inputs=unique(prior['worker_inputs']),main_launch_authorized=False,
        preparation_only=True,models_run=0,games_run=0,**c.IDENTITY)
    _console(plan)
    plan['qualification_plan']=c.save(c.PREP/'live_inputs/qualification_plan.json',qualification.build_plan())
    plan.update(initials=reservation_doc['artifacts']['initials'],schedules=reservation_doc['artifacts']['schedules'],
        pair_schedule=reservation_doc['artifacts']['pairs'])
    top=topology.read_topology();plan.update(topology=top,placement=topology.choose_placement(top))
    plan['worker_inputs']=unique(plan['inherited_worker_inputs']+source_inputs())
    c.verify(plan['worker_inputs']);c.require('torch' not in sys.modules,'Preparation must remain model-free')
    return c.save(c.PREP/'prepared.json',plan)


def _proofs(tests,review,fixture,code):
    proof,audit,probe=(c.read(path) for path in (tests,review,fixture))
    c.require(proof['status']=='passed' and proof['failed']==proof['skipped']==0 and
        proof['models']==proof['games']==0 and proof['collected']==proof['passed'] and proof['passed']>0,
        'All model-free tests passed without skipped cases')
    c.require(proof['inputs']==code,'Tests cover exact final dependency inventory')
    c.require(audit['approved'] is True and not audit['blocking_findings'],'Independent review approval')
    reviewed={x['path']:x for x in audit['inputs']}
    for item in code:
        if item['path'].startswith(c.PACKAGE.replace('.','/')+'/'):
            c.require(reviewed.get(item['path'])==item,'Reviewed final study source: '+item['path'])
    c.require(probe['status']=='passed' and probe['detached'] is True and probe['models']==probe['games']==0,
        'Passed real detached ownership fixture without models')
    for name in ('owner.py','runtime.py','fixture.py'):
        c.require(c.artifact(c.ROOT/c.PACKAGE.replace('.','/')/name) in probe['inputs'],'Fixture covers final '+name)
    c.verify(proof['inputs']+audit['inputs']+probe['inputs'])
    return dict(tests=c.artifact(tests),independent_review=c.artifact(review),detached_fixture=c.artifact(fixture))


def freeze_qualification(tests,review,fixture,statistics,statistical_reuse):
    from . import statistical_qualification,statistical_reuse as reuse
    c.require(not c.QUAL_PLAN.exists() and not c.PLAN.exists(),'Exclusive prospective qualification freeze')
    plan=c.read(c.PREP/'prepared.json');c.require(plan['design']==design(),'Unchanged prepared design')
    current_protocol=c.artifact(c.PROTOCOL)
    if plan['protocol']!=current_protocol:
        c.require(plan['protocol']['path']==current_protocol['path'],'Same separate implementation protocol')
        plan['prepared_protocol_sha256']=plan['protocol']['sha256']
        plan['protocol']=current_protocol
        plan['protocol_pre_freeze_clarification']='Final prospective protocol revision, including measured storage/readback costs and main time bounds, recorded before freeze; no frozen or active clock changed'
    code=source_inputs();proofs=_proofs(tests,review,fixture,code)
    stats=c.read(statistics);checked=statistical_qualification.verify_qualification(stats)
    c.require(checked['qualification_passed'] is True and stats['status']=='passed','Sequential checker qualified')
    reuse.verify_reuse(c.read(statistical_reuse),c.artifact(statistics))
    c.verify(stats['inputs']);reservation,_=_reservation();c.require(plan['reservation']==reservation,'Same full reservation')
    plan.update(schema='live4096_qualification_freeze_v1',stage='qualification',phase='qualification',**proofs,
        statistical_qualification=c.artifact(statistics),statistical_reuse=c.artifact(statistical_reuse),
        preparation=c.artifact(c.PREP/'prepared.json'),
        limits=dict(total_seconds=c.QUAL_TOTAL_SECONDS,model_seconds=c.QUAL_MODEL_SECONDS,
            process_rss=c.PROCESS_RSS,aggregate_rss=c.AGGREGATE_RSS,evidence_bytes=c.MAX_EVIDENCE_BYTES,disk_floor=c.MIN_DISK),
        authorized_modes=['qualification','operational','replay','acceptance'],
        main_launch_authorized=False,frozen_at=c.now())
    plan['worker_inputs']=unique(plan['inherited_worker_inputs']+code)
    plan['inputs']=unique(plan['worker_inputs']+list(c.nested_artifacts(plan)))
    c.verify(plan['inputs']);c.require('torch' not in sys.modules,'Qualification freeze performs no model work')
    return c.save(c.QUAL_PLAN,plan)


def measured_limits(summary):
    """Prospective formula; resource forecasts do not replace actual qualification."""
    for key in ('bytes_per_game','peak_process_rss','peak_aggregate_rss'):
        c.require(type(summary.get(key)) in (int,float) and math.isfinite(summary[key]) and summary[key]>0,
            'Positive finite measured qualification quantity: '+key)
    evidence=math.ceil(1.25*summary['bytes_per_game']*3600)
    process=max(2*c.GiB,math.ceil(2*summary['peak_process_rss']/c.GiB)*c.GiB)
    aggregate=max(8*c.GiB,math.ceil(2*summary['peak_aggregate_rss']/c.GiB)*c.GiB,process)
    return dict(total_seconds=c.TOTAL_SECONDS,model_seconds=c.MODEL_SECONDS,process_rss=process,
        aggregate_rss=aggregate,evidence_bytes=evidence,disk_floor=c.MIN_DISK),evidence+5*c.GiB


def freeze_final(tests,review,fixture,qualification_folder=None):
    c.require(c.QUAL_PLAN.exists() and not c.PLAN.exists(),'Passed qualification precedes exclusive main freeze')
    folder=Path(qualification_folder or c.PREP/'qualification');plan=c.read(c.QUAL_PLAN);code=source_inputs()
    c.require(plan['worker_inputs']==unique(plan['inherited_worker_inputs']+code),
        'All qualified execution source must remain byte-identical')
    proofs=_proofs(tests,review,fixture,code)
    summary=c.read(folder/'qualification_summary.json');complete=c.read(folder/'complete.json')
    owner=c.read(folder/'owner_final.json');exit_receipt=c.read(folder/'observed_launcher_exit.json')
    c.require(summary['schema']=='live4096_qualification_summary_v1' and summary['status']=='passed' and
        summary['plan']==c.artifact(c.QUAL_PLAN) and summary['games']==8 and
        summary['all_operational_passed'] is True and summary['model_calls_exact'] is True,
        'All eight excluded operational games and exact qualification passed')
    c.require(complete['status']=='passed' and owner['error'] is None and exit_receipt['status']=='passed',
        'Independent acceptance and actual owner/launcher exit must all pass')
    # The separately owned observer checks concrete original OS handles and
    # cleanup; its complete accepted receipt is bound below, not inferred here.
    c.require(exit_receipt.get('actual_exit_observed') is True and exit_receipt.get('exact_launcher_absent') is True
        and exit_receipt.get('actual_launcher_exit')==0 and exit_receipt['plan']==c.artifact(c.QUAL_PLAN),
        'Actual launcher exit and exact owned absence observed')
    c.verify([exit_receipt['observed_owner_exit']]);observed_owner=c.read(c.resolve(exit_receipt['observed_owner_exit']))
    c.require(observed_owner['status']=='passed' and observed_owner['actual_root_exit']==0 and
        observed_owner['error'] is None and observed_owner['cleanup_errors']==[],
        'Actual original owner exit and complete cleanup')
    for identity in (observed_owner['identity'],exit_receipt['launcher_identity'],exit_receipt['observer_identity']):
        c.require(not c.exact_alive(identity),'Qualification root, launcher and observer must actually exit before final freeze')
    acceptance_item=complete['payload']['independent_acceptance'];c.verify([acceptance_item])
    acceptance=c.read(c.resolve(acceptance_item))
    c.require(complete['payload']['status']=='verified_pending_actual_root_exit' and acceptance['status']=='passed'
        and acceptance['exit_code']==0 and acceptance['cleanup_errors']==[],'Independent saved-evidence acceptance exited successfully')
    c.verify(list(c.nested_artifacts(summary))+list(c.nested_artifacts(complete)))
    limits,disk=measured_limits(summary)
    c.require(summary['required_main_free_bytes']==disk and summary['main_evidence_cap']==limits['evidence_bytes'],
        'Measured evidence admission formula unchanged')
    actual_free=shutil.disk_usage(c.OUT).free
    c.require(actual_free>=disk,'Actual storage below measured full-study allowance; report shortage before final freeze')
    plan.update(schema='live4096_main_freeze_v1',stage='main',phase='main',**proofs,limits=limits,
        qualification_freeze=c.artifact(c.QUAL_PLAN),qualification_summary=c.artifact(folder/'qualification_summary.json'),
        qualification_complete=c.artifact(folder/'complete.json'),qualification_owner_final=c.artifact(folder/'owner_final.json'),
        qualification_observed_exit=c.artifact(folder/'observed_launcher_exit.json'),required_main_free_bytes=disk,
        admission=dict(required_free_bytes=disk,measured_bytes_per_game=summary['bytes_per_game'],
            formula='ceil(1.25*measured_bytes_per_game*3600)+5GiB',quiet_machine_confirmation_required=True,
            actual_free_bytes_at_freeze=actual_free,disk_checked_at=c.now()),
        authorized_modes=['main','replay','acceptance'],main_launch_authorized=False,
        explicit_launch_authorization_required=True,frozen_at=c.now())
    # inputs from the qualification freeze are preserved; no evidence is replaced.
    plan['inputs']=unique(plan['worker_inputs']+list(c.nested_artifacts(plan)))
    c.verify(plan['inputs']);c.require('torch' not in sys.modules,'Final freeze performs no model work')
    return c.save(c.PLAN,plan)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=('prepare','freeze_qualification','freeze_final'))
    for name in ('tests','review','fixture','statistics','statistical-reuse'):parser.add_argument('--'+name)
    args=parser.parse_args()
    result=prepare() if args.mode=='prepare' else (freeze_qualification(args.tests,args.review,args.fixture,args.statistics,args.statistical_reuse)
        if args.mode=='freeze_qualification' else freeze_final(args.tests,args.review,args.fixture))
    print(c.canonical(result))


if __name__=='__main__':main()
