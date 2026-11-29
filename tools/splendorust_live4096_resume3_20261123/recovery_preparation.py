"""Prepare, qualify and separately freeze the authorized amended recovery.

No command here runs a scientific move. Original plans and evidence stay
immutable. Qualification may overlap the read-only original-service audit;
main freeze and admission cannot proceed without that audit passing.
"""
from copy import deepcopy
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from . import common as c,continuity
from .preparation import unique,source_inputs


def source_inventory():
    return unique(source_inputs()+[c.artifact(c.RECOVERY_PROTOCOL),c.artifact(c.PREP/'launch_observer.py')]+[c.artifact(p) for p in sorted((c.ROOT/'tools/splendorust_live4096_pause_resume_20261122').glob('*.py'))])


def scientific_bridge():
    from . import schedule
    from tools.splendorust_live4096_20261120_v2 import schedule as old_schedule
    old=c.ROOT/'tools/splendorust_live4096_20261120_v2'
    new=c.ROOT/c.PACKAGE.replace('.','/')
    names=['checkpoint.py','sequential.py','statistical_qualification.py','live/adapters.py',
           'live/service.py','live/transport.py','live/ownership.py','live/qualification.py',
           'live/compression.py','live/shared_records.py']
    bridge=[]
    for name in names:
        before=(old/name).read_text(encoding='utf-8')
        after=(new/name).read_text(encoding='utf-8')
        c.require(after==before.replace('tools.splendorust_live4096_20261120_v2',c.PACKAGE),
                  'Scientific/runtime module changed beyond separate package name: '+name)
        bridge.append(dict(module=name,original=c.artifact(old/name),recovery=c.artifact(new/name),
                           permitted_difference='separate import package name only'))
    c.require(schedule.DOMAIN==old_schedule.DOMAIN,'Original reserved setup domain retained')
    for stage in ('operational','main'):
        c.require(schedule.stage_specs(stage)==old_schedule.stage_specs(stage),'Original complete schedule identical')
    old_test=c.FIRST_PREP/'tests/final04/result.json'
    c.verify([c.artifact(old_test)])
    return dict(status='passed',modules=bridge,schedule_games_equal=3608,
                inherited_tests=c.artifact(old_test),models_run=0,games_run=0)


def evidence_bindings(*,require_services):
    files=dict(original_plan=c.ORIGINAL_OUT/'freeze.json',original_claim=c.ORIGINAL_OUT/'claim.json',
      proposal=c.PREP/'amendment_proposal.json',authorization=c.PREP/'four_new_move_authorization.json',
      user_approval=c.PREP/'user_approval.json',raw_audit=c.PREP/'boundary/boundary01.json')
    recovery={k:c.artifact(v) for k,v in files.items()}
    checks=dict(checkpoint_reuse=c.PREP/'checkpoints/import01/result.json',
      tail_audit=c.PREP/'tail_audit02/combined/result.json',
      preservation=c.PREP/'preservation_checkpoint01/result.json')
    for key,path in checks.items():
        c.require(not require_services or path.exists(),'Qualified saved evidence required: '+key)
        recovery[key]=c.artifact(path) if path.exists() else None
    executions=dict(tail_execution=c.PREP/'tail_audit02/result.json',tail_workers_exit=c.PREP/'tail_audit02/workers_exit.json')
    for key,folder in (('checkpoint',c.PREP/'checkpoints/import01_execution'),('preservation',c.PREP/'preservation_checkpoint01_execution')):
        for field,filename in (('execution','result.json'),('process','process.json'),('request','request.json')):
            executions[key+'_'+field]=folder/filename
    for key,path in executions.items():
        c.require(not require_services or path.exists(),'Saved-only actual exit evidence required: '+key)
        recovery[key]=c.artifact(path) if path.exists() else None
    recovery['inherited_audit']=recovery['checkpoint_reuse']
    for key in ('service_audit','prefix_audit','completed_audit'):
        recovery[key]=recovery['tail_audit']
    recovery.update(label='thrice_amended_recovered_benchmark',original_attempt_status='incomplete_preserved',
      all_prior_attempts_incomplete_preserved=True,prior_consumed_exceptions=8,new_authorized_exceptions=4,
      original_service_audit_required_before_main=True,pending_original_service_audit=any(recovery[k] is None for k in checks),qualification_replays=[])
    for index in range(1200,1204):
        files=list((c.ORIGINAL_OUT/'blocks/b03').glob(f'lane_*/worker/arena/games/g{index:04d}/result.json'))
        c.require(len(files)==1,'One exact previously completed qualification replay game')
        recovery['qualification_replays'].append(c.artifact(files[0]))
    return recovery


def prepare():
    from tools.future_training_rules_20261021 import verify_runtime_sources
    plan=deepcopy(c.read(c.ORIGINAL_OUT/'freeze.json'))
    plan['schema']='live4096_third_recovery_preparation_v1'
    plan['study_id']=c.STUDY
    plan['phase']='qualification'
    plan['recovery']=evidence_bindings(require_services=False)
    plan['corrected_source_receipt']=verify_runtime_sources()
    plan['recovery_protocol']=c.artifact(c.RECOVERY_PROTOCOL)
    plan['recovery_scientific_bridge']=c.save(c.PREP/'scientific_bridge.json',scientific_bridge())
    plan['worker_inputs']=unique(plan['worker_inputs']+source_inventory())
    plan['inputs']=unique(plan['inputs']+plan['worker_inputs']+list(c.nested_artifacts(plan['recovery']))+
                          [plan['recovery_protocol'],plan['recovery_scientific_bridge']])
    continuity.validate_contract(plan)
    c.verify(plan['inputs'])
    c.require('torch' not in sys.modules,'Preparation cannot load a learned model')
    return c.save(c.PREP/'prepared_recovery.json',plan)


def run_tests(label):
    """Source-bound selected inherited tests plus all new recovery regressions."""
    c.require(label.isalnum(),'Exclusive test label')
    folder=c.PREP/'execution_tests'/label
    folder.mkdir(parents=True,exist_ok=False)
    before=source_inventory()
    files=['test_third_admission.py','test_third_execution.py','test_third_live.py',
           'test_checkpoint_reuse.py','test_tail_audit.py','test_preservation_checkpoint.py',
           'test_sequential.py','test_checkpoint_networks.py','test_shared_records.py',
           'test_acceptance.py','test_report.py']
    files += [p.name for p in (c.ROOT/c.PACKAGE.replace('.','/')/'tests').glob('test_third_acceptance*.py')]
    root=c.ROOT/c.PACKAGE.replace('.','/')/'tests'
    c.require(all((root/name).exists() for name in files),'All prospective regression files exist')
    args=[sys.executable,'-B','-m','pytest','-q','--import-mode=importlib','-p','no:cacheprovider',
          '--junitxml='+str(folder/'junit.xml'),*[str(root/name) for name in files]]
    start=time.monotonic()
    env=os.environ.copy();env.update(PYTHONPATH=str(c.ROOT/'src')+os.pathsep+str(c.ROOT),PYTHONDONTWRITEBYTECODE='1')
    with (folder/'stdout.log').open('xb') as out,(folder/'stderr.log').open('xb') as err:
        proc=subprocess.run(args,cwd=c.ROOT,env=env,stdout=out,stderr=err,timeout=1800)
    import xml.etree.ElementTree as ET
    tree=ET.parse(folder/'junit.xml').getroot()
    suites=list(tree.iter('testsuite'))
    count=sum(int(s.attrib.get('tests',0)) for s in suites)
    failed=sum(int(s.attrib.get('failures',0))+int(s.attrib.get('errors',0)) for s in suites)
    skipped=sum(int(s.attrib.get('skipped',0)) for s in suites)
    skip_cases=[node for node in tree.iter('testcase') if node.find('skipped') is not None]
    allowed_skip=all(node.attrib.get('name')=='test_linked_archive_rejects' and
        'File symlink privilege unavailable' in node.find('skipped').attrib.get('message','') for node in skip_cases)
    junction_passed=any(node.attrib.get('name')=='test_real_directory_junction_rejects' and
        all(node.find(tag) is None for tag in ('skipped','failure','error')) for node in tree.iter('testcase'))
    c.require(skipped<=1 and allowed_skip and junction_passed,'Only unavailable optional file-symlink privilege may skip; actual directory-junction containment must pass')
    c.require(before==source_inventory(),'No source changed during qualification tests')
    result=dict(status='passed' if proc.returncode==0 and failed==0 and count>0 else 'failed',
      exit_code=proc.returncode,collected=count,passed=count-failed-skipped,failed=failed,skipped=skipped,
      models=0,games=0,inputs=before,files=files,optional_privilege_skip=skipped,real_junction_test_passed=junction_passed,elapsed_seconds=time.monotonic()-start,
      stdout=c.artifact(folder/'stdout.log'),stderr=c.artifact(folder/'stderr.log'),junit=c.artifact(folder/'junit.xml'))
    receipt=c.save(folder/'result.json',result)
    c.require(result['status']=='passed','Recovery regression failure preserved')
    return receipt


def freeze_qualification(tests,review,fixture):
    c.require(not c.QUAL_PLAN.exists(),'Single-use separate recovery qualification freeze')
    plan=deepcopy(c.read(c.PREP/'prepared_recovery.json'))
    code=source_inventory()
    test=c.read(tests);audit=c.read(review);probe=c.read(fixture)
    c.require(test['status']=='passed' and test['failed']==0 and test['skipped']==test['optional_privilege_skip']<=1 and test['real_junction_test_passed'] is True and test['inputs']==code,
              'Passed source-identical recovery regression suite')
    c.require(audit['approved'] is True and audit['blocking_findings']==[] and audit['inputs']==code,
              'Independent review of exact final recovery sources')
    c.require(probe['status']=='passed' and probe['models']==probe['games']==0,
              'Actual detached success and preserved negative fixture')
    from .acceptance import audit_fixture
    audit_fixture(c.artifact(fixture))
    plan.update(schema='live4096_third_recovery_qualification_freeze_v1',phase='qualification',
      tests=c.artifact(tests),independent_review=c.artifact(review),detached_fixture=c.artifact(fixture),
      frozen_at=c.now(),main_launch_authorized=False)
    plan['worker_inputs']=unique(c.read(c.ORIGINAL_OUT/'freeze.json')['worker_inputs']+code)
    plan['inputs']=unique(plan['inputs']+plan['worker_inputs']+[plan['tests'],plan['independent_review'],plan['detached_fixture']])
    continuity.validate_contract(plan);c.verify(plan['inputs'])
    return c.save(c.QUAL_PLAN,plan)


def close_qualification():
    root=c.PREP/'qualification'
    observed=c.read(root/'observed_launcher_exit.json');owner_exit=c.read(root/'observed_owner_exit.json')
    owner=c.read(root/'owner_final.json');complete=c.read(root/'complete.json')
    c.require(observed['status']=='passed' and observed['actual_launcher_exit']==0 and
              observed['exact_launcher_absent'] and owner_exit['status']=='passed' and
              owner_exit['actual_root_exit']==0 and owner_exit['cleanup_errors']==[] and owner['error'] is None,
              'Qualification actual owner and launcher exits and cleanup')
    identities=[observed['observer_identity'],observed['launcher_identity'],owner_exit['identity'],
                *owner_exit['observed_owned_identities'],*owner['observed_owned_identities']]
    for identity in identities:c.require(not c.exact_alive(identity),'Actual qualification observer and all owned identities absent')
    payload=complete['payload'];c.require(complete['status']=='passed' and payload['status']=='verified_pending_actual_root_exit',
                                       'Qualification completion needs independent acceptance')
    from .acceptance import verify_execution
    plan=c.read(c.QUAL_PLAN)
    accepted=verify_execution(payload['independent_acceptance'],plan,expected_module=c.PACKAGE+'.acceptance')
    c.require(accepted['payload']['status']=='passed','Actual independent qualification acceptance')
    result=dict(status='passed',qualification_plan=c.artifact(c.QUAL_PLAN),completion=c.artifact(root/'complete.json'),
      observed_launcher_exit=c.artifact(root/'observed_launcher_exit.json'),
      observed_owner_exit=c.artifact(root/'observed_owner_exit.json'),owner_final=c.artifact(root/'owner_final.json'),
      independent_acceptance=payload['independent_acceptance'],exact_identities_absent=identities,
      observer_actually_absent=True,main_retries_run=0,main_games_run=0,time=c.now())
    return c.save(c.PREP/'qualification_closeout.json',result)


def freeze_main():
    c.require(not c.PLAN.exists(),'Single-use amended main freeze')
    qualified=c.read(c.QUAL_PLAN);code=source_inventory()
    c.require(c.read(c.resolve(qualified['tests']))['inputs']==code,'Main sources exactly match passed qualification tests')
    close=c.read(c.PREP/'qualification_closeout.json')
    c.require(close['status']=='passed' and close['qualification_plan']==c.artifact(c.QUAL_PLAN)
              and close['observer_actually_absent'] is True,'Qualification actual observer exit and independent acceptance')
    for identity in close['exact_identities_absent']:c.require(not c.exact_alive(identity),'No qualification process remains')
    plan=deepcopy(qualified)
    plan.update(schema='live4096_thrice_amended_recovery_freeze_v1',phase='main',frozen_at=c.now(),
                main_launch_authorized=True)
    plan['recovery']=evidence_bindings(require_services=True)
    plan['recovery'].update(qualification_completion=close['completion'],
      qualification_observed_exit=close['observed_launcher_exit'],qualification_closeout=c.artifact(c.PREP/'qualification_closeout.json'))
    plan['recovery']['pending_original_service_audit']=False
    plan['qualification_freeze']=c.artifact(c.QUAL_PLAN)
    plan['inputs']=unique(plan['inputs']+list(c.nested_artifacts(plan['recovery']))+[plan['qualification_freeze']])
    continuity.validate_contract(plan)
    from .recovery_evidence_gate import verify_original_evidence
    proof=verify_original_evidence(plan)
    c.require(len(proof['original_games'])==1542,'All original completed games reusable without replacement')
    c.verify(plan['inputs'])
    return c.save(c.PLAN,plan)


def authorize_main():
    plan=c.read(c.PLAN)
    auth=dict(explicit_user_launch=True,qualified_recovery=True,plan=c.artifact(c.PLAN),
      four_move_authorization=plan['recovery']['authorization'],
      user_instruction='Inspect four interrupted moves, implement and qualify separate recovery, then resume if possible; explicit four disclosed retries approved.',
      original_deadlines_unchanged=True,qualified_only=True,time=c.now())
    continuity.launch_authorized(plan,auth,c.PLAN)
    return c.save(c.OUT/'main_launch_authorization.json',auth)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','tests','freeze-qualification','close-qualification','freeze-main','authorize-main'])
    parser.add_argument('--label');parser.add_argument('--tests');parser.add_argument('--review');parser.add_argument('--fixture')
    args=parser.parse_args()
    if args.command=='prepare':result=prepare()
    elif args.command=='tests':result=run_tests(args.label)
    elif args.command=='freeze-qualification':result=freeze_qualification(args.tests,args.review,args.fixture)
    elif args.command=='close-qualification':result=close_qualification()
    elif args.command=='freeze-main':result=freeze_main()
    else:result=authorize_main()
    print(c.canonical(result))
