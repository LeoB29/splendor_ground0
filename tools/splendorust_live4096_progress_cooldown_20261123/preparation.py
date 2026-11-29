"""Separately bound supervision overlay; all model/game/acceptance code stays frozen."""
from copy import deepcopy
from pathlib import Path
import argparse,os,subprocess,sys,time
from tools.splendorust_live4096_resume3_20261123 import common as c, recovery_preparation as prior,continuity
from tools.splendorust_live4096_resume3_20261123.preparation import unique
PACKAGE='tools.splendorust_live4096_progress_cooldown_20261123'
HERE=c.ROOT/PACKAGE.replace('.','/')
OUT=c.PREP/'progress_overlay01'

def source_inventory():
    return [c.artifact(p) for p in sorted(HERE.rglob('*.py'))]

def overlay_identity():
    return dict(schema='live4096_durable_progress_completion_cooldown_v1',runtime=PACKAGE+'.runtime',
        owner=PACKAGE+'.owner',launcher=PACKAGE+'.launcher',observer=PACKAGE+'.observer',
        sources=source_inventory(),scientific_worker_roles_package=c.PACKAGE,
        resource_interval_seconds=5,progress_completion_cooldown_seconds=5,
        clocks_owners_failstop_checked_each_call=True,durable_status_unchanged=True,
        qualified_model_and_game_sources_unchanged=True)

def validate_overlay(plan):
    c.require(plan['runtime_overlay']==overlay_identity(),'Exact separately frozen selected runtime overlay')
    c.verify(plan['runtime_overlay']['sources'])
    bound={x['path']:x for x in plan['worker_inputs']}
    c.require(all(bound.get(x['path'])==x for x in source_inventory()),'Every overlay source bound as a worker input')
    return True

def run_tests(label):
    folder=OUT/('tests_'+label);folder.mkdir(parents=True,exist_ok=False);before=source_inventory();start=time.monotonic()
    args=[sys.executable,'-B','-m','pytest','-q','-p','no:cacheprovider','--import-mode=importlib',
        '--junitxml='+str(folder/'junit.xml'),str(HERE/'tests')]
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(c.ROOT/'src')+os.pathsep+str(c.ROOT))
    with (folder/'stdout.log').open('xb') as out,(folder/'stderr.log').open('xb') as err:
        proc=subprocess.run(args,cwd=c.ROOT,env=env,stdout=out,stderr=err,timeout=600)
    import xml.etree.ElementTree as ET
    suites=list(ET.parse(folder/'junit.xml').getroot().iter('testsuite'))
    counts={k:sum(int(s.attrib.get(k,0)) for s in suites) for k in ('tests','failures','errors','skipped')}
    c.require(before==source_inventory(),'Overlay source unchanged during focused tests')
    status='passed' if proc.returncode==0 and counts['tests']>0 and counts['failures']==counts['errors']==counts['skipped']==0 else 'failed'
    result=c.save(folder/'result.json',dict(status=status,exit_code=proc.returncode,counts=counts,inputs=before,
        elapsed_seconds=time.monotonic()-start,models=0,games=0,stdout=c.artifact(folder/'stdout.log'),
        stderr=c.artifact(folder/'stderr.log'),junit=c.artifact(folder/'junit.xml')))
    c.require(status=='passed','Overlay test failure preserved');return result

def verify_fixture(item):
    from tools.splendorust_live4096_resume3_20261123.acceptance import audit_fixture
    c.verify([item]);result=c.read(c.resolve(item));audit_fixture(item)
    c.require(result['inputs']==source_inventory(),'Actual fixture uses exact final overlay sources')
    old_mapping=c.read(c.PREP/'qualification/claim.json')['clock_mapping']
    for case in result['cases']:
        execution=c.read(c.resolve(case['execution']))
        fixture_plan_path=c.resolve(execution['plan']);c.verify([execution['plan']])
        validate_overlay(c.read(fixture_plan_path))
        expected=[sys.executable,'-B','-u','-m',PACKAGE+'.runtime','--module',c.PACKAGE+'.fixture',
            '--output',str(c.resolve(execution['result']).parent),'--plan',str(fixture_plan_path),
            '--plan-sha256',execution['plan']['sha256']]
        c.require(execution['runtime_entrypoint']==PACKAGE+'.runtime' and execution['command']==execution['observed_command']==expected,
            'Actual detached worker selected the corrected runtime')
        owner=c.read(c.resolve(execution['result']).parent.parent/'owner.json')
        c.require(owner['runtime_entrypoint']==PACKAGE+'.runtime' and owner['command']==execution['command'] and
            owner['clock_mapping']==old_mapping,'Actual overlay fixture keeps original qualification clock')
    return True

def freeze_main(tests,fixture,review):
    c.require(not c.PLAN.exists(),'Main is a separate single-use freeze')
    plan=deepcopy(c.read(c.QUAL_PLAN));code=source_inventory()
    c.require(c.read(c.resolve(plan['tests']))['inputs']==prior.source_inventory(),'All475 qualified source inputs unchanged')
    close=c.read(c.PREP/'qualification_closeout.json')
    c.require(close['status']=='passed' and close['qualification_plan']==c.artifact(c.QUAL_PLAN) and close['observer_actually_absent'] is True,'Original actual-model qualification fully closed')
    for identity in close['exact_identities_absent']:c.require(not c.exact_alive(identity),'Original qualification tree absent')
    test=c.read(tests);approval=c.read(review);fixture_item=c.artifact(fixture)
    counts=test['counts']
    c.require(test['status']=='passed' and test['inputs']==code and type(test['exit_code']) is int and test['exit_code']==0
        and type(counts['tests']) is int and counts['tests']>0
        and all(type(counts[k]) is int and counts[k]==0 for k in ('failures','errors','skipped')),
        'Exact source-bound overlay tests')
    c.require(approval['approved'] is True and approval['blocking_findings']==[] and approval['inputs']==code,'Independent exact overlay review')
    verify_fixture(fixture_item)
    plan.update(schema='live4096_third_recovery_progress_overlay_main_v1',phase='main',frozen_at=c.now(),main_launch_authorized=True,
        runtime_overlay=overlay_identity(),runtime_overlay_tests=c.artifact(tests),runtime_overlay_fixture=fixture_item,runtime_overlay_review=c.artifact(review))
    plan['recovery']=prior.evidence_bindings(require_services=True)
    plan['recovery'].update(qualification_completion=close['completion'],qualification_observed_exit=close['observed_launcher_exit'],
        qualification_closeout=c.artifact(c.PREP/'qualification_closeout.json'),pending_original_service_audit=False)
    plan['qualification_freeze']=c.artifact(c.QUAL_PLAN)
    plan['worker_inputs']=unique(plan['worker_inputs']+code)
    plan['inputs']=unique(plan['inputs']+code+list(c.nested_artifacts(plan['recovery']))+
        [plan['qualification_freeze'],plan['runtime_overlay_tests'],fixture_item,plan['runtime_overlay_review']])
    prior.scientific_bridge();continuity.validate_contract(plan);validate_overlay(plan)
    from tools.splendorust_live4096_resume3_20261123.recovery_evidence_gate import verify_original_evidence
    proof=verify_original_evidence(plan)
    c.require(len(proof['original_games'])==1542,'Every old game preserved')
    tokens=c.OUT/'retry_tokens'
    c.require(not tokens.exists() or not any(tokens.iterdir()),'No main retry consumed during correction qualification')
    c.verify(plan['inputs']);return c.save(c.PLAN,plan)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['tests','freeze-main']);p.add_argument('--label');p.add_argument('--tests');p.add_argument('--fixture');p.add_argument('--review');a=p.parse_args()
    result=run_tests(a.label) if a.command=='tests' else freeze_main(a.tests,a.fixture,a.review)
    print(c.canonical(result))
