"""Bind the narrow read-provenance correction and original-clock saved audit."""
from pathlib import Path
import argparse, json, os, subprocess, sys, time
from tools.splendorust_live4096_resume3_20261123 import common as old

ROOT=old.ROOT
PACKAGE='tools.splendorust_live4096_final_audit_20261124'
HERE=ROOT/PACKAGE.replace('.','/')
PREP=ROOT/'outputs/splendorust_live4096_final_audit_preparation_20261124_01'
OUT=ROOT/'outputs/splendorust_live4096_final_audit_20261124_01'
ORIGINAL_SHA='ce251bc810de55ac1990fa84369606f728a058e1db6524e89707875dd2d58cf7'

def sources():
    return [old.artifact(p) for p in sorted(HERE.rglob('*.py'))]

def expected_acceptance_source():
    source=(ROOT/'tools/splendorust_live4096_resume3_20261123/acceptance.py').read_text(encoding='utf-8')
    source=source.replace('from . import ', 'from tools.splendorust_live4096_resume3_20261123 import ')
    source=source.replace('from .live import ', 'from tools.splendorust_live4096_resume3_20261123.live import ')
    source=source.replace('from .recovery_evidence_gate import ', 'from tools.splendorust_live4096_resume3_20261123.recovery_evidence_gate import ')
    before="            c.require(c.allowed_evidence(path),'Only retained evidence outside the stopped output roots')\n            c.verify([item],boundary)"
    after="            from .provenance import validate_external_obligation\n            validate_external_obligation(item,plan,boundary)"
    old.require(source.count(before)==1,'Exactly the saved failing provenance branch')
    return source.replace(before,after)

def bridge():
    old.require((HERE/'acceptance.py').read_text(encoding='utf-8')==expected_acceptance_source(),
        'All original semantic, replay, statistical and full archive checks unchanged')
    return dict(status='passed',original=old.artifact(ROOT/'tools/splendorust_live4096_resume3_20261123/acceptance.py'),
        corrected=old.artifact(HERE/'acceptance.py'),
        changes=['Explicit unchanged original helper imports','Exact frozen external-obligation provenance check'])

def unique(items):
    result={}
    for item in items:old.require(result.setdefault(item['path'],item)==item,'Consistent artifact descriptor')
    return sorted(result.values(),key=lambda x:x['path'])

def prior_evidence():
    old.require(old.sha(old.PLAN)==ORIGINAL_SHA,'Exact failed frozen benchmark')
    plan=old.read(old.PLAN)
    names=['freeze.json','main_summary.json','claim.json','failure.json','stop.json','owner_final.json',
        'observed_owner_exit.json','observed_launcher_exit.json','launcher_claim.json',
        'detached_main_launch/launch_receipt.json','acceptance/execution.json','acceptance/owner.json',
        'acceptance/worker/result.json','acceptance/worker/stderr.log','acceptance/worker/stdout.log']
    items=[old.artifact(old.OUT/name) for name in names]
    failed=old.read(old.OUT/'acceptance/worker/result.json')
    old.require(failed['status']=='failed' and failed['payload'] is None and
        'Only retained evidence outside the stopped output roots' in failed['error'],
        'Exact preserved acceptance failure; no invented passed receipt')
    owner_exit=old.read(old.OUT/'observed_owner_exit.json')
    launcher_exit=old.read(old.OUT/'observed_launcher_exit.json')
    old.require(type(owner_exit['actual_root_exit']) is int and type(launcher_exit['actual_launcher_exit']) is int and
        owner_exit['actual_root_exit']==launcher_exit['actual_launcher_exit']==1 and
        owner_exit['status']==launcher_exit['status']=='failed' and owner_exit['cleanup_errors']==[] and
        launcher_exit['actual_exit_observed'] is True and launcher_exit['exact_launcher_absent'] is True and
        owner_exit['plan']==launcher_exit['plan']==old.artifact(old.PLAN) and
        launcher_exit['observed_owner_exit']==old.artifact(old.OUT/'observed_owner_exit.json'),
        'Failed original owners actually exited with clean cleanup')
    execution=old.read(old.OUT/'acceptance/execution.json');owner=old.read(old.OUT/'acceptance/owner.json')
    expected_request=dict(mode='acceptance',summary=old.artifact(old.OUT/'main_summary.json'))
    old.require(execution['status']=='failed' and type(execution['exit_code']) is int and execution['exit_code']==1 and
        execution['cleanup_errors']==[] and type(execution['retries']) is int and execution['retries']==0 and
        execution['model_work'] is False and owner['model_work'] is False and owner['windows_job_assigned'] is True and
        execution['identity']==owner['identity']==failed['identity'] and
        execution['module']==owner['module']==failed['module']==old.PACKAGE+'.acceptance' and
        execution['request']==owner['request']==failed['request']==expected_request and
        execution['plan']==owner['plan']==old.artifact(old.PLAN) and
        execution['result']==old.artifact(old.OUT/'acceptance/worker/result.json'),
        'Exact failed independent acceptance worker, original request and actual exit')
    from tools.splendorust_collection4096_resume_20261118_v2.ownership import verify_observations
    verify_observations(execution);verify_observations(owner_exit)
    old_owner=old.read(old.OUT/'owner_final.json')
    identities=[old.read(old.OUT/n)['identity'] for n in ['claim.json','launcher_claim.json',
        'detached_main_launch/launch_receipt.json','acceptance/owner.json']]
    identities+=old_owner['observed_owned_identities']+owner_exit['observed_owned_identities']
    identities=list({(x['pid'],x['created']):x for x in identities}.values())
    for ident in identities:old.require(not old.exact_alive(ident),'Old exact process tree absent')
    summary=old.read(old.OUT/'main_summary.json')
    old.require(summary['mode']=='main' and summary['games']==2000 and summary['plan']==old.artifact(old.PLAN),
        'Exactly the completed two-thousand-game saved study')
    old.verify(plan['worker_inputs'])
    return plan,items,identities

def build_plan(output,operation,extra_inputs=()):
    plan,items,identities=prior_evidence();bridge()
    return dict(schema='live4096_final_audit_plan_v1',operation=operation,
        original_plan=old.artifact(old.PLAN),summary=old.artifact(old.OUT/'main_summary.json'),
        original_claim=old.artifact(old.OUT/'claim.json'),
        corrected_source_receipt=plan['corrected_source_receipt'],
        inputs=unique(plan['worker_inputs']+sources()+items+list(extra_inputs)),
        output_root=Path(output).relative_to(ROOT).as_posix(),local_seconds=12*3600,
        old_process_identities=identities,original_deadlines_unchanged=True,
        models=0,new_games=0,new_move_retries=0,
        outcome_label='recovered_final_verification_of_thrice_amended_benchmark',
        original_failed_attempt_preserved=True,automatic_promotion=False,
        authorization='Complete the authorized recovery and verification using saved evidence; technical read-provenance correction only',
        frozen_at=old.now())

def write(path,value):
    from .control import save
    return save(Path(path),value)

def tests(label):
    folder=PREP/('tests_'+label);folder.mkdir(parents=True,exist_ok=False)
    before=sources();start=time.monotonic()
    argv=[sys.executable,'-B','-m','pytest','-q','-p','no:cacheprovider','--import-mode=importlib',
        '--junitxml='+str(folder/'junit.xml'),str(HERE/'tests')]
    env=dict(os.environ,PYTHONPATH=str(ROOT/'src')+os.pathsep+str(ROOT),PYTHONDONTWRITEBYTECODE='1')
    with (folder/'stdout.log').open('xb') as stdout,(folder/'stderr.log').open('xb') as stderr:
        completed=subprocess.run(argv,cwd=ROOT,env=env,stdout=stdout,stderr=stderr,timeout=900)
    import xml.etree.ElementTree as ET
    suites=list(ET.parse(folder/'junit.xml').getroot().iter('testsuite'))
    counts={k:sum(int(x.attrib.get(k,0)) for x in suites) for k in ('tests','failures','errors','skipped')}
    passed=completed.returncode==0 and counts['tests']>0 and all(counts[x]==0 for x in ('failures','errors','skipped'))
    old.require(before==sources(),'Sources unchanged through tests')
    item=write(folder/'result.json',dict(status='passed' if passed else 'failed',exit_code=completed.returncode,
        counts=counts,inputs=before,elapsed_seconds=time.monotonic()-start,models=0,games=0,
        stdout=old.artifact(folder/'stdout.log'),stderr=old.artifact(folder/'stderr.log'),junit=old.artifact(folder/'junit.xml')))
    old.require(passed,'Failure preserved; no launch');return item

def freeze_main(test_path,fixture_path,review_path):
    old.require(not (OUT/'freeze.json').exists(),'Single use separate audit freeze')
    test=old.read(test_path);fixture=old.read(fixture_path);review=old.read(review_path)
    code=sources();counts=test['counts']
    old.require(test['status']=='passed' and type(test['exit_code']) is int and test['exit_code']==0 and
        type(counts['tests']) is int and counts['tests']>0 and
        all(type(counts[k]) is int and counts[k]==0 for k in ('failures','errors','skipped')) and test['inputs']==code,
        'Passed source-identical regression tests')
    old.require(fixture['status']=='passed' and fixture['inputs']==code and fixture['models']==fixture['games']==0,
        'Both actual source-identical detached cases')
    from .detached import verify_fixture
    verify_fixture(fixture)
    old.require(review['approved'] is True and review['blocking_findings']==[] and review['inputs']==code,
        'Independent exact-source review')
    plan=build_plan(OUT,'acceptance',[old.artifact(x) for x in [test_path,fixture_path,review_path]])
    old.verify(plan['inputs'])
    return write(OUT/'freeze.json',plan)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['tests','freeze-main'])
    parser.add_argument('--label');parser.add_argument('--tests');parser.add_argument('--fixture');parser.add_argument('--review')
    args=parser.parse_args()
    result=tests(args.label) if args.command=='tests' else freeze_main(args.tests,args.fixture,args.review)
    print(old.canonical(result))
