"""Bounded, saved-only qualification after the unchanged current audit exits.

This is an engineering experiment on one prospectively fixed closed replay
service. It neither reopens the scientific benchmark nor runs models or games.
"""
import argparse, importlib.util, json, os, shutil, subprocess, sys, time, traceback
from pathlib import Path
import psutil
from .content import canonical, digest, require, FreshContentEpoch
from . import checkpoints
from tools.splendorust_live4096_resume3_20261123 import common as old
from tools.splendorust_future_pause_20261122.receipts import safe_path, _not_link, _path_parts
from tools.local_player_qualification_128.clock import _WindowsJob
from tools.splendorust_collection4096_resume_20261118_v2.ownership import observe_job,ownership_proofs,verify_observations,finish_exact_process,METHOD
from tools.splendorust_collection4096_20261115.owner import wait_for_absence,child_environment

ROOT=old.ROOT
PACKAGE='tools.splendorust_phased_verification_20261124'
PREP='outputs/splendorust_phased_verification_preparation_20261124_01'
OUT='outputs/splendorust_phased_verification_20261124_01'
AUDIT='outputs/splendorust_live4096_final_audit_20261124_01'
AUDIT_SHA='9eaf26a49e776b12a5a5674b506058057161116d1d9261a96d98eb1f73ef1900'
CLOSEOUT='outputs/splendorust_live4096_final_audit_preparation_20261124_01/final_closeout_independent.py'
ORIGINAL_SHA='ce251bc810de55ac1990fa84369606f728a058e1db6524e89707875dd2d58cf7'

def write(name,value):
    _path_parts(name)
    require(name.startswith(PREP+'/') or name.startswith(OUT+'/'),'New qualification output only')
    parent=ROOT
    for part in name.split('/')[:-1]:
        parent=parent/part
        if not parent.exists():parent.mkdir()
        _not_link(parent)
    target=safe_path(ROOT,name,existing=False)
    require(not target.exists(),'Exclusive qualification artifact')
    pending=target.with_name(target.name+'.pending')
    with pending.open('xb') as stream:stream.write(canonical(value)+b'\n');stream.flush();os.fsync(stream.fileno())
    require(not target.exists(),'Qualification artifact cannot replace prior evidence')
    os.rename(pending,target)
    return old.artifact(target)

def unique(items):
    found={}
    for item in items:require(found.setdefault(item['path'],item)==item,'Consistent bound input')
    return sorted(found.values(),key=lambda x:x['path'])

def sources():
    return [old.artifact(path) for path in sorted((ROOT/PACKAGE.replace('.','/')).rglob('*.py'))]

def prepare(review):
    require(old.sha(old.PLAN)==ORIGINAL_SHA,'Exact unchanged scientific plan')
    original=old.read(old.PLAN);summary=old.read(old.OUT/'main_summary.json')
    replay=old.read(old.resolve(summary['replays'][-1]))
    require(len(replay['payload']['services'])==1,'Fixed final replay service, no post-timing selection')
    current=old.artifact(ROOT/AUDIT/'freeze.json')
    require(current['sha256']==AUDIT_SHA,'Unchanged current audit')
    claim=old.read(old.OUT/'claim.json')
    recipe=old.artifact(ROOT/PREP/'development/bridge01/transforms.json')
    audit_identities={role:old.read(ROOT/AUDIT/path)['identity'] for role,path in
        [('observer','claim.json'),('worker','worker/release.json'),('owner','owner/release.json')]}
    approved=read_bound(review)
    require(approved['status']=='passed' and approved['approved'] is True and approved['sources']==sources(),
        'Independent approval of exact final qualification sources')
    plan=dict(schema='phased_service_qualification_v1',original_plan=old.artifact(old.PLAN),
        current_audit=current,closeout_checker=old.artifact(ROOT/CLOSEOUT),independent_review=review,
        current_audit_identities=audit_identities,
        inputs=unique([*sources(),recipe,old.artifact(ROOT/CLOSEOUT),review]),
        checker_sources=unique([*original['worker_inputs'],*sources(),recipe,original['console_executable'],old.artifact(sys.executable)]),
        services=replay['payload']['services'],expected_service_proof=replay['payload']['service_audit'],
        selection='The single closed service of the already fixed final b04 mandatory serial replay',
        output_root=OUT,original_total_deadline_utc=claim['unix_origin']+original['limits']['total_seconds'],
        wait_seconds=43200,qualification_seconds=21600,overall_seconds=64800,
        limits=dict(total_deadline_utc=claim['unix_origin']+original['limits']['total_seconds'],
            local_seconds=21600,process_rss_bytes=2*1024**3,aggregate_rss_bytes=8*1024**3,
            disk_floor_bytes=5*1024**3,audit_cpus=[2]),
        sequence=['original','fast','warm','fixture_failure','fixture_exit_nonzero','warm','fast','warm','original'],
        frozen_reading_rule=dict(exact_proof_equality=True,all_counterexamples_reject=True,
            fresh_content_on_every_reuse=True,zero_semantic_calls_on_reuse=True,
            timing='Report every repetition; warm median must beat original median for a measured speed claim; cold timing is descriptive',
            full_study_speedup_claim=False),
        models=0,new_games=0,retries=0,old_frozen_files_mutated=False,
        scope='Closed-service phase implementation, source-preserving acceptance hooks and saved-only qualification; no replacement of the running audit')
    return write(OUT+'/freeze.json',plan)

def read_bound(item):
    old.verify([item]);return old.read(old.resolve(item))

def validate_plan(plan):
    require(plan['schema']=='phased_service_qualification_v1' and plan['output_root']==OUT,
        'Fixed separately owned qualification scope')
    require(plan['original_plan']['sha256']==ORIGINAL_SHA and plan['current_audit']['sha256']==AUDIT_SHA,
        'Exact scientific and current audit freezes')
    require(all(type(plan[k]) is int and plan[k]==v for k,v in
        [('wait_seconds',43200),('qualification_seconds',21600),('overall_seconds',64800),('models',0),('new_games',0),('retries',0)]),
        'Unchanged bounded saved-only engineering scope')
    require(plan['original_total_deadline_utc']==1795909601.973923,'Original absolute study deadline retained')
    require(plan['sequence']==['original','fast','warm','fixture_failure','fixture_exit_nonzero','warm','fast','warm','original'],
        'Fixed counterbalanced order and failure cases')
    require(plan['old_frozen_files_mutated'] is False,'No frozen mutation')
    from .engine import validate_limits
    validate_limits(dict(plan['limits'],root=str(ROOT)))
    return plan

def gate_state(plan):
    require(old.artifact(ROOT/AUDIT/'freeze.json')==plan['current_audit'],'Active audit freeze unchanged')
    waiting=False
    for name in ('worker/result.json','worker/observed_exit.json','owner/observed_exit.json','observer/result.json'):
        path=ROOT/AUDIT/name
        if path.exists():
            value=old.read(path)
            require(value.get('status')=='passed','Current audit stopped without acceptance: '+name)
        else:
            role={'worker/result.json':'worker','worker/observed_exit.json':'owner',
                  'owner/observed_exit.json':'observer','observer/result.json':'observer'}[name]
            require(old.exact_alive(plan['current_audit_identities'][role]),
                'Current audit supervisor disappeared before its required receipt: '+name)
            waiting=True
    return not waiting and all(not old.exact_alive(ident) for ident in plan['current_audit_identities'].values())

def close_current(plan):
    old.verify([plan['closeout_checker']])
    spec=importlib.util.spec_from_file_location('phased_current_closeout',old.resolve(plan['closeout_checker']))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    value=module.verify()
    require(value['status']=='passed' and value['approved'] is True,'Independent current audit closeout')
    return write(OUT+'/current_audit_closeout.json',value)

def run(plan_item):
    plan=validate_plan(read_bound(plan_item))
    old.verify(plan['inputs']);psutil.Process().cpu_affinity([2])
    from tools.future_training_rules_20261021 import verify_runtime_sources
    corrected=verify_runtime_sources()
    require(corrected==read_bound(plan['original_plan'])['corrected_source_receipt'],
        'Actual qualification startup retains corrected rule sources')
    start=time.time();mono=time.monotonic();claim=write(OUT+'/claim.json',dict(identity=old.identity(),plan=plan_item,
        unix_start=start,monotonic_start=mono))
    def boundary():
        require(time.time()<plan['original_total_deadline_utc'] and time.time()-start<plan['overall_seconds'] and
            time.monotonic()-mono<plan['overall_seconds'],'Original and bounded engineering clocks')
        require(not (ROOT/OUT/'stop.json').exists(),'Preserved qualification stop')
    status='failed';error=None;proof=None
    try:
        write(OUT+'/waiting_for_current_audit.json',dict(status='waiting',claim=claim,current_audit=plan['current_audit']))
        while not gate_state(plan):
            boundary();require(time.monotonic()-mono<plan['wait_seconds'],'Bounded wait for unchanged current audit')
            time.sleep(15)
        boundary();closeout=close_current(plan)
        write(OUT+'/qualification_started.json',dict(status='running',time=old.now(),current_closeout=closeout))
        proof=qualify(plan,plan_item,boundary)
        proof['current_audit_closeout']=closeout
        status='passed'
    except BaseException:error=traceback.format_exc()
    finally:
        result=write(OUT+'/result.json',dict(status=status,error=error,payload=proof,identity=old.identity(),plan=plan_item,
            unix_start=start,unix_end=time.time(),wall_seconds=time.monotonic()-mono,model_calls=0,new_games=0,retries=0))
    return result,0 if status=='passed' else 1

def make_spec(plan,parameters,closure,phase='closed_service'):
    return checkpoints.make_phase_spec(original_plan=plan['original_plan'],checker_sources=plan['checker_sources'],
        phase=phase,parameters=parameters,inputs=closure['artifacts'],path_sets=closure['path_sets'],absences=closure['absences'])

def run_tests(command,check):
    proc=job=ident=None;observed={};proofs=[];cleanup=[];error=None
    try:
        with (ROOT/OUT/'tests.stdout.log').open('xb') as out,(ROOT/OUT/'tests.stderr.log').open('xb') as err:
            proc=subprocess.Popen(command,cwd=ROOT,env=child_environment(),stdin=subprocess.DEVNULL,stdout=out,stderr=err,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            ident=dict(pid=proc.pid,created=psutil.Process(proc.pid).create_time());job=_WindowsJob(proc.pid)
            while proc.poll() is None:
                check();observe_job(job,observed);time.sleep(.5)
            require(proc.returncode==0,'All frozen regression and source bridge tests pass')
    except BaseException:error=traceback.format_exc()
    finally:
        if job is not None:
            try:observe_job(job,observed);proofs=ownership_proofs(job)
            except BaseException:cleanup.append(traceback.format_exc())
            try:job.close()
            except BaseException:cleanup.append(traceback.format_exc())
        if proc is not None:
            try:finish_exact_process(proc,ident)
            except BaseException:cleanup.append(traceback.format_exc())
        wait_for_absence(list(observed.values()),seconds=5.)
    value=dict(status='passed' if error is None and not cleanup else 'failed',error=error,cleanup_errors=cleanup,
        actual_exit_code=None if proc is None else proc.returncode,identity=ident,command=command,
        observed_owned_identities=list(observed.values()),ownership_method=METHOD,job_membership_observations=proofs,
        stdout=old.artifact(ROOT/OUT/'tests.stdout.log'),stderr=old.artifact(ROOT/OUT/'tests.stderr.log'),
        junit=old.artifact(ROOT/OUT/'tests.xml') if (ROOT/OUT/'tests.xml').exists() else None)
    try:
        require(value['status']=='passed' and all(not old.exact_alive(x) for x in observed.values()),'Frozen tests exited cleanly')
        verify_observations(value)
    except BaseException:
        value['status']='failed';value['error']=(value['error'] or '')+'\n'+traceback.format_exc()
    receipt=write(OUT+'/tests_exit.json',value)
    require(value['status']=='passed','Frozen test execution and native ownership qualified')
    return receipt

def qualify(plan,plan_item,boundary):
    # Import the new implementation only after the original audit is closed.
    from . import engine,service
    from tools.splendorust_live4096_resume3_20261123.live import shared_records
    began=time.monotonic();wall=time.time();limits=dict(plan['limits']);last_resource=-float('inf')
    limits['root']=str(ROOT)
    def check():
        nonlocal last_resource
        boundary();require(time.monotonic()-began<plan['qualification_seconds'] and
            time.time()-wall<plan['qualification_seconds'],'Bounded six-hour qualification')
        if time.monotonic()-last_resource>=5:
            last_resource=time.monotonic();process=psutil.Process();total=0
            for child in [process,*process.children(recursive=True)]:
                try:rss=child.memory_info().rss
                except psutil.NoSuchProcess:continue
                require(rss<=limits['process_rss_bytes'],'Actual qualification individual memory bound');total+=rss
            require(total<=limits['aggregate_rss_bytes'],'Actual qualification aggregate memory bound')
            require(shutil.disk_usage(ROOT/OUT).free>=limits['disk_floor_bytes'],'Actual qualification disk floor')
    test_command=[sys.executable,'-B','-m','pytest','-q','--import-mode=importlib',
        str(ROOT/PACKAGE.replace('.','/')/'tests'),
        '--junitxml='+str(ROOT/OUT/'tests.xml')]
    tests=run_tests(test_command,check)
    scientific=read_bound(plan['original_plan']);closure=service.service_artifacts(plan['services'],scientific)
    spec=make_spec(plan,dict(receipts=plan['services'],codec=shared_records.codec_parameters(),python=old.artifact(sys.executable)),closure)
    write(OUT+'/service_phase_spec.json',spec)
    expected=read_bound(plan['expected_service_proof'])
    rows=[];reference=None;sequence=0;previous=None
    # Each successful cold phase commits independently; a later failed phase
    # cannot erase it. Warm calls select the previously authorized exact tip.
    for index,operation in enumerate(plan['sequence']):
        check();attempt=OUT+f'/measurements/{index:02d}_{operation}'
        start=time.monotonic()
        if operation=='warm':
            require(reference is not None,'Warm reuse requires a parent-authorized passed commit')
            externals=[x for x in unique([spec['original_plan'],*spec['checker_sources'],*spec['inputs']]) if Path(x['path']).is_absolute()]
            epoch=FreshContentEpoch(ROOT,boundary=check,external_inputs=externals)
            result=engine.reuse_phase(reference,spec,epoch=epoch,boundary=check)
            content=epoch.finish();require(result['proof']==expected and result['semantic_calls']==0,
                'Reused proof exact original reference without semantic recomputation')
            row=dict(operation=operation,wall_seconds=time.monotonic()-start,proof_sha256=digest(result['proof']),
                content=content,semantic_verifier_calls=0,reference=reference)
            write(attempt+'/result.json',row)
        else:
            result=engine.run_phase(spec,attempt,limits,operation=operation,boundary=check)
            if operation.startswith('fixture_'):
                require(result['execution']['status']=='failed' and result.get('reference') is None,
                    'Intentional failures preserved and cannot authorize reuse')
                require(type(result['result']) is dict,'Negative fixture must actually execute the intended worker')
                execution=result['execution'];saved=read_bound(result['result'])
                require(execution['cleanup_errors']==[] and
                    all(not old.exact_alive(i) for i in execution['observed_owned_identities']),
                    'Negative fixture clean native cleanup and exact absence')
                verify_observations(execution)
                if operation=='fixture_failure':
                    require(execution['actual_exit_code']==1 and saved['status']=='failed' and
                        'Intentional preserved semantic phase fixture failure' in saved['error'],
                        'Only the intended semantic failure exercises this case')
                else:
                    require(execution['actual_exit_code']==7 and saved['status']=='passed' and saved['error'] is None,
                        'Passed result followed by actual nonzero exit must remain failed')
                row=dict(operation=operation,wall_seconds=time.monotonic()-start,status='expected_failure_preserved',
                    execution=result['execution_artifact'])
            else:
                require(result['execution']['status']=='passed' and result['proof']==expected,
                    'Original and optimized service proofs must match exactly')
                row=dict(operation=operation,wall_seconds=time.monotonic()-start,proof_sha256=digest(result['proof']),
                    execution=result['execution_artifact'],metrics=result['metrics'],semantic_verifier_calls=1)
                if operation=='fast':
                    externals=[x for x in unique([spec['original_plan'],*spec['checker_sources'],*spec['inputs']]) if Path(x['path']).is_absolute()]
                    epoch=FreshContentEpoch(ROOT,boundary=check,external_inputs=externals)
                    reference=checkpoints.publish_completion(ROOT,attempt,spec,result['candidate'],result['execution_artifact'],
                        epoch=epoch,sequence=sequence,trusted_previous=previous)
                    epoch.finish();previous=reference['commit'];sequence+=1
                    write(attempt+'/coordinator_authority.json',dict(reference=reference,plan=plan_item))
                    row['reference']=reference
                    row['wall_seconds']=time.monotonic()-start
        rows.append(row)
    old.verify(plan['inputs']);check()
    import statistics
    medians={kind:statistics.median(x['wall_seconds'] for x in rows if x['operation']==kind) for kind in ('original','fast','warm')}
    result=dict(status='passed',scope='One fixed closed replay service; not a full-study speed estimate',
        tests=tests,measurements=rows,median_wall_seconds=medians,
        warm_measured_faster=medians['warm']<medians['original'],cold_measured_faster=medians['fast']<medians['original'],
        exact_proof_equality=True,source_bridge_all_checks_retained=True,
        prior_checkpoint_survives_later_failure=True,fresh_content_on_every_reuse=True,
        final_full_archive_and_fresh_absence_checks_still_required=True,
        original_reference='EF8A',automatic_promotion=False,model_calls=0,new_games=0,retries=0)
    write(OUT+'/qualification.json',result)
    try:
        make_chart(result)
    except BaseException:
        write(OUT+'/chart_failure.json',dict(status='failed_optional_chart',error=traceback.format_exc()))
    return result

def make_chart(result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    kinds=['original','fast','warm'];labels=['Original checker','New checker\n(first check)','Reused checkpoint\n(fresh file checks)']
    values=[result['median_wall_seconds'][k] for k in kinds]
    fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
    bars=ax.bar(labels,values,color=['#778598','#3178b5','#239c79'],width=.58)
    for index,(bar,value,kind) in enumerate(zip(bars,values,kinds)):
        ax.text(bar.get_x()+bar.get_width()/2,value,f'{value:.1f}s',ha='center',va='bottom',fontsize=12)
        samples=[row['wall_seconds'] for row in result['measurements'] if row['operation']==kind]
        ax.scatter([index]*len(samples),samples,color='#182838',s=25,zorder=4)
    ax.set_ylabel('Elapsed seconds (lower is faster)')
    ax.set_title('Saved-service verification: identical accepted proof',loc='left',fontweight='bold')
    ax.set_ylim(0,max(values)*1.2);ax.spines[['top','right']].set_visible(False)
    fig.text(.5,.01,'One fixed replay service • bars: medians; dots: every repetition • not a full-study speed estimate',ha='center',fontsize=9)
    fig.savefig(ROOT/OUT/'verification_timing.png',dpi=160);plt.close(fig)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--plan',required=True);parser.add_argument('--sha256',required=True)
    args=parser.parse_args();path=Path(args.plan).absolute()
    require(path==ROOT/OUT/'freeze.json' and old.sha(path)==args.sha256,'Exact separately frozen qualification entry point')
    from .launch import release_wait
    release_wait(ROOT/OUT/'qualification_release.json',old.artifact(path),'qualification')
    _,code=run(old.artifact(path));raise SystemExit(code)

if __name__=='__main__':main()
