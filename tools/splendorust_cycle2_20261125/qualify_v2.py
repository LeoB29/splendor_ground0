"""Excluded actual production-supervisor fixtures; no model or game work."""
from copy import deepcopy
import hashlib
from pathlib import Path
import sys

from . import common as c, execution_v2 as e, audit_cache


def release():
    clock=c.read(c.OUT/'cycle_clock.json')
    value={k:clock[k] for k in ('unix_origin','monotonic_origin','unix_deadline','monotonic_deadline',
                               'model_unix_deadline','model_monotonic_deadline')}
    return {**value,'clock':c.artifact(c.OUT/'cycle_clock.json'),
            'boot_identity':c.artifact(c.OUT/'cycle_boot_identity.json')}


def prepare(root):
    from tools.splendorust_search512_20261101.preparation import python_dependencies
    from tools import future_training_rules_20261021 as guard
    c.require(not root.exists(),'Separate preserved actual fixture attempt')
    review=c.artifact(c.PREP/'reviews/v2_fixture_source01.json')
    sources=[c.artifact(p) for p in python_dependencies([Path(e.__file__),Path(c.__file__),
              Path(audit_cache.__file__),Path(guard.__file__),Path(__file__)])]
    previous=c.read(c.ROOT/'outputs/splendorust_live4096_resume3_20261123_01/freeze.json')
    runtime=[]
    for item in previous['worker_inputs']:
        path=Path(item['path'])
        if path.is_absolute():
            with path.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
            runtime.append(dict(path=str(path.absolute()),bytes=path.stat().st_size,sha256=digest))
    stage=dict(schema='cycle2_stage_freeze_v1',purpose='qualification',plan=c.artifact(c.PLAN),
        sources=sources,runtime_inputs=runtime,source_review=review,
        allowed_modes=[dict(component='fixture',mode=m,model=False,seconds=120.,cpus=[2]) for m in e.FIXTURES],
        cacheable_modes=['fixture_success'],models=0,new_games=0)
    return c.publish(root/'freeze.json',stage)


def rejects(call):
    try:call()
    except (ValueError,KeyError):return True
    raise AssertionError('Malformed saved evidence was accepted')


def run():
    root=c.PREP/'execution_v2_01';stage=prepare(root);results=[]
    for mode,expected in zip(e.FIXTURES,(0,1,7),strict=True):
        result=e.run_stage(root/mode,plan_item=c.artifact(c.PLAN),stage_item=stage,release=release(),
            component='fixture',mode=mode,inputs={},model=False,seconds=120.,cpus=[2])
        observed=e.read_bound(result['execution'])
        c.require(observed['actual_exit_code']==expected,'Expected actual exit code')
        c.require(observed['all_owned_absent'] and observed['cleanup_errors']==[],'Complete exact fixture cleanup')
        c.require((result['status']=='passed')==(expected==0),'Nonzero/failed result must reject')
        results.append(result)
    good=e.read_bound(results[0]['execution']);negative=[]
    for field,changed in [('observed_command',['wrong']),('unix_end',release()['unix_deadline']+1),
                          ('monotonic_end',release()['monotonic_deadline']+1)]:
        bad=deepcopy(good);bad[field]=changed
        c.require(rejects(lambda:e.validate_exit(bad)),'Forged actual receipt rejected')
        negative.append(field)
    bad=deepcopy(good);bad['custody']['job_accounting']['total']+=1
    c.require(rejects(lambda:e.validate_exit(bad)),'Incomplete native accounting rejects');negative.append('job_accounting')
    # Mutations are new test artifacts; the original positive receipt remains intact.
    outer=e.read_bound(good['result']);outer['corrected_runtime_sources']={}
    bad=deepcopy(good);bad['result']=c.publish(root/'wrong_runtime_result.json',outer)
    c.require(rejects(lambda:e.validate_exit(bad)),'Wrong actual corrected startup proof rejects');negative.append('runtime_sources')
    closure=dict(artifacts=[c.artifact(c.PLAN)],path_sets=[],absences=[])
    spec=audit_cache.make_spec(c.artifact(c.PLAN),stage,'fixture','fixture_success',{},closure)
    spec_item=c.publish(root/'semantic_scope.json',spec)
    cached=e.run_stage(root/'semantic_fixture',plan_item=c.artifact(c.PLAN),stage_item=stage,release=release(),
        component='fixture',mode='fixture_success',inputs={},model=False,seconds=120.,cpus=[2],semantic_spec=spec_item)
    c.require(cached['status']=='passed','Actual semantic fixture passed')
    committed=audit_cache.commit(spec_item,cached['execution'],sequence=0,trusted_previous=None)
    reused=audit_cache.reuse(spec,committed)
    for failed in results[1:]:
        c.require(rejects(lambda:e.validate_exit(e.read_bound(failed['execution']))),'Every failed execution rejects')
    return c.publish(root/'qualification.json',dict(status='passed',stage=stage,cases=results,negative_checks=negative,
        semantic_execution=cached['execution'],commit=committed,reuse=reused,models=0,new_games=0,
        expected_exit_codes=[0,1,7],expected_failures_preserved=True,all_owned_absent=True))


if __name__=='__main__':print(c.canonical(run()))
