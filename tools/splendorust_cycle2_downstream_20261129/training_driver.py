"""Bounded collection driver; completed phases advance only after owned exits."""
import argparse
from pathlib import Path
import time
import traceback

from tools.splendorust_cycle2_20261125 import common as c
from . import training_execution as execution, training_launcher as launch


def inner(result):
    c.require(result['status']=='passed','Owned phase failed; preserve it and stop')
    outer=execution.validate_exit(execution.read_bound(result['execution']))
    c.require(type(outer['payload']) is dict and set(outer['payload'])=={'result'},'Exact component result projection')
    return execution.read_bound(outer['payload']['result']),outer['payload']['result']


class Driver:
    def __init__(self,item):
        self.item=item;self.request=launch.request(item)
        self.root=c.ROOT/self.request['root'];self.stage=execution.read_bound(self.request['stage'])
        self.plan=execution.effective_plan(self.stage,c.read(c.PLAN))
        from tools import future_training_rules_20261021 as guard
        self.runtime_sources=guard.verify_runtime_sources()
        self.release=self.request['release'];self.executions=[]
        c.require(self.request['resume_from'] is None, 'One fixed training pass')
        c.publish(self.root/'original_release.json',self.release)
        phase_clock=execution.read_bound(self.request['stage_clock'])
        self.boundary=execution.Boundary(self.plan,self.release,
            {k:phase_clock[k] for k in ('unix_start','monotonic_start','seconds')})

    def run(self,label,component,mode,inputs,*,semantic_spec=None):
        choices=[x for x in self.stage['allowed_modes'] if x['component']==component and x['mode']==mode]
        c.require(len(choices)==1,'One frozen execution contract per mode')
        mode_spec=choices[0]
        result=execution.run_stage(self.root/'phases'/label,plan_item=self.request['plan'],
            stage_item=self.request['stage'],release=self.release,inputs=inputs,
            callback=self.boundary,semantic_spec=semantic_spec,**mode_spec)
        self.executions.append(result['execution'])
        return result

    def train_all(self):
        """Exact fixed training order; no metric-based selection or refitting."""
        inputs=self.request['inputs']
        qualification=execution.validate_exit(execution.read_bound(inputs['training_qualification_exit']))
        q_request=execution.read_bound(qualification['request'])
        c.require(q_request['component']=='training' and q_request['mode']=='qualification',
                  'Actual owned numerical and loader qualification before fitting')
        q_inner=execution.read_bound(qualification['payload']['result'])
        c.require(q_inner['status']=='passed','Successful actual training qualification')
        source={k:inputs[k] for k in ('collection_acceptance','collection_acceptance_exit')}
        built=self.run('training_cache','training','cache_train',source);_,cache_manifest=inner(built)
        audited=self.run('training_cache_audit','training','audit_train',dict(cache_manifest=cache_manifest))
        _,training_cache=inner(audited)
        records=[]
        for suffix in ('r0','r1'):
            fit=self.run('fit_'+suffix,'training','fit_'+suffix,dict(cache_acceptance=training_cache));_,fit_item=inner(fit)
            audit=self.run('fit_audit_'+suffix,'training','fit_audit_'+suffix,
                dict(cache_acceptance=training_cache,fit_result=fit_item));_,audit_item=inner(audit)
            records.append(dict(fit_id='cycle2_'+suffix,fit_result=fit_item,fit_audit=audit_item,
                                fit_exit=fit['execution'],audit_exit=audit['execution']))
        committed=self.run('commit_both_models','training','commit',dict(records=records));_,commitment=inner(committed)
        assessment=self.run('assessment_cache','training','cache_assessment',{**source,'commitment':commitment})
        _,assessment_manifest=inner(assessment)
        assessment_audit=self.run('assessment_cache_audit','training','audit_assessment',
            dict(cache_manifest=assessment_manifest,commitment=commitment));_,assessment_cache=inner(assessment_audit)
        evaluation_inputs=dict(training_cache=training_cache,assessment_cache=assessment_cache,commitment=commitment)
        evaluation=self.run('offline_evaluation','training','offline',evaluation_inputs);_,evaluation_result=inner(evaluation)
        evaluated=self.run('offline_saved_audit','training','offline_audit',{**evaluation_inputs,'offline_result':evaluation_result})
        _,final_report=inner(evaluated)
        return dict(status='passed',commitment=commitment,training_cache=training_cache,assessment_cache=assessment_cache,
                    offline=evaluation_result,offline_audit=final_report,offline_audit_exit=evaluated['execution'],
                    models_fixed=2,checkpoint_selection=False,best_seed_selection=False,automatic_promotion=False)

def run(item):
    value=launch.request(item);root=c.ROOT/value['root']
    launch.release_wait(root/'driver_release.json',item,'driver')
    error=None;payload=None;driver=None
    try:
        driver=Driver(item);payload=driver.train_all()
        c.require(payload['status'] in ('passed','paused'),'Explicit final driver disposition')
    except BaseException:error=traceback.format_exc()
    result=dict(status='failed' if error else payload['status'],identity=execution.identity(),request=item,
                payload=payload,error=error,executions=[] if driver is None else driver.executions)
    c.publish(root/'driver_result.json',result)
    return 1 if error else 0


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--request',required=True);parser.add_argument('--sha256',required=True)
    args=parser.parse_args();item=c.artifact(Path(args.request).absolute())
    c.require(item['sha256']==args.sha256,'Exact source-bound driver request')
    raise SystemExit(run(item))
