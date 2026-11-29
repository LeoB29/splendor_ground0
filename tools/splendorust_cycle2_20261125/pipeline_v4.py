"""Bounded collection driver; completed phases advance only after owned exits."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import traceback

from . import common as c, execution_v4 as execution, launch_v4 as launch, audit_cache_v4 as audit_cache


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
        self.resume_state=None
        if self.request.get('resume_from') is not None:
            previous,result=launch.validate_driver_exit(self.request['resume_from'],paused=True)
            c.require(previous['operation']=='collection' and previous['stage']==self.request['stage']
                      and previous['release']==self.release,'Same qualified collection and original clocks on resume')
            self.resume_state=result['payload']
            if previous.get('resume_from') is not None:
                self.release_item=c.read(c.ROOT/previous['root']/'inherited_release.json')['release']
            else:
                self.release_item=c.artifact(c.ROOT/previous['root']/'original_release.json')
            c.publish(self.root/'inherited_release.json',dict(release=self.release_item,predecessor=self.request['resume_from']))
        else:
            if self.request['operation']=='collection_qualification' and 'qualification_prefix' in self.stage:
                prefix=execution.read_bound(self.stage['qualification_prefix'])
                c.require(execution.read_bound(prefix['release_item'])==self.release,'Exact original paused-cell release')
                self.release_item=prefix['release_item']
                c.publish(self.root/'inherited_release.json',dict(release=self.release_item,qualification_prefix=self.stage['qualification_prefix']))
            else:
                self.release_item=c.publish(self.root/'original_release.json',self.release)
        self.active_cell=None;self.pause_sent=False
        phase_clock=execution.read_bound(self.request['stage_clock'])
        self.boundary=execution.Boundary(self.plan,self.release,
            {k:phase_clock[k] for k in ('unix_start','monotonic_start','seconds')})

    def check(self):
        self.boundary()
        if (self.root/'pause_request.json').exists() and self.active_cell is not None and not self.pause_sent:
            from tools.splendorust_cycle2_collection_20261125_v3 import control
            control.pause(self.active_cell,reason='User requested clean cycle2 pause')
            self.pause_sent=True

    def run(self,label,component,mode,inputs,*,semantic_spec=None):
        choices=[x for x in self.stage['allowed_modes'] if x['component']==component and x['mode']==mode]
        c.require(len(choices)==1,'One frozen execution contract per mode')
        mode_spec=choices[0]
        result=execution.run_stage(self.root/'phases'/label,plan_item=self.request['plan'],
            stage_item=self.request['stage'],release=self.release,inputs=inputs,
            callback=self.check,semantic_spec=semantic_spec,**mode_spec)
        self.executions.append(result['execution'])
        return result

    def collect_inputs(self,root,cell,engineering=False):
        return dict(plan_item=self.stage['implementation_plan'],cell_root=str(root),
                    release_item=self.release_item,cell=cell,engineering=engineering)

    def validate_audit(self,item,result):
        from tools.splendorust_cycle2_collection_20261125_v3.owner import verified_phase
        return verified_phase(item,'audit',self.plan,expected_result=result)

    def audit(self,label,root,inputs):
        from tools.splendorust_cycle2_collection_20261125_v3 import audit as checker
        closure=checker.input_closure(root,self.plan,phase_inputs=inputs)
        inputs={**inputs,'authority_snapshot':closure['authority_snapshot']}
        spec=audit_cache.make_spec(self.request['plan'],self.request['stage'],'collection','audit',inputs,closure)
        spec_item=c.publish(self.root/'phase_scopes'/(label+'.json'),spec)
        result=self.run(label,'collection','audit',inputs,semantic_spec=spec_item)
        inner(result)
        reference=audit_cache.commit(spec_item,result['execution'],sequence=0,trusted_previous=None,boundary=self.check)
        checker.reuse_guard(root,closure['authority_snapshot'])
        reused=audit_cache.reuse(spec,reference,boundary=self.check)
        c.publish(self.root/'phase_commits'/(label+'.json'),dict(spec=spec_item,reference=reference,reuse=reused,
            audit_exit=result['execution'],authority_snapshot=closure['authority_snapshot'],cell_root=str(root)))
        return result

    def qualify_collection(self):
        from tools.splendorust_cycle2_collection_20261125_v3 import control,collector
        from tools.splendorust_future_pause_20261122.coordinator import Coordinator
        base=dict(plan_item=self.stage['implementation_plan'])
        cell=dict(cell_id='engineering',specifications=self.plan['engineering_specs'])
        root=c.ROOT/'outputs/splendorust_cycle2_collection_20261125_01/engineering_retry01/cell'
        inputs=self.collect_inputs(root,cell,True)
        if 'qualification_prefix' in self.stage:
            from . import recovery_prefix
            checks,first=recovery_prefix.validate(self.stage['qualification_prefix'],self.stage['implementation_plan'],
                                                  self.release_item,root,inputs)
            injected=True
            c.publish(self.root/'reused_qualification_prefix.json',dict(prefix=self.stage['qualification_prefix'],
                counterexamples=checks['execution'],paused_collection=first['execution'],
                reused_models_and_moves=True,retried_decisions=0,new_audit_required=True))
        else:
            checks=self.run('counterexamples','collection','qualification',base);inner(checks)
            # Pause is injected only in this excluded fixture, while actual moves run.
            with ThreadPoolExecutor(max_workers=1) as pool:
                future=pool.submit(self.run,'engineering_pause','collection','collect',inputs)
                injected=False;deadline=time.monotonic()+300
                while not future.done():
                    self.boundary()
                    if (root/'coordinator.sqlite').exists() and not injected:
                        if control.qualification_pause_ready(root):
                            control.pause(root,reason='Excluded qualification: drain admitted decisions without clock resets')
                            injected=True
                    c.require(time.monotonic()<deadline or injected,'Bounded actual active-decision pause injection')
                    time.sleep(.02)
                first=future.result()
        first_value,_=inner(first)
        c.require(injected and first_value['status']=='paused' and not first_value['all_cell_games_completed'],
                  'Actual mid-game pause must drain before game completion')
        audit_inputs={**base,'cell_root':str(root),'collect_execution':first['execution']}
        tail=self.audit('engineering_tail_audit',root,audit_inputs);_,tail_item=inner(tail)
        control.seal_epoch(root,tail_item,tail['execution'],validate_actual_exit=self.validate_audit)
        control.resume(root,handoff_id='excluded-engineering-single-use',explicit_resume=True,
                       validate_actual_exit=self.validate_audit)
        continued=self.run('engineering_continue','collection','collect',inputs)
        continued_value,_=inner(continued)
        c.require(continued_value['all_cell_games_completed'],'All four excluded natural games ended officially')
        replay_inputs={**base,'cell_root':str(root),'collect_execution':continued['execution'],'full_games':True,
                       'pause_after_replays':1}
        replay_prefix=self.run('engineering_replay_pause','collection','replay',replay_inputs)
        prefix,_=inner(replay_prefix)
        c.require(prefix['status']=='paused_selected_replays' and len(prefix['checks'])==1,
                  'Verification also pauses at its next undispatched move')
        replay_inputs.pop('pause_after_replays')
        replay_inputs['prior_replay_execution']=replay_prefix['execution']
        replays=self.run('engineering_replay_continue','collection','replay',replay_inputs);inner(replays)
        audit_inputs={**base,'cell_root':str(root),'collect_execution':continued['execution'],
                      'replay_execution':replays['execution'],'full_games':True}
        audited=self.audit('engineering_final_audit',root,audit_inputs);accepted,accepted_item=inner(audited)
        c.require(accepted['status']=='accepted_cycle2_cell' and accepted['engineering'] is True,
                  'Independent engineering acceptance')
        return dict(status='passed',counterexamples=checks['execution'],engineering_audit=audited['execution'],
                    engineering_result=accepted_item,scientific_games=0,training_updates=0,
                    actual_midmove_pause=True,original_clocks_retained=True)

    def collect_all(self):
        from tools.splendorust_cycle2_collection_20261125_v3 import control
        schedule=execution.read_bound(self.plan['schedule']);audits=[]
        base=dict(plan_item=self.stage['implementation_plan'])
        if self.resume_state is not None:
            audits=list(self.resume_state['completed_cell_audits'])
            for expected,item in zip(schedule['cells'],audits,strict=False):
                from tools.splendorust_cycle2_collection_20261125_v3.owner import verified_phase
                accepted,_=verified_phase(item,'audit',self.plan)
                c.require(accepted['status']=='accepted_cycle2_cell' and accepted['cell_id']==expected['cell_id']
                          and not accepted['engineering'],'Exact already accepted schedule prefix')
            c.require(len(audits)<len(schedule['cells']) and self.resume_state['next_cell']==schedule['cells'][len(audits)]['cell_id'],
                      'Exact next cell after accepted prefix')
            if self.resume_state.get('phase')=='play' or (self.resume_state.get('phase') is None and self.resume_state['inside_cell']):
                control.resume(Path(self.resume_state['cell_root']),handoff_id=self.item['sha256'],explicit_resume=True,
                               validate_actual_exit=self.validate_audit)
        for cell in schedule['cells'][len(audits):]:
            self.check()
            if (self.root/'pause_request.json').exists():
                return dict(status='paused',completed_cell_audits=audits,next_cell=cell['cell_id'],inside_cell=False,phase='next_cell')
            root=c.ROOT/'outputs/splendorust_cycle2_collection_20261125_01/cells'/cell['cell_id']
            inputs=self.collect_inputs(root,cell)
            resumed_replay=bool(self.resume_state and self.resume_state.get('phase')=='replay'
                                and self.resume_state['next_cell']==cell['cell_id'])
            if resumed_replay:
                played=dict(status='passed',execution=self.resume_state['collect_execution'])
                value,_=inner(played)
            else:
                self.active_cell=root;self.pause_sent=False
                played=self.run(cell['cell_id']+'_collect','collection','collect',inputs);value,_=inner(played)
            self.active_cell=None
            if not value['all_cell_games_completed']:
                tail=self.audit(cell['cell_id']+'_tail',root,
                    {**base,'cell_root':str(root),'collect_execution':played['execution']})
                _,tail_item=inner(tail)
                control.seal_epoch(root,tail_item,tail['execution'],validate_actual_exit=self.validate_audit)
                return dict(status='paused',completed_cell_audits=audits,next_cell=cell['cell_id'],inside_cell=True,phase='play',
                            tail_audit=tail['execution'],cell_root=str(root))
            pending=dict(status='paused',completed_cell_audits=audits,next_cell=cell['cell_id'],inside_cell=False,
                         phase='replay',cell_root=str(root),collect_execution=played['execution'],replay_execution=None)
            if (self.root/'pause_request.json').exists():return pending
            replay_inputs={**base,'cell_root':str(root),'collect_execution':played['execution'],
                           'pause_path':str(self.root/'pause_request.json')}
            if resumed_replay and self.resume_state.get('replay_execution') is not None:
                replay_inputs['prior_replay_execution']=self.resume_state['replay_execution']
            replayed=self.run(cell['cell_id']+'_replay','collection','replay',replay_inputs);replay_value,_=inner(replayed)
            if replay_value['status']=='paused_selected_replays':
                pending['replay_execution']=replayed['execution'];return pending
            c.require(replay_value['status']=='passed_selected_replays','Complete verification replay before audit')
            audit_inputs={**replay_inputs,'replay_execution':replayed['execution']}
            audit_inputs.pop('pause_path',None)
            audited=self.audit(cell['cell_id']+'_audit',root,audit_inputs);accepted,_=inner(audited)
            c.require(accepted['status']=='accepted_cycle2_cell' and not accepted['engineering'],'Production cell independently accepted')
            audits.append(audited['execution'])
            c.publish(self.root/'accepted_cells'/(cell['cell_id']+'.json'),dict(cell_id=cell['cell_id'],audit=audited['execution'],
                completed_games=len(audits)*16,plan=self.request['plan'],stage=self.request['stage']))
        final=self.run('collection_acceptance','collection','acceptance',{**base,'cell_executions':audits})
        accepted,result=inner(final)
        c.require(accepted['status']=='accepted_cycle2_collection','Complete independent collection acceptance')
        return dict(status='passed',acceptance=final['execution'],collection_result=result,completed_games=4352)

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

    def execute(self):
        operation=self.request['operation']
        if operation=='collection_qualification':return self.qualify_collection()
        if operation=='collection':return self.collect_all()
        if operation=='training':return self.train_all()
        if operation=='detached_fixture':
            result=self.run('owned_fixture','fixture','fixture_success',{})
            c.require(result['status']=='passed','Actual detached fixture child success')
            return dict(status='passed',models=0,new_games=0,execution=result['execution'])
        raise ValueError('Unimplemented frozen driver operation '+operation)


def run(item):
    value=launch.request(item);root=c.ROOT/value['root']
    launch.release_wait(root/'driver_release.json',item,'driver')
    error=None;payload=None;driver=None
    try:
        driver=Driver(item);payload=driver.execute()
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
