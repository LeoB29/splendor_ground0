"""Bounded collection driver; completed phases advance only after owned exits (c201 rerun recovery).

Copy of pipeline_recovery_20261129: c000-c200 are the authenticated accepted prefix, c201 is rerun
into its amended folder and compared on every original ply of all 16 games before any successor cell.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import traceback

from . import common as c, execution_v4 as execution, launch_recovery_c201 as launch, audit_cache_v4 as audit_cache


def inner(result):
    c.require(result['status']=='passed','Owned phase failed; preserve it and stop')
    outer=execution.validate_exit(execution.read_bound(result['execution']))
    c.require(type(outer['payload']) is dict and set(outer['payload'])=={'result'},'Exact component result projection')
    return execution.read_bound(outer['payload']['result']),outer['payload']['result']


class Driver:
    def __init__(self,item):
        self.item=item;self.request=launch.request(item)
        from . import reproduction_c201 as recovery
        self.root=c.ROOT/self.request['root']
        stage=execution.read_bound(self.request['stage'])
        self.science_stage=stage['original_scientific_stage']
        self.stage=execution.read_bound(self.science_stage)
        self.plan=execution.effective_plan(self.stage,c.read(c.PLAN))
        from tools import future_training_rules_20261021 as guard
        self.runtime_sources=guard.verify_runtime_sources()
        self.release=self.request['release'];self.executions=[]
        self.record=execution.read_bound(stage['recovery_contract'])
        self.prior,self.original=recovery.validate_origin(self.record)
        c.require(self.science_stage==self.original['stage'],'Original scientific stage')
        self.release_item=c.artifact(recovery.ORIGINAL_DRIVER/'original_release.json')
        c.require(execution.read_bound(self.release_item)==self.release,'Original collection release')
        c.publish(self.root/'inherited_release.json',dict(release=self.release_item,predecessor=self.record['prior_failed_exit']))
        self.resume_state=None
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
            stage_item=self.science_stage,release=self.release,inputs=inputs,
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
        spec=audit_cache.make_spec(self.request['plan'],self.science_stage,'collection','audit',inputs,closure)
        spec_item=c.publish(self.root/'phase_scopes'/(label+'.json'),spec)
        result=self.run(label,'collection','audit',inputs,semantic_spec=spec_item)
        inner(result)
        reference=audit_cache.commit(spec_item,result['execution'],sequence=0,trusted_previous=None,boundary=self.check)
        checker.reuse_guard(root,closure['authority_snapshot'])
        reused=audit_cache.reuse(spec,reference,boundary=self.check)
        c.publish(self.root/'phase_commits'/(label+'.json'),dict(spec=spec_item,reference=reference,reuse=reused,
            audit_exit=result['execution'],authority_snapshot=closure['authority_snapshot'],cell_root=str(root)))
        return result

    def collect_all(self):
        from . import reproduction_c201 as recovery
        from tools.splendorust_cycle2_collection_20261125_v3 import control
        schedule=execution.read_bound(self.plan['schedule'])
        audits=recovery.accepted_prefix(self.record,self.prior,self.original)
        base=dict(plan_item=self.stage['implementation_plan'])
        c.require(len(schedule['cells'])==272 and len(audits)==201 and schedule['cells'][201]['cell_id']=='c201',
                  'Fixed original schedule and accepted prefix')
        equality=None
        for cell in schedule['cells'][len(audits):]:
            self.check()
            if (self.root/'pause_request.json').exists():
                return dict(status='paused',completed_cell_audits=audits,next_cell=cell['cell_id'],inside_cell=False,phase='next_cell')
            root=recovery.COPY if cell['cell_id']=='c201' else recovery.DATA/'cells'/cell['cell_id']
            c.require(not root.exists(),'Once-only new recovery cell')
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
            if cell['cell_id']=='c201':
                equality=c.publish(self.root/'c201_rerun_comparison.json',recovery.compare_batch(root,self.check))
            c.require(equality is not None, 'Exact complete c201 comparison before any successor cell')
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
        c.verify(equality);c.verify(self.record['c157_rerun_comparison']);c.verify(self.record['c137_exact_reproduction'])
        final=self.run('collection_acceptance','collection','acceptance',{**base,'cell_executions':audits})
        accepted,result=inner(final)
        c.require(accepted['status']=='accepted_cycle2_collection','Complete independent collection acceptance')
        return dict(status='passed',acceptance=final['execution'],collection_result=result,completed_games=4352,
                    c137_exact_reproduction=self.record['c137_exact_reproduction'],
                    c157_rerun_comparison=self.record['c157_rerun_comparison'],c201_rerun_comparison=equality)

    def execute(self):
        c.require(self.request['operation']=='collection','Amended collection only')
        return self.collect_all()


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
