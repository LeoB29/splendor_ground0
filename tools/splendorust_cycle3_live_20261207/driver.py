"""Bounded authorized live progression; launch/outer-handle authority stays separate.

The native launcher must authenticate a paused driver's actual exit before
supplying resume_state. All nested receipts are independently revalidated here.
There is no automatic restart of a failed stage, move, game, or replay.
"""
from copy import deepcopy
from pathlib import Path
import uuid
from . import common as c,execution,owner,control,audit,closure,cache,schedule,route


class Driver:
    def __init__(self,*,folder,plan_item,stage_item,release_item,boundary,runtime_sources,
                 resume_execution=None,validate_driver_exit=None,qualification_only=False):
        self.folder=c.safe_path(folder,output=True);self.folder.mkdir(parents=True,exist_ok=False)
        self.plan_item,self.stage_item,self.release_item=plan_item,stage_item,release_item
        self.stage=execution.validate_stage(stage_item,plan_item)
        self.plan=execution.effective_plan(self.stage,c.read_bound(plan_item));c.validate_plan(self.plan,qualification=qualification_only)
        c.require(type(qualification_only) is bool and qualification_only==self.plan['qualification_only'],'Explicit excluded clone operation or actual endpoint operation')
        self.qualification_only=qualification_only
        self.release=c.read_bound(release_item);self.boundary=boundary
        c.require(runtime_sources==self.plan['corrected_source_receipt'],'Owning live driver corrected startup exactly once')
        self.state=dict(executions=[],qualification=None,qualification_audit=None,operational=None,blocks=[],looks=[],active=None,commits=[],
            operational_pause_injected=False,replay_pause_injected=False)
        self.prior_executions=[];self.current_cell=None;self.pause_sent=False
        if resume_execution is not None:
            c.require(callable(validate_driver_exit),'Actual qualified outer exit validator required for any driver resume')
            previous=validate_driver_exit(resume_execution)
            c.require(previous['status']=='paused' and previous['plan_item']==plan_item and previous['stage_item']==stage_item and
                previous['release_item']==release_item and previous['original_deadlines']==self.release and
                previous['qualification_only'] is qualification_only,
                'Same frozen science, implementation and original clock after a clean pause')
            self.state=deepcopy(previous['state']);self.prior_executions=list(self.state['executions'])
            for item in self.prior_executions:execution.validate_exit(c.read_bound(item))
            if self.state['active'] is not None:
                active=self.state['active'];c.require(active['audit'] is not None,'A clean paused live cell has an accepted tail audit')
                current=c.read_bound(active['audit']);request=c.read_bound(current['request'])
                audit.reuse_guard(c.safe_path(active['root']),request['inputs']['authority_snapshot'])
            for item in self.state['commits']:
                record=c.read_bound(item);cache.reuse(c.read_bound(record['spec']),record['reference'],boundary=self.check)
            c.save(self.folder/'inherited_state.json',dict(previous_actual_exit=resume_execution,state=self.state))

    def check(self):
        self.boundary();c.boundary(self.plan,self.release,model=False)
        if (not self.qualification_only and self.current_cell is not None and self.state['active'] is not None and
            self.state['active']['cell']['stage']=='operational' and not self.state['operational_pause_injected'] and
            (self.current_cell/'ready.json').exists() and control.qualification_pause_ready(self.current_cell)):
            observed=control.pause(self.current_cell,reason='Predetermined operational qualification: drain actual admitted clocks')
            c.save(self.folder/'operational_pause_injection.json',dict(cell=str(self.current_cell),observed=observed,score_inspected=False))
            self.state['operational_pause_injected']=True
        if self.pause_requested() and self.current_cell is not None and not self.pause_sent:
            control.pause(self.current_cell,reason='User requested clean live pause');self.pause_sent=True

    def pause_requested(self):return (self.folder/'pause_request.json').exists()

    def phase(self,label,mode,inputs,*,semantic_spec=None):
        self.check();choices=[r for r in self.stage['allowed_modes'] if r['component']=='live' and r['mode']==mode]
        c.require(len(choices)==1,'One exact prospective owned contract per live mode')
        result=execution.run_stage(self.folder/'phases'/label,plan_item=self.plan_item,stage_item=self.stage_item,
            release=self.release,inputs=inputs,callback=self.check,semantic_spec=semantic_spec,**choices[0])
        self.state['executions'].append(result['execution'])
        c.require(result['status']=='passed','Failed phase preserved; no implicit retry')
        outer=execution.validate_exit(c.read_bound(result['execution']))
        c.require(set(outer['payload'])=={'result'},'Exact owned inner-result projection')
        return c.read_bound(outer['payload']['result']),result['execution'],outer['payload']['result']

    def saved_phase(self,label,mode,root,inputs):
        physical=closure.cell(root,self.plan,inputs)
        if mode=='audit':inputs={**inputs,'authority_snapshot':physical['authority_snapshot']}
        spec=cache.make_spec(self.plan_item,self.stage_item,'live',mode,inputs,physical)
        item=c.save(self.folder/'scopes'/(label+'.json'),spec)
        value,actual,result=self.phase(label,mode,inputs,semantic_spec=item)
        reference=cache.commit(item,actual,sequence=0,trusted_previous=None,boundary=self.check)
        audit.reuse_guard(root,physical['authority_snapshot'])
        reused=cache.reuse(spec,reference,boundary=self.check)
        commit=c.save(self.folder/'commits'/(label+'.json'),dict(spec=item,reference=reference,reuse=reused,actual_exit=actual))
        self.state['commits'].append(commit)
        return value,actual,result

    def audit_exit(self,item,result):return owner.verified_phase(item,'audit',self.plan,expected_result=result)

    def run_cell(self,cell):
        root=route.of_plan(self.plan)['cells']/cell['cell_id'];self.current_cell=root
        active=self.state['active']
        if active is None:
            active=dict(cell=cell,root=str(root),play=None,audit=None,replay=None);self.state['active']=active
        c.require(active['cell']==cell and active['root']==str(root),'Only exact unfinished prospective cell may continue')
        base=dict(plan_item=self.stage['implementation_plan'],cell_root=str(root))
        play_inputs=dict(base,release_item=self.release_item,cell=cell)
        while True:
            if active['play'] is None:
                epoch=0 if not (root/'coordinator.sqlite').exists() else control.collector.load(root)[3].meta_snapshot()['epoch']
                played,play_exit,_=self.phase(cell['cell_id']+f'_play_e{epoch:04d}','play',play_inputs)
                active.update(play=play_exit,audit=None,replay=None)
            else:played,_=owner.verified_phase(active['play'],'play',self.plan,cell_root=root)
            epoch=played['epoch']
            if active['audit'] is None:
                tail,actual,item=self.saved_phase(cell['cell_id']+f'_audit_e{epoch:04d}','audit',root,dict(base,play_execution=active['play']))
                control.seal_epoch(root,item,actual,validate_actual_exit=self.audit_exit);active['audit']=actual
            if self.pause_requested():return None
            if played['all_cell_games_completed'] is True:break
            actual_audit=c.read_bound(active['audit']);audit_request=c.read_bound(actual_audit['request'])
            audit.reuse_guard(root,audit_request['inputs']['authority_snapshot'])
            control.resume(root,handoff_id='automatic_'+uuid.uuid4().hex,explicit_resume=True,validate_actual_exit=self.audit_exit)
            active.update(play=None,audit=None,replay=None)
        # A current completed cell never starts another game on resume.
        inputs=dict(base,play_execution=active['play'],pause_path=str(self.folder/'pause_request.json'))
        if cell['stage']=='operational' and not self.state['replay_pause_injected']:inputs['pause_after']=1
        if active['replay'] is not None:
            prior,_=owner.verified_phase(active['replay'],'replay',self.plan,cell_root=root)
            if prior['status']=='passed_whole_game_replays':repeated=prior
            else:
                inputs['prior_replay_execution']=active['replay']
                repeated,active['replay'],_=self.phase(cell['cell_id']+f'_replay_resume_{len(self.state["executions"]):04d}','replay',inputs)
        else:repeated,active['replay'],_=self.phase(cell['cell_id']+'_replay','replay',inputs)
        if repeated['status']=='paused_whole_game_replays':
            if cell['stage']=='operational' and not self.state['replay_pause_injected']:
                c.require(repeated['next_index']==1,'Predetermined first completed replay pause')
                self.state['replay_pause_injected']=True
                if not self.pause_requested():return self.run_cell(cell)
            return None
        if self.pause_requested():return None
        if cell['stage']=='operational':
            c.require(self.state['operational_pause_injected'] and self.state['replay_pause_injected'],
                'Actual clean move and replay pause/resume qualifications passed before main')
        value,actual,_=self.saved_phase(cell['cell_id']+'_block','block',root,
            dict(base,play_execution=active['play'],audit_execution=active['audit'],replay_execution=active['replay'],
                qualification_execution=self.state['qualification'],qualification_audit_execution=self.state['qualification_audit'],
                operational_execution=self.state['operational'],prior_look_execution=self.state['looks'][-1] if self.state['looks'] else None))
        self.state['active']=None;self.current_cell=None;self.pause_sent=False
        return actual

    def snapshot(self,status,**extra):
        # Native launcher validates every nested receipt before deriving the exact
        # allowed retirement union for its own retained outer Job accounting.
        allowed=[]
        current=[x for x in self.state['executions'] if x not in self.prior_executions]
        for item in self.state['executions']:
            receipt=c.read_bound(item);execution.validate_exit(receipt)
            if item in current:allowed += receipt['expected_retirement_identities']
        unique={(x['pid'],x['created']):x for x in allowed}
        return dict(status=status,state=deepcopy(self.state),plan_item=self.plan_item,stage_item=self.stage_item,
            release_item=self.release_item,original_deadlines=self.release,expected_nested_retirements=[unique[k] for k in sorted(unique)],
            current_run_executions=current,qualification_only=self.qualification_only,**extra)

    def qualify(self):
        base=dict(plan_item=self.stage['implementation_plan'])
        if self.state['qualification'] is None:
            _,self.state['qualification'],_=self.phase('actual_endpoints','qualification',base)
        if self.state['qualification_audit'] is None:
            _,self.state['qualification_audit'],_=self.phase('actual_endpoints_audit','qualification_audit',
                dict(base,qualification_execution=self.state['qualification']))
        return self.snapshot('passed')

    def run(self):
        c.require(self.qualification_only is False,'Excluded reference clones cannot reach operational or scientific games')
        self.qualify();base=dict(plan_item=self.stage['implementation_plan'])
        if self.pause_requested():return self.snapshot('paused')
        if self.state['operational'] is None:
            cell=dict(cell_id='operational',stage='operational',specifications=schedule.operational(self.plan['schedule']))
            result=self.run_cell(cell)
            if result is None:return self.snapshot('paused')
            self.state['operational']=result
        for index in range(len(self.state['blocks']),route.of_plan(self.plan)['blocks']):
            if self.pause_requested():return self.snapshot('paused')
            cell=dict(cell_id=f'main_{index:02d}',stage='main',block=index,specifications=schedule.block(self.plan['schedule'],index))
            result=self.run_cell(cell)
            if result is None:return self.snapshot('paused')
            self.state['blocks'].append(result)
            inputs=dict(base,operational_execution=self.state['operational'],block_executions=self.state['blocks'])
            look,actual,_=self.phase('look_%04d'%((index+1)*route.of_plan(self.plan)['games_per_block']),'look',inputs)
            self.state['looks'].append(actual)
            if look['sequential']['stop'] is True:
                accepted,actual,_=self.phase('acceptance','acceptance',inputs)
                return self.snapshot('passed',acceptance_execution=actual,scientific_result=accepted)
        raise ValueError('Frozen maximum-sample look must stop; no additional game may launch')
