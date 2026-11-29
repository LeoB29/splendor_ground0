"""Independent source bridge and fail-closed main-freeze counterexamples."""
import ast
from copy import deepcopy
from pathlib import Path
import pytest
from tools.splendorust_live4096_progress_cooldown_20261123 import preparation as p


OLD='tools.splendorust_live4096_resume3_20261123'
NEW=p.PACKAGE


class AllowedOrchestrationBridge(ast.NodeTransformer):
    """Remove only explicitly reviewed entrypoint/receipt additions."""
    def visit_ImportFrom(self,node):
        if node.module==OLD or (node.module or '').startswith(OLD+'.'):
            node.module=None if node.module==OLD else node.module[len(OLD)+1:]
            node.level=1
        if node.module=='preparation' and node.level==1 and [x.name for x in node.names]==['validate_overlay']:
            return None
        return node
    def visit_Assign(self,node):
        if len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='observed_command':
            assert ast.unparse(node.value) in ('None','psutil.Process(proc.pid).cmdline()')
            return None
        return self.generic_visit(node)
    def visit_Expr(self,node):
        source=ast.unparse(node)
        if source in ("c.require(observed_command == args, 'Actual selected progress-cooldown runtime command')",'validate_overlay(plan)'):
            return None
        return self.generic_visit(node)
    def visit_Call(self,node):
        # Only these additive receipt fields are approved; all original fields remain.
        if isinstance(node.func,ast.Name) and node.func.id=='dict':
            kept=[]
            for item in node.keywords:
                if item.arg=='runtime_entrypoint':
                    assert isinstance(item.value,ast.Constant) and item.value.value==NEW+'.runtime'
                elif item.arg in ('command','observed_command'):
                    assert isinstance(item.value,ast.Name) and item.value.id in ('args','observed_command')
                else:kept.append(item)
            node.keywords=kept
        return self.generic_visit(node)
    def visit_Constant(self,node):
        if node.value in (NEW+'.runtime',NEW+'.owner',NEW+'.launcher'):
            return ast.parse("c.PACKAGE+"+repr(node.value[len(NEW):]),mode='eval').body
        return node


@pytest.mark.parametrize('name',['owner.py','launcher.py','observer.py'])
def test_exact_orchestration_source_bridge(name):
    old=ast.parse((p.c.ROOT/OLD.replace('.','/')/name).read_text(encoding='utf-8'))
    new=AllowedOrchestrationBridge().visit(ast.parse((p.HERE/name).read_text(encoding='utf-8')))
    assert ast.dump(new,include_attributes=False)==ast.dump(old,include_attributes=False)


def test_detached_native_helper_is_entrypoint_only_bridge():
    old=(p.c.PREP/'launch_observer.py').read_text(encoding='utf-8')
    new=(p.HERE/'launch_observer.py').read_text(encoding='utf-8')
    new=new.replace(NEW+'.owner',OLD+'.owner').replace(repr(NEW+'.observer'),"c.PACKAGE+'.observer'")
    assert ast.dump(ast.parse(new),include_attributes=False)==ast.dump(ast.parse(old),include_attributes=False)


@pytest.fixture
def freezer(monkeypatch,tmp_path):
    c=p.c
    paths={key:tmp_path/key for key in ('PLAN','QUAL_PLAN','PREP','OUT')}
    for key,value in paths.items():monkeypatch.setattr(c,key,value)
    def artifact(path):return dict(path=str(path),bytes=1,sha256='a'*64)
    def key(path):return str(Path(path))
    old_code=[artifact('old_source.py')];code=[artifact('new_source.py')]
    plan=dict(phase='qualification',schema='old',tests=artifact('old_tests.json'),
        inputs=old_code.copy(),worker_inputs=old_code.copy(),
        limits=dict(model_seconds=144*3600,total_seconds=192*3600),
        players=['EF8A','larger_r0','larger_r1'],original_origin=1795218401.973923)
    close=dict(status='passed',qualification_plan=artifact(c.QUAL_PLAN),observer_actually_absent=True,
        exact_identities_absent=[dict(pid=123,created=1)],completion=artifact('complete.json'),
        observed_launcher_exit=artifact('observed_launcher_exit.json'))
    test=dict(status='passed',exit_code=0,inputs=code,counts=dict(tests=38,failures=0,errors=0,skipped=0))
    review=dict(approved=True,blocking_findings=[],inputs=code)
    values={key(c.QUAL_PLAN):plan,key(c.PREP/'qualification_closeout.json'):close,
        'old_tests.json':dict(inputs=old_code),'tests.json':test,'review.json':review}
    saved=[];checked=[]
    monkeypatch.setattr(c,'artifact',artifact)
    monkeypatch.setattr(c,'resolve',lambda item:Path(item['path']))
    monkeypatch.setattr(c,'read',lambda path:deepcopy(values[key(path)]))
    monkeypatch.setattr(c,'verify',lambda *args,**kwargs:None)
    monkeypatch.setattr(c,'exact_alive',lambda ident:False)
    monkeypatch.setattr(c,'save',lambda path,value:saved.append(deepcopy(value)) or artifact(path))
    monkeypatch.setattr(p,'source_inventory',lambda:deepcopy(code))
    monkeypatch.setattr(p.prior,'source_inventory',lambda:deepcopy(old_code))
    monkeypatch.setattr(p.prior,'scientific_bridge',lambda:checked.append('science'))
    monkeypatch.setattr(p.prior,'evidence_bindings',lambda **kw:dict(kept1542=True,prefix_plies=104))
    monkeypatch.setattr(p.continuity,'validate_contract',lambda plan:checked.append('contract'))
    monkeypatch.setattr(p,'verify_fixture',lambda item:checked.append('fixture'))
    from tools.splendorust_live4096_resume3_20261123 import recovery_evidence_gate as gate
    proof=dict(original_games=[None]*1542)
    monkeypatch.setattr(gate,'verify_original_evidence',lambda plan:proof)
    return dict(run=lambda:p.freeze_main('tests.json','fixture.json','review.json'),plan=plan,
        close=close,test=test,review=review,values=values,saved=saved,checked=checked,code=code,old_code=old_code,proof=proof)


def test_main_freeze_retains_qualified_science_clocks_and_closeout(freezer):
    before=deepcopy(freezer['plan']);freezer['run']();result=freezer['saved'][0]
    assert freezer['plan']==before
    assert result['phase']=='main' and result['main_launch_authorized'] is True
    for name in ('limits','players','original_origin','tests'):
        assert result[name]==before[name]
    assert result['qualification_freeze']==p.c.artifact(p.c.QUAL_PLAN)
    assert result['recovery']['qualification_completion']==freezer['close']['completion']
    assert result['recovery']['qualification_observed_exit']==freezer['close']['observed_launcher_exit']
    assert result['recovery']['prefix_plies']==104
    assert all(x in result['worker_inputs'] for x in freezer['code']+freezer['old_code'])
    assert set(freezer['checked'])=={'science','contract','fixture'}


@pytest.mark.parametrize('field,value',[('status','failed'),('exit_code',1),('exit_code',False),
    ('inputs',[]),('counts',dict(tests=0,failures=0,errors=0,skipped=0)),
    ('counts',dict(tests=38,failures=1,errors=0,skipped=0)),
    ('counts',dict(tests=38,failures=0,errors=1,skipped=0)),
    ('counts',dict(tests=38,failures=0,errors=0,skipped=1))])
def test_bad_test_receipt_cannot_freeze(freezer,field,value):
    freezer['test'][field]=value
    with pytest.raises(ValueError):freezer['run']()
    assert freezer['saved']==[]


@pytest.mark.parametrize('field,value',[('approved',False),('blocking_findings',['block']),('inputs',[])])
def test_unapproved_or_changed_sources_cannot_freeze(freezer,field,value):
    freezer['review'][field]=value
    with pytest.raises(ValueError):freezer['run']()
    assert freezer['saved']==[]


@pytest.mark.parametrize('field,value',[('status','failed'),('observer_actually_absent',False),('qualification_plan',{})])
def test_incomplete_or_unbound_qualification_cannot_freeze(freezer,field,value):
    freezer['close'][field]=value
    with pytest.raises(ValueError):freezer['run']()
    assert freezer['saved']==[]


def test_live_qualification_identity_cannot_freeze(freezer,monkeypatch):
    monkeypatch.setattr(p.c,'exact_alive',lambda ident:True)
    with pytest.raises(ValueError):freezer['run']()
    assert freezer['saved']==[]


def test_changed_original_sources_cannot_reuse_qualification(freezer):
    freezer['values']['old_tests.json']['inputs']=[]
    with pytest.raises(ValueError):freezer['run']()
    assert freezer['saved']==[]


@pytest.mark.parametrize('filename',['g1542_p0046.json','g1542_p0046.json.pending'])
def test_existing_or_partially_published_token_blocks_freeze(freezer,filename):
    folder=p.c.OUT/'retry_tokens';folder.mkdir(parents=True)
    (folder/filename).write_text('preserved',encoding='utf-8')
    with pytest.raises(ValueError):freezer['run']()
    assert freezer['saved']==[] and (folder/filename).read_text(encoding='utf-8')=='preserved'


def test_main_freeze_is_single_use(freezer):
    p.c.PLAN.write_text('old frozen plan',encoding='utf-8')
    with pytest.raises(ValueError):freezer['run']()
    assert freezer['saved']==[] and p.c.PLAN.read_text(encoding='utf-8')=='old frozen plan'


def test_wrong_preserved_game_count_blocks_freeze(freezer):
    freezer['proof']['original_games'].pop()
    with pytest.raises(ValueError):freezer['run']()
    assert freezer['saved']==[]


@pytest.mark.parametrize('change',['runtime','durability','unbound_source'])
def test_runtime_identity_and_all_worker_sources_are_mandatory(freezer,change):
    plan=dict(runtime_overlay=p.overlay_identity(),worker_inputs=deepcopy(freezer['code']))
    if change=='runtime':plan['runtime_overlay']['runtime']=OLD+'.runtime'
    elif change=='durability':plan['runtime_overlay']['durable_status_unchanged']=False
    else:plan['worker_inputs']=[]
    with pytest.raises(ValueError):p.validate_overlay(plan)


@pytest.fixture
def fixture_gate(monkeypatch,tmp_path):
    """Exercise new receipt binding only; the unchanged old audit is separately qualified."""
    from tools.splendorust_live4096_resume3_20261123 import acceptance
    def artifact(path):return dict(path=str(path),bytes=1,sha256='b'*64)
    code=[artifact('new_source.py')]
    monkeypatch.setattr(p,'source_inventory',lambda:deepcopy(code))
    monkeypatch.setattr(p.c,'verify',lambda *a,**kw:None)
    monkeypatch.setattr(p.c,'resolve',lambda item:Path(item['path']))
    monkeypatch.setattr(acceptance,'audit_fixture',lambda item:None)
    mapping=dict(qualification=True,qualification_utc_deadline=1795480000.,qualification_monotonic_deadline=40000.)
    values={str(p.c.PREP/'qualification/claim.json'):dict(clock_mapping=mapping)}
    result=dict(inputs=code,cases=[]);executions=[];owners=[];plans=[]
    for index in range(2):
        root=tmp_path/str(index);worker=root/'worker';plan_path=root/'plan.json'
        plan=dict(runtime_overlay=p.overlay_identity(),worker_inputs=deepcopy(code))
        command=[p.sys.executable,'-B','-u','-m',NEW+'.runtime','--module',OLD+'.fixture',
            '--output',str(worker),'--plan',str(plan_path),'--plan-sha256','b'*64]
        execution=dict(runtime_entrypoint=NEW+'.runtime',command=command,observed_command=command.copy(),
            module=OLD+'.fixture',plan=artifact(plan_path),result=artifact(worker/'result.json'))
        owner=dict(runtime_entrypoint=NEW+'.runtime',command=command.copy(),clock_mapping=deepcopy(mapping))
        item=artifact(root/'execution.json');result['cases'].append(dict(execution=item))
        values.update({str(plan_path):plan,str(root/'execution.json'):execution,str(root/'owner.json'):owner})
        executions.append(execution);owners.append(owner);plans.append(plan)
    values[str(tmp_path/'result.json')]=result
    monkeypatch.setattr(p.c,'read',lambda path:deepcopy(values[str(path)]))
    return dict(run=lambda:p.verify_fixture(artifact(tmp_path/'result.json')),result=result,
        executions=executions,owners=owners,plans=plans)


def test_complete_actual_fixture_binding_passes(fixture_gate):
    assert fixture_gate['run']() is True


@pytest.mark.parametrize('index',[0,1])
@pytest.mark.parametrize('change',['command_module','command_output','command_plan','command_hash','extra_argument',
    'observed_mismatch','runtime','owner_runtime','owner_command','clock_reset','plan_overlay','plan_worker_inputs'])
def test_fixture_source_command_and_clock_mutations_reject(fixture_gate,index,change):
    execution=fixture_gate['executions'][index];owner=fixture_gate['owners'][index];plan=fixture_gate['plans'][index]
    if change.startswith('command_') or change=='extra_argument':
        positions=dict(command_module=6,command_output=8,command_plan=10,command_hash=12)
        if change=='extra_argument':execution['command'].append('--ignored')
        else:execution['command'][positions[change]]='changed'
        execution['observed_command']=execution['command'].copy();owner['command']=execution['command'].copy()
    elif change=='observed_mismatch':execution['observed_command']=['changed']
    elif change=='runtime':execution['runtime_entrypoint']=OLD+'.runtime'
    elif change=='owner_runtime':owner['runtime_entrypoint']=OLD+'.runtime'
    elif change=='owner_command':owner['command']=['changed']
    elif change=='clock_reset':owner['clock_mapping']['qualification_utc_deadline']+=4*3600
    elif change=='plan_overlay':plan['runtime_overlay']['runtime']=OLD+'.runtime'
    else:plan['worker_inputs']=[]
    with pytest.raises(ValueError):fixture_gate['run']()
