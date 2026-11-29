"""Exact target capture/search, explicit r0 state and admitted119s deadline."""
import atexit
from copy import deepcopy
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from . import common as c
from tools.splendorust_selfplay_pilot_budget_20261102.capture_adapter import (
    CaptureOpponent, BRIDGE_ID, PIN, MAX_NATIVE_LINE, capture_record)
from tools.external_strength_screen_20261018_02.splendorust_adapter import Opponent

class Teacher(CaptureOpponent):
    """Reuse capture exchange/inference; only constructor and deadline wrapper differ."""
    def __init__(self, profile, *, native_artifact, model):
        self.profile=deepcopy(profile);self.forward=None;self.capture=False;self.callbacks=[]
        self.capture_targets=True;self.request_deadline=None;self.active_deadline=None;self.admission_guard=None
        self.request_token=None;self.last_journal=[]
        c.require(profile['iterations']==512 and profile['world_pool']==3 and profile['cpuct']==.4 and
            profile['depth']==64 and profile['internal_budget_seconds']==119., 'Exact r0 target search profile')
        c.require(profile['model_id']==c.TEACHER and profile['weights_sha256']==c.WEIGHTS, 'Exact r0 identity')
        c.verify([*profile['artifacts'],native_artifact])
        self.model,self.reference=model,{}
        self.native_artifact=deepcopy(native_artifact);self.last_training_capture=None
        self._main_capture=self._root_callback=None
        self.proc=subprocess.Popen([str(c.safe_path(native_artifact['path']))],stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,stderr=sys.stderr,text=True,encoding='utf-8',bufsize=1,cwd=c.ROOT,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        atexit.register(self.close)
        try:c.require(json.loads(self.proc.stdout.readline(MAX_NATIVE_LINE))==
            {'kind':'ready','bridge':BRIDGE_ID,'source_pin':PIN}, 'Exact capture bridge readiness')
        except BaseException:self.close();raise
        self.deadline=None;self.inference_calls=self.inference_rows=0

    def boundary(self):
        if self.active_deadline is not None and time.perf_counter()>=self.active_deadline:
            raise TimeoutError('VARIABILITY_INTERNAL_DEADLINE: original119s target capture allowance')

    def _infer(self,tokens,batch):
        submitted=time.monotonic()
        output=CaptureOpponent._infer(self,tokens,batch)
        complete=time.monotonic()
        if self.request_token is not None:
            c.require(batch==1 and submitted<=complete<self.request_deadline, 'Original one-row callback complete before admitted deadline')
            self.last_journal.append(dict(token_id=self.request_token,sequence=len(self.last_journal),batch=batch,
                input_sha256=c.digest(tokens),output_sha256=c.digest(output),submitted_monotonic=submitted,
                dispatch_monotonic=submitted,complete_monotonic=complete,deadline_monotonic=self.request_deadline,
                queue_seconds=0.,direct_same_process_cpu=True))
        return output

    def _begin(self):
        c.require(self.request_deadline is not None, 'Parent-admitted deadline required; no local replacement clock')
        if self.admission_guard is not None:self.admission_guard()
        self.active_deadline=self.request_deadline;self._capture_decision_deadline=self.active_deadline
        self.boundary()

    def choose(self,observer,*,diagnostic_capture=True):
        c.require(diagnostic_capture is True, 'Complete target evidence mandatory')
        self.last_training_capture=self._main_capture=self._root_callback=None
        self._begin();self.capture=True
        try:
            action,trace=self._choose_admitted(observer)
            main={'kind':'Pass'} if trace['forced_pass'] else trace['phases'][0]['action']
            self.last_training_capture=capture_record(observer,512,self._main_capture,self._root_callback,main)
            self.boundary();return action,trace
        finally:self.capture=False;self._finish()

    def _choose_admitted(self, observer):
        from tools.external_strength_screen_20261018_02.bridge import encode_observation, main_actions, resolve_compound
        self.deadline = self.active_deadline
        self.inference_calls = self.inference_rows = 0
        seed = int(c.digest(observer)[:16], 16)
        phases = []

        def select(obs, choices):
            result = self.exchange({'op': 'select', 'observation': obs, 'legal': choices,
                                    'seed': seed, 'iterations': self.profile['iterations']})
            phases.append({k: v for k, v in result.items() if k != 'kind'})
            return result['action']

        try:
            observation = encode_observation(observer)
            legal = main_actions(observer)
            selected = legal[0] if legal == [{'kind': 'Pass'}] else select(observation, legal)
            action = resolve_compound(observer, selected, select)
            if time.perf_counter() >= self.deadline:
                raise TimeoutError('VARIABILITY_INTERNAL_DEADLINE: original119s complete search allowance')
            return action, {'opponent_id': 'splendorust', 'profile_id': self.profile['profile_id'],
                            'observer_seed': seed, 'phases': phases,
                            'inference_calls': self.inference_calls, 'inference_rows': self.inference_rows,
                            'forced_pass': selected['kind'] == 'Pass'}
        except (ValueError, KeyError, AssertionError, IndexError) as error:
            raise ValueError('ADAPTER_PREREQUISITE: ' + str(error)) from error
        finally:
            self.deadline = None

def initialize(teacher,folder,boundary=lambda:None,*,native_ready=None):
    import torch
    from tools.splendorust_live4096_resume3_20261123 import checkpoint
    from tools.splendorust_inference_opt_20261025 import graph
    c.require(teacher['model_id']==c.TEACHER and teacher['weights_sha256']==c.WEIGHTS, 'Explicit teacher binding')
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    model,manifest=checkpoint.load_candidate(teacher['export_manifest'],boundary=boundary)
    c.require(manifest['model_id']==c.TEACHER, 'Promoted exact model export')
    profile=c.read_artifact(teacher['capture_profile'],boundary)
    adapter=Teacher(profile,native_artifact=teacher['capture_native'],model=model)
    try:
        if native_ready is not None:native_ready(adapter.proc.pid)
        location=c.safe_path(folder/'graph',output=True);location.mkdir(exist_ok=False)
        adapter.forward=bound_graph(model,manifest,location)
        qualify_runtime(adapter,manifest,folder,boundary)
        c.save(folder/'teacher_identity.json',dict(teacher=teacher,state_export=manifest['checkpoint'],
            graph=c.artifact(location/'graph_identity.json'),capture_method='original_authenticated_native_root_capture',
            search_quota=512,world_pool=3,internal_seconds=119.,complete_seconds=120.))
        return adapter
    except BaseException:adapter.close();raise

def runtime_case_input(case):
    """Keep the fixed late-fallback rejection outside forbidden neural encoding."""
    from tools.splendorust_selfplay_pilot_budget_20261102.capture_adapter import public_root_tokens
    observer=case['observer'];turn=observer['observation']['turn_index']
    if turn>=124:
        c.require(case['id']=='turn124' and turn==124, 'Only exact frozen turn124 startup rejection')
        expected='SELFPLAY_CAPTURE: No neural encoding after late fallback threshold'
        try:public_root_tokens(observer)
        except ValueError as error:
            c.require(str(error)==expected, 'Exact late-fallback encoder refusal, not another invalid input')
        else:raise ValueError('Late fallback unexpectedly admitted neural encoding')
        return None,dict(case_id=case['id'],status='passed_expected_encoder_refusal',
            observer_sha256=c.digest(observer),turn_index=turn,error=expected,neural_calls=0,
            actual_decision_and_loader_check_still_required=True)
    return public_root_tokens(observer),None


def qualify_runtime(adapter,manifest,folder,boundary):
    """Actual promoted weights, native catalogue and graph on excluded rule cases."""
    from tools.splendorust_selfplay_pilot_resume2_20261103.data import build_qualification_cases
    from tools.external_strength_screen_20261018_02 import bridge
    from tools.external_strength_screen_20261018 import rules
    native=adapter.exchange(dict(op='catalogue'))
    c.require(len(native['cards'])==90 and len(native['nobles'])==10, 'Complete actual native hidden catalogue')
    for index,name in enumerate(bridge.RUST_CARD_IDS):
        card=rules.corrected_cards_by_id()[name]
        c.require(native['cards'][index]==dict(tier=card.tier-1,bonus=bridge.COLORS.index(card.bonus_color),
            points=card.points,cost=[card.cost.get(x,0) for x in bridge.COLORS]), 'Actual corrected native card '+name)
    for index,name in enumerate(bridge.RUST_NOBLE_IDS):
        c.require(native['nobles'][index]==[rules.corrected_nobles_by_id()[name].requirement.get(x,0) for x in bridge.COLORS],
            'Actual corrected native noble '+name)
    rows=[]
    for case in build_qualification_cases()['cases']:
        boundary();observer=case['observer'];tokens,refusal=runtime_case_input(case)
        if refusal is not None:
            rows.append(refusal);continue
        eager=Opponent._infer(adapter,tokens,1);compiled=adapter.forward.infer(adapter,tokens,1)
        import struct
        bits=lambda xs:b''.join(struct.pack('<f',v) for row in xs for v in row)
        c.require(bits(eager)==bits(compiled), 'Promoted model eager/graph exact float32 outputs')
        parity=adapter.exchange(dict(op='parity',observation=bridge.encode_observation(observer),
            seed=int(c.digest(observer)[:16],16),model_bin=str(c.safe_path(manifest['checkpoint']['path']))))
        c.require(type(parity['max_abs_delta']) in (int,float) and 0<=parity['max_abs_delta']<=.0005,
            'Actual promoted native/host parity')
        rows.append(dict(case_id=case['id'],output_sha256=c.digest(compiled),parity=parity))
    return c.save(folder/'actual_runtime_qualification.json',dict(status='passed',cards=90,nobles=10,
        cases=rows,model_id=c.TEACHER,weights_sha256=c.WEIGHTS,graph_exact=True,training_targets=0,
        neural_cases=sum('output_sha256' in row for row in rows),
        expected_encoder_refusals=sum(row.get('status')=='passed_expected_encoder_refusal' for row in rows)))

def bound_graph(model,manifest,location):
    from tools.splendorust_inference_opt_20261025 import graph
    def writer(path,value):
        if Path(path).name=='graph_identity.json':
            value=dict(value,checkpoint_sha256=manifest['source_checkpoint']['sha256'],
                state_only_sha256=manifest['checkpoint']['sha256'],model_id=c.TEACHER,accepted_weights_sha256=c.WEIGHTS)
        return c.save(path,value)
    forward=graph.build_graph(model,location,writer)
    forward.identity=c.read(location/'graph_identity.json')
    return forward

def initialize_reference(teacher,folder,boundary=lambda:None,*,native_ready=None):
    import torch
    from tools.splendorust_live4096_resume3_20261123 import checkpoint
    from tools.splendorust_live4096_resume3_20261123.live.adapters import ModelOpponent
    from tools.splendorust_inference_opt_20261025 import graph
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    model,manifest=checkpoint.load_candidate(teacher['export_manifest'],boundary=boundary)
    profile=c.read_artifact(teacher['research_profile'],boundary)
    c.require(profile['model_id']==c.TEACHER and profile['weights_sha256']==c.WEIGHTS and profile['iterations']==512,
        'Exact accepted r0 research reference')
    adapter=ModelOpponent(profile,shared_from=SimpleNamespace(model=model,reference={}))
    try:
        if native_ready is not None:native_ready(adapter.proc.pid)
        location=c.safe_path(folder/'graph',output=True);location.mkdir(exist_ok=False)
        adapter.forward=bound_graph(model,manifest,location)
        c.save(folder/'teacher_identity.json',dict(teacher=teacher,reference_only=True,state_export=manifest['checkpoint']))
        return adapter
    except BaseException:adapter.close();raise

def source_equivalence():
    import ast,inspect,textwrap
    c.require(Teacher.exchange is CaptureOpponent.exchange,
        'Exact inherited native target transport; _infer delegates unchanged numerical inference')
    projected=inspect.getsource(Opponent.choose)
    transformations=[('def choose(self, observer):','def _choose_admitted(self, observer):'),
        ('from .bridge import encode_observation, main_actions, resolve_compound',
         'from tools.external_strength_screen_20261018_02.bridge import encode_observation, main_actions, resolve_compound'),
        ("self.deadline = time.perf_counter() + self.profile['internal_budget_seconds']","self.deadline = self.active_deadline"),
        ('int(digest(observer)[:16], 16)','int(c.digest(observer)[:16], 16)'),
        ("TimeoutError('Internal fixed-work deadline exceeded')","TimeoutError('VARIABILITY_INTERNAL_DEADLINE: original119s complete search allowance')")]
    for before,after in transformations:
        c.require(projected.count(before)==1, 'Exact original source bridge anchor');projected=projected.replace(before,after)
    c.require(ast.dump(ast.parse(textwrap.dedent(projected)))==
        ast.dump(ast.parse(textwrap.dedent(inspect.getsource(Teacher._choose_admitted)))),
        'Every original scientific choose predicate/body unchanged after exact declared clock/import projection')
    return dict(status='source_equivalence_passed',capture=c.artifact(sys.modules[CaptureOpponent.__module__].__file__),
        adapter=c.artifact(__file__),inherited=['exchange','_finish','close'],
        choose_transformation=transformations,
        changed=['explicit_model_constructor','parent_admitted119s_clock','complete_target_wrapper','after_inference_attribution_journal'],models_run=0)
