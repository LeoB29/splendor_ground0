"""Model-free regressions for the actual queue/lane/clock/evidence routes."""
import contextlib,gzip,io,json,os,tempfile,time,unittest
from pathlib import Path
from unittest.mock import patch,Mock
from concurrent.futures import ThreadPoolExecutor
from tools.splendorust_live4096_resume2_20261122 import common as parent
from tools.splendorust_live4096_resume2_20261122.live import common as c,worker,queue,schedule,scheduler,audit,transport,ownership,compression,qualification,service,adapters,verifier

class FakeServices:
    lives=[]
    def __init__(self,folder,plan,owner,boundary,role,maximum,**pin):
        self.folder=Path(folder);self.child=None;self.role=role;self.pin=pin;self.boundary=boundary;self.maximum=maximum
        self.service_folder=self.folder/'service';self.__class__.lives.append(self)
    def start(self):self.boundary();self.child=object()
    def finish(self):self.child=None;return []
    def close(self):self.child=None
    def request(self,payload,timeout=120):return dict(payload=payload,timeout=timeout)
    def decision(self,observer,pool,*,context):raise AssertionError('No real inference in model-free fixture')

class LiveTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);self.stack=contextlib.ExitStack()
        for key in ('OUT','PREP'):self.stack.enter_context(patch.object(parent,key,self.root))
        self.stack.enter_context(patch.object(parent,'PLAN',self.root/'freeze.json'))
        self.stack.enter_context(patch.object(parent,'QUAL_PLAN',self.root/'qualification_freeze.json'))
        self.plan={'phase':'qualification'};parent.save(parent.PLAN,self.plan);FakeServices.lives=[]
        self.request=dict(kind='lane',mode='lane',lane=0,model_cpu=4,controller_cpus=[12],original_allowed=[0,2,4,6,12])
    def tearDown(self):self.stack.close();self.temp.cleanup()
    def shared(self,name='q',lanes=1,stage='operational',block=None):
        return queue.prepare(self.root/name,schedule.stage_specs(stage,block),stage=stage,block=block,lanes=lanes)
    def fake_game(self,folder,plan,spec,decision,boundary,*,initials):
        boundary();item=c.save(Path(folder)/'result.json',dict(spec=spec))
        return dict(spec=spec,game=item,failed_decisions=0,replay_candidates=[])
    def fake_checks(self):
        self.stack.enter_context(patch.object(__import__(worker.__package__+'.arena',fromlist=['play_game']),'play_game',side_effect=self.fake_game))
        self.stack.enter_context(patch.object(verifier,'read_bound',return_value={}))
        self.stack.enter_context(patch.object(transport,'verify_services',return_value=[]));self.plan['initials']={}
    def test_queue_four_lanes_never_duplicate(self):
        item=self.shared(lanes=4)
        def consume(lane):
            rows=[]
            while True:
                found=queue.lease(item,lane)
                if found is None:return rows
                rows.append(found[0]['game_index'])
        with ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(consume,range(4)))
        all_ids=[x for r in rows for x in r];self.assertEqual(sorted(all_ids),list(range(8)))
    def test_unfinished_claim_is_never_reclaimed(self):
        item=self.shared();a=queue.lease(item,0);b=queue.lease(item,0)
        self.assertEqual(a[0]['game_index'],0);self.assertEqual(b[0]['game_index'],1)
        with self.assertRaises(ValueError):queue.verify(item,[])
    def test_atomic_abort_blocks_before_json_publication(self):
        item=self.shared();(c.resolve(item).parent/'abort.claim').touch()
        with self.assertRaisesRegex(ValueError,'lane failed'):queue.lease(item,0)
    def test_no_unscheduled_partial_block_can_be_queued(self):
        with self.assertRaises(ValueError):queue.prepare(self.root/'bad',schedule.stage_specs('main',0)[:2],stage='main',block=0,lanes=4)
    def test_actual_lane_finishes_all_claims_without_embedded_replays(self):
        self.fake_checks();self.request['queue']=self.shared()
        result=worker.run_lane(self.root/'lane',self.plan,{},lambda:None,self.request,service_factory=FakeServices)
        self.assertEqual(len(result['games']),8);self.assertEqual(len(queue.verify(self.request['queue'],[result])),8)
        self.assertEqual([s.role for s in FakeServices.lives],['operational']);self.assertIsNone(FakeServices.lives[0].child)
    def test_failure_is_preserved_and_future_dispatch_stops(self):
        self.fake_checks();self.request['queue']=self.shared()
        with patch(worker.__package__+'.arena.play_game',side_effect=RuntimeError('saved failure')):
            with self.assertRaisesRegex(RuntimeError,'saved failure'):worker.run_lane(self.root/'lane',self.plan,{},lambda:None,self.request,service_factory=FakeServices)
        self.assertTrue((self.root/'lane/failure.json').exists())
        with self.assertRaises(ValueError):queue.lease(self.request['queue'],0)
        self.assertIsNone(FakeServices.lives[0].child)
    def test_timeout_main_scored_but_operational_fails(self):
        self.fake_checks()
        def timeout_game(*args,**kwargs):return dict(self.fake_game(*args,**kwargs),failed_decisions=1)
        with patch(worker.__package__+'.arena.play_game',side_effect=timeout_game):
            self.request['queue']=self.shared('operational')
            with self.assertRaisesRegex(ValueError,'Operational deadline'):worker.run_lane(self.root/'op',self.plan,{},lambda:None,self.request,service_factory=FakeServices)
            self.request['queue']=self.shared('main',stage='main',block=0)
            self.plan['phase']='main'
            claims=[queue.lease(self.request['queue'],0) for _ in range(2)]
            with patch.object(queue,'lease',side_effect=claims+[None]):
                result=worker.run_lane(self.root/'mainlane',self.plan,{},lambda:None,self.request,service_factory=FakeServices)
            self.assertEqual(len(result['games']),2)
    def test_scheduler_uses_distinct_owner_directories_and_schedule_order(self):
        captured=[];placement=dict(model_cpus=[0,2,4,6],controller_cpus=[12],original_allowed=[0,2,4,6,12])
        def launch(module,folder,request):
            captured.append(Path(folder));rows=[]
            while True:
                lease=queue.lease(request['queue'],request['lane'])
                if lease is None:break
                spec,claim=lease;rows.append(dict(spec=spec,lease=claim,game={'fake':True}))
            return dict(lane=request['lane'],identity=c.identity(),games=rows,queue=request['queue'])
        with patch.object(audit,'execution_payload',side_effect=lambda value,request:value),patch.object(audit,'verify_lane',return_value={}):
            result=scheduler.run_stage(self.root/'stage',{'placement':placement},{},lambda:None,schedule.stage_specs('operational'),stage='operational',block=None,lanes=4,launch_job=launch)
        self.assertEqual(len({p.parent for p in captured}),4);self.assertTrue(all(p.name=='worker' for p in captured))
        self.assertEqual([r['spec']['game_index'] for r in result['ordered_games']],list(range(8)))
    def test_worker_source_guard_once_preserves_original_clocks(self):
        sources={'hash':'a'};placement=dict(model_cpus=[0,2,4,6],controller_cpus=[12],original_allowed=[0,2,4,6,12])
        owner=dict(monotonic_origin=1,monotonic_deadline=2,unix_origin=3,unix_deadline=4,limits={'resource':5})
        plan=dict(corrected_source_receipt=sources,placement=placement,topology={})
        with patch('tools.future_training_rules_20261021.verify_runtime_sources',return_value=sources) as guard,patch(parent.PACKAGE+'.topology.verify_startup'),patch('psutil.Process'),patch.object(parent,'identity',return_value={'pid':1,'created':2}),patch.object(worker,'run_lane',return_value={}) as run:
            worker.run(self.root/'entry',plan,owner,lambda:None,self.request)
        guard.assert_called_once();self.assertEqual(run.call_args.args[2]['limits'],dict(resource=5,**{k:v for k,v in owner.items() if k!='limits'}))
    def test_lossless_archive_preserves_exact_bytes_and_rejects_tamper(self):
        path=self.root/'original.json';raw=b'{"x": -0.0, "unicode": "\\u0041"}\r\n';path.write_bytes(raw)
        item,proof=compression.archive(path);self.assertFalse(path.exists());self.assertEqual(gzip.decompress(c.resolve(item).read_bytes()),raw)
        self.assertEqual(compression.verify(item,proof)['status'],'passed')
        bad=dict(proof,original=dict(proof['original'],sha256='0'*64))
        with self.assertRaises(ValueError):compression.verify(item,bad)
    def test_full_science_catches_sign_bit_and_unlisted_fields(self):
        base=dict(action={'x':1},research={'phases':[{'telemetry':{'visits':[1,2],'root_value':0.0}}]},other='a')
        changed=json.loads(json.dumps(base));changed['research']['phases'][0]['telemetry']['root_value']=-0.0
        self.assertNotEqual(audit.science(base),audit.science(changed))
        changed=dict(base,other='b');self.assertNotEqual(audit.science(base),audit.science(changed))
    def test_saved_entrypoint_plan_three_models_and_no_sixworld_request(self):
        q=dict(saved_parity_roots=[{'observer':{}},{'observer':{}}],edge_cases=[{'observer':{}}]*3)
        requests=list(qualification.requests(q));self.assertEqual(len(requests),30)
        self.assertEqual([r['model_id'] for r,t in requests[:3]],list(c.MODEL_IDS))
        self.assertTrue(all(r.get('request',r)['pool']==3 for r,t in requests))
    def test_separate_plan_path_and_cpu_restored_on_constructor_failure(self):
        parent.save(parent.QUAL_PLAN,{})
        class Process:
            mask=[0,2,4,6,12];pid=os.getpid()
            def cpu_affinity(self,value=None):
                if value is not None:self.__class__.mask=list(value)
                return list(self.__class__.mask)
        def fail(module,folder,**kw):
            self.assertEqual(Process.mask,[0,2,4,6,12]);self.assertEqual(kw['env']['LIVE4096_PLAN_PATH'],str(parent.QUAL_PLAN))
            self.assertEqual(kw['absolute_deadline'],12345);raise RuntimeError('fixture stops before model')
        with patch('psutil.Process',Process),patch.object(ownership,'OwnedPersistentWorker',side_effect=fail):
            manager=transport.Services(self.root/'svc',{},dict(plan=c.artifact(parent.QUAL_PLAN),limits={'monotonic_deadline':12345}),lambda:None,'qualification',1,model_cpu=4,controller_cpus=[12],original_allowed=[0,2,4,6,12])
            with self.assertRaisesRegex(RuntimeError,'fixture stops'):manager.start()
            self.assertEqual(Process.mask,[12]);self.assertIsNone(manager.child)
    def test_no_parent_pid_traversal_in_service_cleanup(self):
        source=Path(ownership.__file__).read_text()
        self.assertNotIn('.children(',source);self.assertIn('kernel.finish_exact_process',source);self.assertIn('kernel.observe_job',source)
    def test_clock_internal_resource_error_never_becomes_forfeit(self):
        with patch.object(verifier,'check_clock'):
            clock=dict(status='worker_error',result=None,elapsed_seconds=119.5,detail='VARIABILITY_INTERNAL_DEADLINE resource guard')
            with self.assertRaisesRegex(ValueError,'other failures'):verifier.classify_deadline(clock)
    def test_serial_replay_never_issues_original_failed_decision(self):
        from tools.external_strength_screen_20261018 import rules,audit as ledger
        state=rules.CorrectedEnv(seed=37).initial_state();initial=rules.serialize_snapshot(state);observer=rules.observation_payload(state)
        action=rules.serialize_action(rules.CorrectedEnv().legal_actions(state)[0]);after=ledger.transition(initial,action)
        original={'path':'original'};first={'path':'original_accepted'};fresh={'path':'fresh_accepted'};initial_item={'path':'initial'}
        spec=schedule.expected_spec('main',0);result=dict(action=action,research={'phases':[]},model_id=spec['candidate'])
        ending=dict(spec=spec,initial=initial_item,final=after,winner=1,reason='forfeit',failure={'source':{'path':'original_failed'}},plies=2)
        expected=dict(ply=0,model_id=spec['candidate'],observer=observer,source=first)
        def read(item):return ending if item==original else initial
        manager=Mock();manager.decision.return_value=dict(source=fresh)
        with patch.object(verifier,'read_bound',side_effect=read),patch.object(verifier,'verify_game',return_value={'replay_candidates':[expected]}),patch.object(verifier,'read_decision_source',return_value=dict(status='ok',result=result)):
            row=worker._replay_game(self.root/'replay',original,{},manager,lambda:None)
        manager.decision.assert_called_once();self.assertEqual(manager.decision.call_args.kwargs['context']['ply'],0)
        saved=c.read(c.resolve(row['replay']));self.assertEqual(saved['accepted_decisions'],1)
        self.assertFalse(saved['failed_decision_retried']);self.assertTrue(saved['original_forfeit_retained']);self.assertEqual(saved['failure'],ending['failure'])
    def test_service_uses_once_guard_explicit_plan_and_compressed_wire(self):
        sources={'fixture':'hash'};folder=self.root/'service'
        parent.PLAN.write_text(json.dumps(dict(worker_inputs=[],corrected_source_receipt=sources,research_profiles={},control_profiles={},model_manifests={})))
        payload=dict(model_id='parent',player='search',observer={},quota=512,pool=3,mode='legacy',world_seed_label='A',encoding_seed_label='A',telemetry=True)
        envelope=dict(type='request',request_id='request-00000001',payload=payload)
        stdin=type('Input',(),{'buffer':io.BytesIO((json.dumps(envelope)+'\n').encode())})();stdout=io.StringIO()
        context=dict(native_pids={'fixture':1},graph_identity={'fixture':'x'})
        def handle(ctx,request):ctx['evidence_callback']({'fixture':'complete'});return {'value':-0.0}
        env=dict(LIVE4096_SERVICE_FOLDER=str(folder),LIVE4096_FREEZE_SHA256=c.sha(parent.PLAN),LIVE4096_ROLE='main',LIVE4096_PLAN_PATH=str(parent.PLAN))
        with patch.dict(os.environ,env),patch('tools.future_training_rules_20261021.verify_runtime_sources',return_value=sources) as guard,patch.object(adapters,'initialize',return_value=context),patch.object(adapters,'handle',side_effect=handle),patch.object(adapters,'close_context'),patch.object(service.sys,'stdin',stdin),patch.object(service.sys,'stdout',stdout):
            code=service.serve()
        self.assertEqual(code,0);guard.assert_called_once();wire=[json.loads(row) for row in stdout.getvalue().splitlines()]
        self.assertEqual([r['type'] for r in wire],['ready','response']);self.assertEqual(adapters.unpack_result(wire[1]['result']),{'value':-0.0})
        self.assertEqual(c.read(folder/'forensic_summary.json')['events'],1)
    def test_native_parity_binding_rejects_parent_state_substitution(self):
        from tools.splendorust_live4096_resume2_20261122 import checkpoint
        model='larger_r0';folder=self.root/'native_parity';folder.mkdir()
        state_path=folder/'state.bin';state_path.write_bytes(b'bounded fake model fixture');state=c.artifact(state_path)
        manifest=c.save(folder/'manifest.json',dict(checkpoint=state));plan=dict(model_manifests={model:manifest})
        responses=[dict(index=i) for i in range(23)]
        result=dict(model_id=model,weights_sha256=checkpoint.WEIGHTS[model],normalized_suite=dict(fresh_numeric_parity={
            arm:dict(rows=[dict(response=row) for row in responses]) for arm in ('reference','search')}))
        events=[dict(event='actual_model_native_parity_binding',model_id=model,weights_sha256=checkpoint.WEIGHTS[model],
            requested_model_bin=str(checkpoint.parent_export.MODEL_BIN),actual_model_bin=str(state_path),state=state,response_sha256=c.digest(row)) for row in responses*2]
        path=folder/'entrypoint_legacy_p3_forensics.jsonl'
        def write():path.write_text(''.join(c.canonical(dict(event=e))+'\n' for e in events),encoding='utf-8')
        write();self.assertEqual(qualification.verify_native_parity_binding(folder,result,model,plan)['native_responses'],46)
        events[0]['actual_model_bin']=str(checkpoint.parent_export.MODEL_BIN);write()
        with self.assertRaisesRegex(ValueError,'pathname changes'):qualification.verify_native_parity_binding(folder,result,model,plan)
    def test_lane_source_inventory_excludes_admission_but_counts_every_move(self):
        links=[]
        for i,operation in enumerate(('graph_parity',None,'entrypoint_checks','qualification_decision')):
            payload={} if operation is None else {'operation':operation}
            inp=c.save(self.root/'inputs'/f'{i}.json',dict(payload=payload))
            links.append(c.save(self.root/'links'/f'{i}.json',dict(input=inp,source={'path':f'source{i}'})))
        exit=c.save(self.root/'exit.json',dict(requests=links))
        self.assertEqual(audit.ordinary_sources([exit]),['source1'])
        self.assertEqual(audit.ordinary_sources([exit],qualification=True),['source1','source2','source3'])
        with self.assertRaisesRegex(ValueError,'exclusive source'):audit.ordinary_sources([exit,exit])
    def test_phase_cannot_launch_wrong_queue_or_qualification(self):
        request=dict(self.request,queue=self.shared('wrongphase',stage='main',block=0))
        with self.assertRaisesRegex(ValueError,'Qualification plan cannot run'):
            worker.run_lane(self.root/'neverstart',{'phase':'qualification'},{},lambda:None,request,service_factory=FakeServices)
        self.assertEqual(FakeServices.lives,[])
        with self.assertRaisesRegex(ValueError,'Main plan cannot authorize'):
            worker.validate_phase({'phase':'main'},dict(kind='qualification'))
    def close_fixture(self,*,failed=False,compact_error=False):
        from tools.splendorust_live4096_resume2_20261122.live import shared_records
        folder=self.root/'closedlife';identity={'pid':123,'created':456.};calls=[]
        c.save(folder/'service/service_exit.json',dict(status='passed',error=None))
        runtime=c.save(folder/'service/live_adapter_identity.json',{})
        initial=c.save(folder/'transport/initialization.json',dict(result={'identity':identity}))
        (folder/'transport/stdout.log').write_bytes(b'original complete bytes\r\n')
        child=Mock();child.identity=identity;child.process.wait.return_value=0;child.process.poll.return_value=1 if failed else 0
        child.closed_job_proofs=[{'identity':identity}];child.close.side_effect=lambda:calls.append('child_closed')
        manager=object.__new__(transport.Services);manager.child=child;manager.owner={'limits':{}}
        manager.plan={'console_executable':{}};manager.plan_path=parent.PLAN;manager.freeze_sha=c.sha(parent.PLAN)
        manager.model_affinity=[0];manager.role='main';manager.boundary=lambda:None
        manager.active=dict(folder=folder,child=child,requests=[],initialization=initial,runtime={'native_pids':{}},expected={},startup=[])
        manager.lives=[manager.active]
        failed_item=c.save(folder/'failed_clock.json',{}) if failed else None
        def compact(*args,**kwargs):
            calls.append('compact');self.assertEqual(calls[:2],['child_closed','exact_absence'])
            if compact_error:raise ValueError('saved codec failure')
            return c.save(folder/'shared_records.json',{'physical':'fixture'})
        def absence(*args):calls.append('exact_absence');return {'exact_owned_absence':True}
        with patch.object(ownership,'inspect_service_tree',return_value=[]),patch.object(ownership,'make_book',return_value={}), \
             patch.object(transport.control,'observe_absence',side_effect=absence),patch.object(shared_records,'compact',side_effect=compact) as compactor, \
             patch.object(shared_records,'verify',return_value={}):
            if compact_error:
                with self.assertRaisesRegex(ValueError,'exit/cleanup failed'):manager.close(failed_clock=failed_item)
            else:manager.close(failed_clock=failed_item)
        return folder,c.read(folder/'actual_exit.json'),compactor.call_count,manager
    def test_success_compacts_only_after_actual_exit_and_cleanup(self):
        folder,receipt,count,manager=self.close_fixture()
        self.assertEqual(count,1);self.assertEqual(receipt['status'],'passed');self.assertIsNotNone(receipt['shared_records'])
        self.assertIsNone(receipt['wire']);self.assertIsNone(receipt['wire_archive']);self.assertIsNone(manager.child)
    def test_failed_lifetime_preserves_original_stream_and_skips_shared_codec(self):
        folder,receipt,count,manager=self.close_fixture(failed=True)
        self.assertEqual(count,0);self.assertIsNone(receipt['shared_records']);self.assertTrue((folder/'transport/stdout.log').exists())
        self.assertEqual(receipt['wire'],c.artifact(folder/'transport/stdout.log'));self.assertIsNone(manager.child)
    def test_codec_failure_retains_closed_evidence_and_reports_failure(self):
        folder,receipt,count,manager=self.close_fixture(compact_error=True)
        self.assertEqual(count,1);self.assertIn('saved codec failure',receipt['error']);self.assertIsNone(receipt['shared_records'])
        self.assertTrue((folder/'transport/stdout.log.gz').exists());self.assertIsNone(manager.child)

if __name__=='__main__':unittest.main()
