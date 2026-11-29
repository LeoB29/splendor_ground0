"""Model-free saved-boundary and durable-retry regression qualification.

Fixture plans/owners are explicitly synthetic and live only under preparation.
No original failed decision executes and no learned model is loaded.
"""
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
from contextlib import ExitStack,contextmanager
import argparse,json,time,unittest,uuid
from .. import common as c
from ..live import arena,recovery_game as r,verifier,schedule,recovery_queue


def plan_fixture():
    plan=c.read(c.ORIGINAL_OUT/'freeze.json')
    plan['recovery']={k:c.artifact(v) for k,v in dict(original_plan=c.ORIGINAL_OUT/'freeze.json',
        proposal=c.PREP/'admission01/amendment_proposal.json',
        raw_audit=c.PREP/'admission01/boundary_audit.json',
        authorization=c.PREP/'four_new_move_authorization.json').items()}
    return plan


@contextmanager
def token_fixture(plan,spec,prefix):
    # Each fixture keeps its intentional failure and consumption records.
    out=c.PREP/'recovery_game_fixtures'/('fixture_'+uuid.uuid4().hex)
    out.mkdir(parents=True,exist_ok=False);case=prefix['proof']['case'];plan=deepcopy(plan)
    folder=out/f"blocks/b02/lane_{case['lane']}/worker/arena/games/g{case['game_index']:04d}"
    worker=folder.parents[2];worker.mkdir(parents=True);(worker/'arena').mkdir()
    with ExitStack() as stack:
        stack.enter_context(patch.object(c,'OUT',out));stack.enter_context(patch.object(c,'PLAN',out/'freeze.json'))
        c.save(c.PLAN,plan);origin=time.monotonic()-(time.time()-r.admission.ORIGIN);ident=c.identity()
        claim=dict(identity=ident,unix_origin=r.admission.ORIGIN,monotonic_origin=origin)
        c.save(out/'claim.json',claim)
        queue_item=recovery_queue.prepare(out/'blocks/b02/queue')
        leased,_=recovery_queue.lease(queue_item,case['lane'])
        c.require(leased==spec,'Fixture consumes the exact prospective pinned lease')
        owner=dict(identity=ident,plan=c.artifact(c.PLAN),claim=c.artifact(out/'claim.json'),
            windows_job_assigned=True,request=dict(lane=case['lane'],kind='recovered_lane',mode='recovered_lane',queue=queue_item),unix_origin=r.admission.ORIGIN,
            unix_deadline=r.admission.ORIGIN+144*3600,monotonic_origin=origin,monotonic_deadline=origin+144*3600)
        c.save(worker.parent/'owner.json',owner)
        c.save(worker/'arena/controller.json',dict(identity=ident,plan_sha256=c.digest(plan)))
        yield folder,plan,owner


class RecoveryGameTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan=plan_fixture();cls.specs={s['game_index']:s for s in schedule.stage_specs('main',2)}
        cls.prefixes={i:r.load_prefix(cls.plan,cls.specs[i],r.case_for_spec(cls.plan,cls.specs[i]))
                      for i in (944,945,946,947)}

    def test_all_four_actual_saved_prefixes(self):
        self.assertEqual(sum(p['plies'] for p in self.prefixes.values()),92)
        self.assertEqual(sum(len(p['decision_sources']) for p in self.prefixes.values()),92)
        for prefix in self.prefixes.values():
            self.assertFalse(prefix['before']['state']['terminal'])
            self.assertEqual(prefix['pending_dispatch']['kind'],'dispatch')
            self.assertEqual(prefix['before'],prefix['pending_dispatch']['data']['before'])
            self.assertEqual(c.artifact(c.resolve(prefix['proof']['original_journal'])),prefix['proof']['original_journal'])

    def test_wrong_case_or_completed_game_rejected(self):
        case=deepcopy(self.prefixes[947]['proof']['case']);case['ply']+=1
        with self.assertRaises(ValueError):r.load_prefix(self.plan,self.specs[947],case)
        with self.assertRaises(ValueError):r.load_prefix(self.plan,self.specs[800],self.prefixes[947]['proof']['case'])

    def test_changed_saved_transition_rejected_independently(self):
        spec=self.specs[947];case=self.prefixes[947]['proof']['case']
        rows=list(r.old_verifier.journal_rows(case['journal']))
        rows[2]['data']['after']['state']['current_player']=rows[0]['data']['seat']
        # Deliberately bypass hash-reader here to test the independent ledger check.
        with patch.object(r.old_verifier,'journal_rows',return_value=iter(rows)):
            with self.assertRaisesRegex(ValueError,'Independent original transition'):
                r.load_prefix(self.plan,spec,case)

    def test_missing_permission_rejects(self):
        bad=deepcopy(self.plan);bad['recovery']['authorization']=bad['recovery']['proposal']
        with self.assertRaises(ValueError):r.case_for_spec(bad,self.specs[947])

    def test_first_exception_and_changed_science_do_not_authorize_second_retry(self):
        old=c.read(c.ORIGINAL_OUT/'freeze.json')
        bad=deepcopy(self.plan);bad['recovery']['authorization']=old['recovery']['authorization']
        with self.assertRaises(ValueError):r.documents(bad)
        bad=deepcopy(self.plan);bad['limits']['model_seconds']+=1
        with self.assertRaises(ValueError):r.documents(bad)
        bad=deepcopy(self.plan);bad['designated_candidate']='parent'
        with self.assertRaises(ValueError):r.documents(bad)

    def test_preserved_first_recovery_and_original_game_remain_verifiable(self):
        for root,index in ((c.FIRST_OUT,0),(c.ORIGINAL_OUT,230)):
            matches=list((root/'blocks/b00').glob(f'lane_*/worker/arena/games/g{index:04d}/result.json'))
            self.assertEqual(len(matches),1)
            ending=c.read(matches[0]);result=verifier.verify_game(matches[0].parent,self.plan,ending['spec'])
            self.assertTrue(result['preserved_original_game'])
            self.assertEqual(result['new_decision_sources'],[])
            self.assertEqual(result['prefix_decision_sources'],result['decision_sources'])
            self.assertEqual(result['preserved_prefix_plies'],ending['plies'])

    def test_retry_token_is_exclusive_and_bound_to_actual_lane(self):
        spec=self.specs[947];prefix=self.prefixes[947]
        with token_fixture(self.plan,spec,prefix) as (folder,plan,owner):
            item=r.consume_retry(folder,plan,spec,prefix);value=verifier.read_bound(item)
            self.assertTrue(value['consumed_before_dispatch']);self.assertFalse(value['reusable_after_failure'])
            self.assertEqual(value['before_sha256'],c.digest(prefix['before']))
            with self.assertRaises(ValueError):r.consume_retry(folder,plan,spec,prefix)
            with self.assertRaises(ValueError):r.consume_retry(folder.with_name('g0944'),plan,spec,prefix)

    def test_consumption_precedes_dispatch_and_failed_call_spends_it(self):
        spec=self.specs[947];prefix=self.prefixes[947];case=prefix['proof']['case'];calls=[]
        class IntendedFailure(RuntimeError):pass
        with token_fixture(self.plan,spec,prefix) as (folder,plan,owner):
            def fake_call(observer,pool,*,context):
                self.assertTrue(r.token_path(case).exists());calls.append(context)
                self.assertEqual(observer,prefix['pending_dispatch']['data']['observer'])
                self.assertEqual(context['ply'],13)
                raise IntendedFailure('Model-free fixture: call boundary reached, no inference executed')
            with self.assertRaises(IntendedFailure):
                arena.play_game(folder,plan,spec,fake_call,lambda:None,recovery_case=case)
            self.assertEqual(len(calls),1)
            rows=list(verifier.journal_rows(c.artifact(folder/'events.jsonl.gz')))
            self.assertEqual(len(rows),1);self.assertEqual(rows[0]['data']['attempt'],2)
            token=rows[0]['data']['retry_token'];r.verify_retry(folder,plan,spec,prefix,token,rows[0])
            self.assertTrue((folder/'failure.json').exists())
            with self.assertRaises(ValueError):r.consume_retry(folder,plan,spec,prefix)

    def test_token_rejects_wrong_attempt_source_and_clock(self):
        spec=self.specs[947];prefix=self.prefixes[947]
        with token_fixture(self.plan,spec,prefix) as (folder,plan,owner):
            item=r.consume_retry(folder,plan,spec,prefix)
            dispatch=dict(data=dict(attempt=2,ply=13,retry_token=item,
                original_dispatch_sha256=prefix['proof']['original_dispatch_sha256'],identity=c.identity(),
                dispatched_monotonic_ns=time.perf_counter_ns()))
            r.verify_retry(folder,plan,spec,prefix,item,dispatch)
            bad=deepcopy(dispatch);bad['data']['attempt']=3
            with self.assertRaises(ValueError):r.verify_retry(folder,plan,spec,prefix,item,bad)
            with self.assertRaises(ValueError):r.verify_retry(folder,plan,spec,prefix,item,dispatch,source=dict(path='unlisted.json'))
            expected,_=r._token_expected(folder,plan,spec,prefix);badvalue=verifier.read_bound(item)
            badvalue['unix_time']=owner['unix_deadline']
            with self.assertRaises(ValueError):r.validate_token_value(badvalue,expected,owner)

    def test_qualification_cannot_consume_main_retry(self):
        spec=self.specs[947];prefix=self.prefixes[947]
        with token_fixture(self.plan,spec,prefix) as (folder,plan,owner):
            plan['phase']='qualification'
            with self.assertRaises(ValueError):r.consume_retry(folder,plan,spec,prefix)

    def test_no_fresh_route_for_interrupted_game(self):
        spec=self.specs[947];prefix=self.prefixes[947]
        with token_fixture(self.plan,spec,prefix) as (folder,plan,owner):
            with self.assertRaises(ValueError):arena.play_game(folder,plan,spec,lambda *a:None,lambda:None)
            self.assertFalse(r.token_path(prefix['proof']['case']).exists())

    def test_full_mixed_journal_keeps_prefix_and_records_retry_timeout_loss(self):
        spec=self.specs[947];prefix=self.prefixes[947];case=prefix['proof']['case']
        with token_fixture(self.plan,spec,prefix) as (folder,plan,owner):
            def fixture_timeout(observer,pool,*,context):
                # Synthetic clock only, explicitly confined to this model-free fixture.
                old=c.read(c.resolve(prefix['replay_candidates'][-1]['source']))
                clock=dict(old,result=None,request_id='request-00000002',status='timeout',accepted=False,
                    receipt_elapsed_seconds=None,received_before_deadline=False,elapsed_seconds=120.,
                    detail='Synthetic qualification fixture; no real model request')
                path=folder.parents[2]/'live/services/life_0000/transport/request-00000002.json'
                return dict(clock=clock,source=c.save(path,clock))
            result=arena.play_game(folder,plan,spec,fixture_timeout,lambda:None,recovery_case=case)
            self.assertEqual(result['plies'],14);self.assertEqual(result['failed_decisions'],1)
            self.assertEqual(result['reason'],'forfeit');self.assertEqual(result['preserved_prefix_plies'],13)
            self.assertEqual(len(result['prefix_decision_sources']),13)
            self.assertEqual(len(result['new_decision_sources']),1)
            self.assertEqual(len(result['replay_candidates']),13)
            self.assertTrue((folder/'deadline_failure.json').exists())
            self.assertEqual(c.artifact(c.resolve(case['journal'])),case['journal'])
            ending=c.read(folder/'result.json');ending['preserved_prefix_plies']=12
            with patch.object(c,'read',wraps=c.read) as reader:
                original=reader._mock_wraps
                reader.side_effect=lambda path: ending if Path(path)==folder/'result.json' else original(path)
                with self.assertRaises(ValueError):verifier.verify_game(folder,plan,spec)

    def test_successful_retry_then_ordinary_move_preserve_full_mixed_trajectory(self):
        from ..live import adapters,qualification
        from tools.external_strength_screen_20261018 import rules
        spec=self.specs[947];prefix=self.prefixes[947];case=prefix['proof']['case'];calls=[]
        with token_fixture(self.plan,spec,prefix) as (folder,plan,owner):
            state=[r.decode_training_snapshot(prefix['before'])]
            def fixture_call(observer,pool,*,context):
                ordinal=len(calls)+2;calls.append(context)
                old=c.read(c.resolve(prefix['replay_candidates'][-1]['source']))
                clock=dict(old,request_id=f'request-{ordinal:08d}')
                if len(calls)<=2:
                    choices=[]
                    for action in rules.CorrectedEnv().legal_actions(state[0]):
                        encoded=rules.serialize_action(action)
                        if encoded['action_type']=='PASS':continue
                        after=rules.CorrectedEnv().step(state[0],action)
                        if not after.terminal:choices.append((encoded,after))
                    self.assertTrue(choices);action,state[0]=choices[0]
                    value=dict(action=action,synthetic_model_free_fixture=True)
                    raw=dict(clock,result=adapters.pack_result(value));decoded=dict(clock,result=value)
                else:
                    raw=dict(clock,result=None,status='timeout',accepted=False,receipt_elapsed_seconds=None,
                        received_before_deadline=False,elapsed_seconds=120.,detail='Synthetic qualification timeout')
                    decoded=raw
                path=folder.parents[2]/f'live/services/life_0000/transport/request-{ordinal:08d}.json'
                return dict(clock=decoded,source=c.save(path,raw))
            # Only fabricated new network packets bypass model-output validation.
            # Original prefix validation and independent corrected transitions stay active.
            with patch.object(qualification,'validate_live_result',return_value=True):
                result=arena.play_game(folder,plan,spec,fixture_call,lambda:None,recovery_case=case)
            rows=list(verifier.journal_rows(c.artifact(folder/'events.jsonl.gz')))
            dispatches=[row for row in rows if row['kind']=='dispatch']
            self.assertEqual([x['data']['attempt'] for x in dispatches],[2,1,1])
            self.assertEqual([x['data']['ply'] for x in dispatches],[13,14,15])
            self.assertEqual(result['plies'],16);self.assertEqual(result['failed_decisions'],1)
            self.assertEqual(len(result['prefix_decision_sources']),13)
            self.assertEqual(len(result['new_decision_sources']),3)
            self.assertEqual(len(result['replay_candidates']),15)
            self.assertEqual(len(list((c.OUT/'retry_tokens').iterdir())),1)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',default='run01');args=parser.parse_args()
    from tools.future_training_rules_20261021 import verify_runtime_sources
    sources=verify_runtime_sources();started=time.monotonic()
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(RecoveryGameTests))
    report=dict(status='passed' if result.wasSuccessful() else 'failed',tests=result.testsRun,
        failures=len(result.failures),errors=len(result.errors),models=0,games=0,
        elapsed_seconds=time.monotonic()-started,runtime_sources=sources,
        sources=[c.artifact(Path(p)) for p in (__file__,r.__file__,arena.__file__,verifier.__file__)])
    c.save(c.PREP/'recovery_game_tests'/args.run/'result.json',report)
    raise SystemExit(0 if result.wasSuccessful() else 1)
