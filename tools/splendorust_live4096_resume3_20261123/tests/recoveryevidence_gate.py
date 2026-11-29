"""Saved-receipt and source-partition counterexamples; no model calls."""
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch
from tools.splendorust_live4096_resume3_20261123 import common as c,acceptance
from tools.splendorust_live4096_resume3_20261123 import recovery_evidence_gate as g
from tools.splendorust_live4096_resume3_20261123 import inherited_checkpoints as h


class RecoveryEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.original={'path':'original','bytes':1,'sha256':'a'*64}
        self.recovery=dict(original_plan=self.original,raw_audit={'raw':1},preservation={'preserve':1})
        self.complete=dict(status='passed',freeze=self.original,games_verified=144,decisions_verified=8000,
            completed_game_indices=list(range(800,944)),game_proofs=[{}]*144,models_run=0,new_games_run=0,original_evidence_untouched=True)
        self.prefix=dict(status='passed',freeze=self.original,raw_audit=self.recovery['raw_audit'],completed_prefix_decisions=92,
            unfinished_games=4,prefix_proofs=[{}]*4,completed_games_crosschecked=144,completed_sources_count=8000,
            models_run=0,new_games_run=0,original_evidence_untouched=True)
        self.services=dict(status='passed',original_plan=self.original,raw_audit=self.recovery['raw_audit'],preservation=self.recovery['preservation'],
            service_proofs=[{}]*4,accepted_decisions=8092,interrupted_requests=4,clean_old_service_exits_claimed=False,models_run=0,games_run=0)
        self.inherited=dict(status='passed_qualified_checkpoint_reuse',original_plan=self.original,preservation=self.recovery['preservation'],
            blocks=[0,1],games_reused=800,whole_game_replays_reused=8,no_new_game_or_model=True,prior_root_clean_exit_claimed=False,
            stage_proofs=[{},{}],replay_proofs=[{},{}],looks=[{},{}])

    def validate(self,**changes):
        values=dict(completed=self.complete,prefix=self.prefix,services=self.services,inherited=self.inherited,recovery=self.recovery)
        values.update(changes);return g.validate_headers(**values)

    def test_exact_three_populations_required(self):
        self.validate()
        for name,field,value in [('completed','games_verified',143),('completed','decisions_verified',7999),
            ('prefix','completed_prefix_decisions',91),('services','accepted_decisions',8091),('inherited','games_reused',799)]:
            old=getattr(self,{'completed':'complete'}.get(name,name));bad=deepcopy(old);bad[field]=value
            with self.subTest(name=name,field=field),self.assertRaises(ValueError):self.validate(**{name:bad})

    def test_old_clean_exits_cannot_be_invented(self):
        for name,field in [('services','clean_old_service_exits_claimed'),('inherited','prior_root_clean_exit_claimed')]:
            bad=deepcopy(getattr(self,name));bad[field]=True
            with self.subTest(name=name),self.assertRaises(ValueError):self.validate(**{name:bad})

    def test_complete_stage_replay_look_set_required(self):
        for field in ['stage_proofs','replay_proofs','looks']:
            bad=deepcopy(self.inherited);bad[field]=bad[field][:1]
            with self.subTest(field=field),self.assertRaises(ValueError):self.validate(inherited=bad)
        bad=deepcopy(self.inherited);bad['blocks']=[1,2]
        with self.assertRaises(ValueError):self.validate(inherited=bad)

    def test_source_partition_preserves92_prefix_and144_whole_games(self):
        records=[dict(source={'path':f'current-{i:05d}'}) for i in range(8092)]
        completed=[x['source']['path'] for x in records[:8000]];prefix=[x['source']['path'] for x in records[8000:]]
        self.assertEqual(len(g.validate_partition(records,prefix,completed,['ancestor'])),8092)
        mutations=[(records[:-1],prefix,completed,['ancestor']),
            (records,prefix[:-1],completed,['ancestor']),
            (records,prefix,completed[:-1]+[prefix[0]],['ancestor']),
            (records,prefix,completed,[completed[0]]),
            (records,prefix,completed,['ancestor','ancestor'])]
        for args in mutations:
            with self.assertRaises(ValueError):g.validate_partition(*args)

    def test_qualification_cannot_consume_pending_retries_or_new_games(self):
        plan={'phase':'qualification'}
        summary=dict(schema='recovery_qualification_summary_v1',mode='recovery_qualification',plan={'fixture':1},
            original_pending_moves_executed=0,new_scientific_games=0,replayed_completed_games=4,reference='EF8A')
        for changes in [dict(original_pending_moves_executed=1),dict(new_scientific_games=4,replayed_completed_games=0)]:
            with patch.object(acceptance,'read_bound',return_value=plan):
                with self.assertRaisesRegex(ValueError,'never consumes'):acceptance.verify_recovery_qualification(dict(summary,**changes),plan)


class SavedCheckpointReuseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=[]
        for block in (0,1):
            paths=[c.ORIGINAL_OUT/f'blocks/b{block:02d}/stage_receipt.json',
                c.ORIGINAL_OUT/f'replays/b{block:02d}/serial_stage_receipt.json',c.ORIGINAL_OUT/f'looks/look{(block+1)*200:04d}.json']
            items=[c.artifact(x) for x in paths];values=[c.read(x) for x in paths]
            cls.rows.append((items,values,block))

    def test_actual_completed_checkpoint_receipts(self):
        for items,values,block in self.rows:
            self.assertTrue(h.validate_checkpoint_receipt(*items,*values,block))

    def test_tampered_hash_rejected(self):
        item=deepcopy(self.rows[0][0][2]);item['sha256']='0'*64
        with self.assertRaises(ValueError):acceptance.read_bound(item)

    def test_earlier_stop_cannot_be_bypassed(self):
        items,values,block=self.rows[1];bad=deepcopy(values);bad[2]['analysis']['decision']['stop']=True
        with self.assertRaises(ValueError):h.validate_checkpoint_receipt(*items,*bad,block)

    def test_omitted_replay_or_game_rejected(self):
        items,values,block=self.rows[0]
        for target in ['replay','game']:
            bad=deepcopy(values)
            if target=='replay':bad[1]['request']['games']=bad[1]['request']['games'][:-1]
            else:bad[0]['ordered_games']=bad[0]['ordered_games'][:-1]
            with self.assertRaises(ValueError):h.validate_checkpoint_receipt(*items,*bad,block)

    def test_wrong_predecessor_binding_rejected(self):
        items,values,block=self.rows[0];bad=deepcopy(values)
        bad[2]['preceding_stage']=self.rows[1][0][0]
        with self.assertRaises(ValueError):h.validate_checkpoint_receipt(*items,*bad,block)

    def test_qualification_panel_cannot_reuse_wrong_generation_or_pending_moves(self):
        valid=[dict(spec=dict(game_index=i)) for i in range(800,804)]
        acceptance.validate_qualification_panel(valid)
        for indices in [range(4),[800,801,802,947],[800,800,802,803]]:
            with self.assertRaises(ValueError):
                acceptance.validate_qualification_panel([dict(spec=dict(game_index=i)) for i in indices])


if __name__=='__main__':unittest.main()
