"""Native-boundary counterexamples; no operating-system process is terminated."""
from copy import deepcopy
import unittest
from unittest.mock import patch
from . import retirement_v2 as r


class FakeKernel:
    def __init__(self):
        self.parents={14652:10,30892:14652,32096:30892,100:32096,101:100}
        self.created={pid:1700000000.+pid for pid in self.parents}
        self.counts={pid:1 for pid in self.parents};self.live=set(self.parents)
        self.killed=[];self.closed=[];self.reuse=None;self.extra=False;self.wait_fail=False;self.added_thread=False;self.suspended=[];self.suspend_fails=False
    def open(self,pid):return ('retained',pid)
    def close(self,handle):self.closed.append(handle)
    def alive(self,handle):return handle[1] in self.live
    def identity(self,handle):
        pid=handle[1];created=self.created[pid]+(1 if self.reuse==pid else 0)
        return dict(pid=pid,created=created,creation_filetime=int(created*1e7)+r.EPOCH,parent_pid=self.parents[pid],cpu_seconds=1.)
    def threads(self,handle):
        rows=[dict(tid=handle[1]+1,query_status=0,suspend_count=self.counts[handle[1]])]
        if self.added_thread and handle[1]==100:
            rows.append(dict(tid=9999,query_status=0,suspend_count=int(100 in self.suspended)))
        return rows
    def snapshot(self):return dict(self.parents,**{}) if not self.extra else {**self.parents,999:100}
    def terminate(self,handle):self.killed.append(handle);self.live.remove(handle[1])
    def suspend(self,handle):
        if not self.suspend_fails:self.suspended.append(handle[1]);self.counts[handle[1]]+=1
    def wait(self,handle,seconds):
        if self.wait_fail:raise ValueError('Injected actual wait failure')


def fixture():
    api=FakeKernel();ids=[dict(pid=pid,created=api.created[pid]) for pid in api.parents]
    native=dict(processes=[dict(**row,threads=api.threads(('retained',row['pid']))) for row in ids])
    return api,ids,native


class RetirementTests(unittest.TestCase):
    def test_read_only_default_never_terminates(self):
        api,ids,native=fixture();result=r.operate(api,ids,native)
        self.assertEqual(result['status'],'read_only_preflight_passed');self.assertFalse(api.killed)
        self.assertEqual(len(api.closed),len(ids))
    def test_exact_handles_descendants_before_three_supervisors(self):
        api,ids,native=fixture();result=r.operate(api,ids,native,execute=True)
        self.assertEqual([x[1] for x in api.killed],[101,100,32096,30892,14652])
        self.assertEqual(result['status'],'forced_retirement_passed');self.assertFalse(result['clean_exit_claimed'])
    def test_pid_reuse_rejects_all_termination(self):
        api,ids,native=fixture();api.reuse=101
        with self.assertRaisesRegex(ValueError,'PID reuse'):r.operate(api,ids,native,execute=True)
        self.assertFalse(api.killed);self.assertEqual(len(api.closed),len(ids))
    def test_unsuspended_thread_rejects_all_termination(self):
        api,ids,native=fixture();api.counts[101]=0
        with self.assertRaisesRegex(ValueError,'present and suspended'):r.operate(api,ids,native,execute=True)
        self.assertFalse(api.killed)
        self.assertFalse(api.suspended)
    def test_new_unsuspended_thread_is_disclosed_then_re_suspended(self):
        api,ids,native=fixture();api.added_thread=True;records=[]
        result=r.operate(api,ids,native,execute=True,publish=lambda name,value:records.append((name,value)))
        self.assertEqual(result['status'],'forced_retirement_passed');self.assertEqual(len(api.suspended),len(ids))
        self.assertEqual(next(value for name,value in records if name=='preflight')['rows'][0]['new_threads'][0]['suspend_count'],0)
        self.assertEqual(next(value for name,value in records if name=='resuspended')['status'],'all_current_threads_suspended')
    def test_failed_resuspension_never_terminates(self):
        api,ids,native=fixture();api.added_thread=True;api.suspend_fails=True
        with self.assertRaisesRegex(ValueError,'after exact-handle'):r.operate(api,ids,native,execute=True)
        self.assertFalse(api.killed)
    def test_readonly_new_thread_capture_does_not_resuspend(self):
        api,ids,native=fixture();api.added_thread=True;result=r.operate(api,ids,native)
        self.assertEqual(result['extra_threads'],1);self.assertTrue(result['resuspension_required_before_retirement'])
        self.assertFalse(api.suspended);self.assertFalse(api.killed)
    def test_extra_scope_rejects_all_termination(self):
        api,ids,native=fixture();api.extra=True
        with self.assertRaisesRegex(ValueError,'additional child'):r.operate(api,ids,native,execute=True)
        self.assertFalse(api.killed)
    def test_changed_thread_inventory_rejects_all_termination(self):
        api,ids,native=fixture();native['processes'][0]['threads'][0]['tid']+=1000
        with self.assertRaises(ValueError):r.operate(api,ids,native,execute=True)
        self.assertFalse(api.killed)
    def test_changed_preservation_before_kill_prevents_execution(self):
        api,ids,native=fixture()
        def fail():raise ValueError('Changed saved artifact')
        with self.assertRaisesRegex(ValueError,'artifact'):r.operate(api,ids,native,execute=True,before=fail)
        self.assertFalse(api.killed)
    def test_wait_failure_is_not_reported_success(self):
        api,ids,native=fixture();api.wait_fail=True;events=[]
        with self.assertRaisesRegex(ValueError,'wait failure'):
            r.operate(api,ids,native,execute=True,publish=lambda name,value:events.append((name,value)))
        self.assertEqual(events[-1][0],'failure');self.assertEqual(events[-1][1]['status'],'forced_retirement_incomplete')
        self.assertEqual(len(api.killed),1)
    def test_preservation_after_termination_must_match(self):
        api,ids,native=fixture()
        with self.assertRaisesRegex(ValueError,'unchanged after'):
            r.operate(api,ids,native,execute=True,before=lambda:'original',after=lambda:'changed')
    def test_wrong_full_preservation_receipt_rejected(self):
        proof=dict(status='passed',original_output=r.a.OUT.relative_to(r.a.ROOT).as_posix(),
            original_freeze_sha256=r.a.FREEZE_SHA,no_original_writes=True,models_run=0,games_run=0,
            inventory=dict(path=(r.a.PREP/'preservation/inventory.jsonl.gz').relative_to(r.a.ROOT).as_posix(),bytes=1,sha256='fake'))
        with patch.object(r.a,'verify') as verify:
            r.validate_full_preservation(proof);verify.assert_called_once_with(proof['inventory'])
            for key,value in [('original_output','outputs/unrelated'),('original_freeze_sha256','wrong'),('no_original_writes',False)]:
                changed=deepcopy(proof);changed[key]=value
                with self.assertRaises(ValueError):r.validate_full_preservation(changed)
            changed=deepcopy(proof);changed['inventory']['path']='outputs/unrelated/inventory.jsonl.gz'
            with self.assertRaises(ValueError):r.validate_full_preservation(changed)


if __name__=='__main__':unittest.main()
