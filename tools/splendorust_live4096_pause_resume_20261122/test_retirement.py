"""Native-boundary counterexamples; no operating-system process is terminated."""
from copy import deepcopy
import unittest
from . import retirement as r


class FakeKernel:
    def __init__(self):
        self.parents={14652:10,30892:14652,32096:30892,100:32096,101:100}
        self.created={pid:1700000000.+pid for pid in self.parents}
        self.counts={pid:1 for pid in self.parents};self.live=set(self.parents)
        self.killed=[];self.closed=[];self.reuse=None;self.extra=False;self.wait_fail=False
    def open(self,pid):return ('retained',pid)
    def close(self,handle):self.closed.append(handle)
    def alive(self,handle):return handle[1] in self.live
    def identity(self,handle):
        pid=handle[1];created=self.created[pid]+(1 if self.reuse==pid else 0)
        return dict(pid=pid,created=created,creation_filetime=int(created*1e7)+r.EPOCH,parent_pid=self.parents[pid])
    def threads(self,handle):return [dict(tid=handle[1]+1,query_status=0,suspend_count=self.counts[handle[1]])]
    def snapshot(self):return dict(self.parents,**{}) if not self.extra else {**self.parents,999:100}
    def terminate(self,handle):self.killed.append(handle);self.live.remove(handle[1])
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
        with self.assertRaisesRegex(ValueError,'remains suspended'):r.operate(api,ids,native,execute=True)
        self.assertFalse(api.killed)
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


if __name__=='__main__':unittest.main()
