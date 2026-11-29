import math
import pytest
from tools.splendorust_live4096_progress_cooldown_20261123.cooldown import CompletionCooldown


class Clock:
    def __init__(self, now=0.0): self.now=now
    def __call__(self): return self.now
    def advance(self, seconds): self.now+=seconds


@pytest.mark.parametrize('latency',[0,.001,4.38,5.,35.5333383,120.])
def test_first_success_uses_completion_not_start(latency):
    clock=Clock(11);cooldown=CompletionCooldown(clock=clock);calls=[]
    def publish(): calls.append(clock());clock.advance(latency)
    assert cooldown.publish_if_due(publish) is True
    assert cooldown.last_completed==11+latency
    assert cooldown.publish_if_due(publish) is False
    assert calls==[11]
    clock.advance(4.999)
    assert cooldown.publish_if_due(publish) is False
    clock.advance(.00101)
    assert cooldown.publish_if_due(publish) is True
    assert len(calls)==2


def test_saved_latency_feedback_reproduced_and_removed_without_sleep():
    latency=35.5333383
    clock=Clock();last=-math.inf;old_writes=0
    for _ in range(10):
        if clock()-last>=5:
            last=clock();clock.advance(latency);old_writes+=1
        clock.advance(.0005)  # Observed source operations were submillisecond.
    assert old_writes==10
    clock=Clock();cooldown=CompletionCooldown(clock=clock);new_writes=[]
    def publish(): new_writes.append(clock());clock.advance(latency)
    for _ in range(10):
        cooldown.publish_if_due(publish);clock.advance(.0005)
    assert len(new_writes)==1
    assert clock()<36


def test_exact_completion_interval_boundary():
    clock=Clock();cooldown=CompletionCooldown(clock=clock);calls=[]
    assert cooldown.publish_if_due(lambda:calls.append(clock()))
    clock.advance(5)
    assert cooldown.publish_if_due(lambda:calls.append(clock()))
    assert calls==[0,5]


@pytest.mark.parametrize('exception',[OSError('durability failed'),ValueError('bad status'),TimeoutError('mutex timeout')])
def test_publication_failure_is_not_suppressed_or_retried(exception):
    clock=Clock();cooldown=CompletionCooldown(clock=clock);calls=[]
    def bad():calls.append(1);clock.advance(35);raise exception
    with pytest.raises(type(exception),match=str(exception)):
        cooldown.publish_if_due(bad)
    assert calls==[1] and cooldown.last_completed==-math.inf


def test_failed_later_publication_retains_last_success():
    clock=Clock();cooldown=CompletionCooldown(clock=clock)
    cooldown.publish_if_due(lambda:clock.advance(35))
    clock.advance(5)
    def bad():clock.advance(4);raise OSError('failed')
    with pytest.raises(OSError):cooldown.publish_if_due(bad)
    assert cooldown.last_completed==35


def test_resource_cadence_and_all_per_call_checks_are_independent():
    clock=Clock();cooldown=CompletionCooldown(clock=clock)
    resource_last=-math.inf;resources=[];published=[];per_call=[]
    def boundary():
        nonlocal resource_last
        # Same original unconditional clock/owner/stop checks on EVERY call.
        per_call.append(('clock','owner','stop',clock()))
        if clock()-resource_last>=5:
            resource_last=clock();resources.append(clock())
            def publish():published.append(clock());clock.advance(35)
            cooldown.publish_if_due(publish)
    boundary()             # resource0; durable publication finishes35
    boundary()             # resource35 still occurs immediately, no publication
    boundary()             # all per-call checks still happen
    clock.advance(4.999);boundary()
    clock.advance(.00101);boundary()  # resource40; publication completes75
    boundary()             # resource75; no publication
    assert len(per_call)==6 and all(x[:3]==('clock','owner','stop') for x in per_call)
    assert resources==pytest.approx([0,35,40.00001,75.00001])
    assert published==pytest.approx([0,40.00001])


def test_original_deadline_can_expire_during_slow_publication_and_is_not_reset():
    clock=Clock();cooldown=CompletionCooldown(clock=clock);deadline=20;model_calls=[]
    def boundary():
        if clock()>=deadline:raise TimeoutError('original deadline')
        cooldown.publish_if_due(lambda:clock.advance(35))
    boundary()
    with pytest.raises(TimeoutError,match='original deadline'):
        boundary();model_calls.append('would dispatch')
    assert model_calls==[] and deadline==20


@pytest.mark.parametrize('interval',[0,-1,float('inf'),float('nan'),True,'5'])
def test_invalid_interval_rejects(interval):
    with pytest.raises(ValueError):CompletionCooldown(interval_seconds=interval)
