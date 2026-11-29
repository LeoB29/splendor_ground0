"""Throttle only progress publication, measured from successful completion.

The caller must retain its existing publication lock, per-call original clock,
owner and stop checks, and independent resource-check timestamp/cadence. This
helper owns no thread, model, file, deadline or retry. It does not suppress a
publication exception or change the publisher's durability mechanism.
"""
import math
import time


class CompletionCooldown:
    def __init__(self, *, interval_seconds=5.0, clock=time.monotonic):
        if type(interval_seconds) not in (int, float) or not math.isfinite(interval_seconds) or interval_seconds <= 0:
            raise ValueError('Positive finite publication interval required')
        self.interval_seconds = interval_seconds
        self.clock = clock
        self.last_completed = -math.inf

    def publish_if_due(self, publish):
        """Call inside the caller's original lock; propagate all writer errors."""
        if self.clock() - self.last_completed < self.interval_seconds:
            return False
        publish()
        # A slow durable write must not make the next per-file guard eligible
        # for another write immediately. Do not update on failed publication.
        self.last_completed = self.clock()
        return True
