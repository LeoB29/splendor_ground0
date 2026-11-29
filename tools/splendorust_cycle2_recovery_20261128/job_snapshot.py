"""Bound retries of a transient Windows Job enumeration during worker shutdown."""

import time

from tools.splendorust_cycle2_collection_20261125_v3.service import JobKernel


UNSTABLE = "EXACT_JOB_OWNERSHIP: Job list did not stabilize within bounded retries"


def stable_members(read, handle, *, clock=time.monotonic, sleep=time.sleep):
    deadline = clock() + 0.5
    for attempt in range(12):
        try:
            return read(handle)
        except ValueError as exc:
            if str(exc) != UNSTABLE:
                raise
            remaining = deadline - clock()
            if attempt == 11 or remaining <= 0:
                raise
            sleep(min(0.025, remaining))
            if clock() >= deadline:
                raise


class RecoveryJobKernel(JobKernel):
    def members(self, job_handle):
        return stable_members(super().members, job_handle)
