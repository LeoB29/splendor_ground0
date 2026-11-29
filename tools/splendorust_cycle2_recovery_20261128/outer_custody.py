"""Bounded enumeration retry only in the separately versioned outer supervisor.

All retained-handle ownership, birth, accounting, actual-exit and cleanup
predicates are inherited unchanged. Frozen collection/service workers retain
their original fail-closed supervision; this adapter never patches their globals.
"""
import psutil
from tools.splendorust_future_pause_20261122.service import JobCustody as OriginalJobCustody
from .job_snapshot import RecoveryJobKernel


class JobCustody(OriginalJobCustody):
    def __init__(self,job,*,api=None,process_factory=psutil.Process):
        super().__init__(job,api=RecoveryJobKernel() if api is None else api,process_factory=process_factory)
