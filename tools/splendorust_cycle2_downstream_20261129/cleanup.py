"""Bound forced retirement to one budget across all owned processes."""
import time

from tools.splendorust_cycle2_recovery_20261128.outer_custody import JobCustody
from tools.splendorust_cycle2_recovery_20261128.job_snapshot import RecoveryJobKernel
from tools.splendorust_collection4096_resume_20261118_v2 import ownership


def observe_job(job, observed):
    return ownership.observe_job(job, observed, api=RecoveryJobKernel())


# A clean (non-forced) exit proof waits only while owned processes are still exiting; 60 s rides out a
# disk stall so that a successful stage is not marked failed.
CLEAN_SECONDS = 60
# Every cleanup budget lasts at least this long from its creation, even after a deadline. Cleanup changes
# no result, and a zero budget would turn a recoverable stop into cleanup_errors that block recovery.
FLOOR_SECONDS = 30


class CleanupBudget:
    def __init__(self, boundary):
        start = time.monotonic()
        self.floor_end = start + FLOOR_SECONDS
        try:
            local = boundary.local
            self.wall = min(boundary.release["unix_deadline"], local["unix_start"] + local["seconds"])
            self.end = min(start + 300, boundary.release["monotonic_deadline"],
                           local["monotonic_start"] + local["seconds"])
        except (AttributeError, KeyError, TypeError):
            # Only test boundaries lack clocks; then the floor alone bounds cleanup.
            self.wall, self.end = time.time(), start

    def remaining(self):
        clocks = min(self.wall - time.time(), self.end - time.monotonic())
        return max(0., clocks, self.floor_end - time.monotonic())

    def retire(self, custody):
        custody.terminate()
        return custody.empty_proof(forced=True, timeout=self.remaining())


def close_lanes(custodies, jobs, processes, boundary, *, failed):
    """Always release every handle. Aggregate failures after visiting every lane."""
    budget = CleanupBudget(boundary)
    errors = []
    for custody in custodies:
        try:
            if failed:
                budget.retire(custody)
        except Exception as exc:
            errors.append(exc)
        finally:
            try:
                custody.close()
            except Exception as exc:
                errors.append(exc)
    for job in jobs:
        try:
            job.close()
        except Exception as exc:
            errors.append(exc)
    for process in processes:
        try:
            if process.is_alive():
                process.terminate()
            process.join(budget.remaining())
            if process.is_alive():
                raise RuntimeError("Owned lane still alive after retirement")
        except Exception as exc:
            errors.append(exc)
    if errors:
        raise RuntimeError(f"Lane cleanup failed: {errors!r}") from errors[0]
