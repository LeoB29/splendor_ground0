"""Cycle-3 launch aid (not part of any frozen stage; runbook step 6a). Read-only probe: can this shell start a child that is outside every Windows Job?

Starts one child python with CREATE_BREAKAWAY_FROM_JOB; the child reports IsProcessInJob(self, any job).
Writes nothing, changes no settings. Exit 0 = a breakaway child is outside all Jobs (launch-capable).
"""
import ctypes
import subprocess
import sys

CHILD = ("import ctypes;k=ctypes.windll.kernel32;r=ctypes.c_int();"
         "k.IsProcessInJob(ctypes.c_void_p(k.GetCurrentProcess()),None,ctypes.byref(r));print(int(r.value))")


def in_job_self():
    k = ctypes.windll.kernel32
    r = ctypes.c_int()
    k.IsProcessInJob(ctypes.c_void_p(k.GetCurrentProcess()), None, ctypes.byref(r))
    return bool(r.value)


def main():
    print('this_shell_python_in_job', in_job_self())
    try:
        out = subprocess.run([sys.executable, '-I', '-B', '-c', CHILD], capture_output=True, text=True, timeout=30,
                             creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
                             | subprocess.CREATE_BREAKAWAY_FROM_JOB)  # launch.py:132 flags, minus CREATE_SUSPENDED
    except OSError as error:
        print('breakaway_child', 'REFUSED', error)
        return 2
    child_in_job = out.stdout.strip()
    print('breakaway_child_in_any_job', child_in_job, out.stderr.strip()[:200])
    return 0 if child_in_job == '0' else 1


if __name__ == '__main__':
    sys.exit(main())
