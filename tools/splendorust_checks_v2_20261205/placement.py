"""Place check work on performance cores (Step 0 finding D2 of the check-overhead brief).

Efficiency cores ran the checks 1.2-1.9 times slower; Windows power throttling made no
difference. Cores are discovered from Windows CPU-set information (highest efficiency
class = performance cores), never assumed. This module only sets the affinity of the
calling process; it changes no system setting.

A future live package that adopts A0 must still name its check CPUs in a new stage
contract (the frozen R2 contract allows only CPU 8 for check modes).
"""
import ctypes
from ctypes import wintypes


class PlacementError(RuntimeError):
    pass


def cpu_sets():
    """Rows of logical CPU id, core index and efficiency class, from GetSystemCpuSetInformation."""
    k32 = ctypes.WinDLL('kernel32', use_last_error=True)
    fn = k32.GetSystemCpuSetInformation
    fn.argtypes = [ctypes.c_void_p, wintypes.ULONG, ctypes.POINTER(wintypes.ULONG), wintypes.HANDLE, wintypes.ULONG]
    fn.restype = wintypes.BOOL
    need = wintypes.ULONG(0)
    fn(None, 0, ctypes.byref(need), None, 0)
    buf = ctypes.create_string_buffer(need.value)
    if not fn(buf, need, ctypes.byref(need), None, 0):
        raise PlacementError('GetSystemCpuSetInformation failed: %d' % ctypes.get_last_error())
    raw, offset, rows = buf.raw[:need.value], 0, []
    while offset < len(raw):
        size = int.from_bytes(raw[offset:offset + 4], 'little')
        kind = int.from_bytes(raw[offset + 4:offset + 8], 'little')
        if size <= 0:
            break
        if kind == 0:
            b = raw[offset:offset + size]
            rows.append(dict(id=int.from_bytes(b[8:12], 'little'), group=int.from_bytes(b[12:14], 'little'),
                             logical=b[14], core=b[15], efficiency_class=b[18]))
        offset += size
    if not rows:
        raise PlacementError('no CPU-set rows')
    return rows


def performance_cpus(rows=None):
    """Logical CPUs (processor-group 0 numbering) of the highest efficiency class."""
    rows = cpu_sets() if rows is None else rows
    if any(r['group'] != 0 for r in rows):
        raise PlacementError('more than one processor group; placement not qualified')
    best = max(r['efficiency_class'] for r in rows)
    cpus = sorted(r['logical'] for r in rows if r['efficiency_class'] == best)
    if not cpus:
        raise PlacementError('could not identify performance cores')
    return cpus


def performance_cores(rows=None):
    """One logical CPU (the lowest) per physical performance core."""
    rows = cpu_sets() if rows is None else rows
    chosen = set(performance_cpus(rows))
    first = {}
    for r in rows:
        if r['logical'] in chosen:
            first[r['core']] = min(first.get(r['core'], r['logical']), r['logical'])
    return sorted(first.values())


def pin(cpus, psutil):
    """Pin the calling process to the given performance CPUs, or refuse."""
    allowed = set(performance_cpus())
    cpus = sorted(set(cpus))
    if not cpus or not set(cpus) <= allowed:
        raise PlacementError(f'check work only on performance cores {sorted(allowed)}, not {cpus}')
    process = psutil.Process()
    process.cpu_affinity(cpus)
    if sorted(process.cpu_affinity()) != cpus:
        raise PlacementError('affinity not applied')
    return cpus
