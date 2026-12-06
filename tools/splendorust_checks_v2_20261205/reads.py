"""A0: the frozen R2 read helpers without the oversized read request.

Equivalents of two frozen helpers in tools/splendorust_cycle2_live_recovery_20261201:
- common.py `read` (line 83), used by every check through `c.read`/`c.read_bound`;
- shared_records.py `_read_bound` (line 66), used by compaction and the service audit.

Both frozen helpers call `stream.read(256*MiB+1)`. On this Windows machine one such
call costs about 46 ms of kernel CPU whatever the file's size (Step 0 of
docs/engineering/splendorust_check_overhead_brief_20261205.md). The equivalents here
ask for the open file's size plus one byte, then confirm end of file with a small
read, and continue in chunks only if more data arrives. They return exactly the bytes
the frozen single call returns: everything up to end of file, or the first cap+1
bytes. Everything else is unchanged and done by the frozen code itself: path checks,
the 256 MiB cap and its rejection, gzip detection, strict JSON decoding, descriptor
checks, and hashing exactly the bytes that are decoded.

`bind_r2()` installs the two equivalents into the frozen R2 namespace in the current
process only, after checking the frozen files are byte-identical to the reviewed ones.
It is the vehicle for qualifying A0 on saved R2 evidence. No frozen file is edited.
"""
import gzip
import hashlib
import importlib
import io
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FROZEN = 'tools.splendorust_cycle2_live_recovery_20261201'
FROZEN_FOLDER = ROOT / 'tools/splendorust_cycle2_live_recovery_20261201'
# Byte hashes of the frozen modules whose helpers are replaced (working-tree bytes,
# as imported and as hashed by the frozen stage validation).
PINNED = {
    'common.py': '34ed7fb78707be9bb63830230da379df77ce449dc6df80fcc24e662bca034685',
    'shared_records.py': 'e500377ec785cb253c20bc9ba486c840d5caed62dfa446b6d43e8a844d9209d9',
}
MiB = 1024 ** 2
CAP = 256 * MiB             # frozen: common.read and shared_records.MAX_JSON
SMALL = 64 * 1024           # end-of-file confirmation and unknown-size start
LARGE = MiB                 # continuation chunk if a stream keeps delivering


class A0Error(RuntimeError):
    """Refusal to bind or misuse of the helpers; never raised for evidence content."""


def read_capped(stream, limit, size_hint=None):
    """Return exactly what `stream.read(limit)` returns, without one huge request.

    `stream` is a blocking binary reader (an open file or a gzip reader), whose
    `read(n)` returns n bytes, or fewer only at end of stream. The loop still stops
    only on an empty read or at `limit`, so it never relies on short reads.
    `size_hint` (the size from the open descriptor) only sizes the first request:
    a wrong or stale hint changes the number of calls, never the bytes returned.
    """
    if type(limit) is not int or limit <= 0:
        raise A0Error('limit must be a positive int')
    if type(size_hint) is int and size_hint >= 0:
        request = min(limit, size_hint + 1)
    else:
        request = min(limit, SMALL)
    parts, total = [], 0
    while total < limit:
        data = stream.read(min(request, limit - total))
        if not data:
            break
        parts.append(data)
        total += len(data)
        request = SMALL if len(data) < request else LARGE
    return b''.join(parts)


def read(c, path):
    """A0 equivalent of frozen common.read(path); `c` is the frozen common module."""
    path = c.normalized(path)
    with path.open('rb') as stream:
        compressed = stream.read(2) == b'\x1f\x8b'
    with (gzip.open(path, 'rb') if compressed else path.open('rb')) as stream:
        hint = None if compressed else os.fstat(stream.fileno()).st_size
        raw = read_capped(stream, CAP + 1, hint)
    return c.decode_bytes(raw)


def read_bound_record(c, shared_records, item, boundary):
    """A0 equivalent of frozen shared_records._read_bound(item, boundary)."""
    boundary(); shared_records._descriptor(item)
    c.require(0 < item['bytes'] <= shared_records.MAX_JSON, 'Bounded retained JSON artifact')
    with c.resolve(item).open('rb') as stream:
        physical = read_capped(stream, shared_records.MAX_JSON + 1, os.fstat(stream.fileno()).st_size)
    c.require(len(physical) == item['bytes'] and hashlib.sha256(physical).hexdigest() == item['sha256'],
              'Changed retained shared-record input: ' + item['path'])
    if physical.startswith(b'\x1f\x8b'):
        with gzip.GzipFile(fileobj=io.BytesIO(physical), mode='rb') as stream:
            raw = read_capped(stream, shared_records.MAX_JSON + 1)
    else:
        raw = physical
    return c.decode_bytes(raw), raw


def _sha256(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class Binding:
    """The A0 helpers installed in the frozen R2 namespace of this process."""
    active = None

    def __init__(self, common, shared_records, original):
        self.common, self.shared_records, self.original = common, shared_records, original

    def unbind(self):
        if Binding.active is not self:
            raise A0Error('binding is not active')
        self.common.read = self.original['read']
        self.shared_records._read_bound = self.original['_read_bound']
        Binding.active = None


def bind_r2(pinned=PINNED):
    """Install A0 into the frozen R2 namespace of this process, or refuse.

    Refuses unless the frozen files are byte-identical to the pinned ones, the two
    helpers are still the frozen originals, and the caps agree. Every frozen caller
    reaches the helpers through the module attribute (`c.read`, `common.read`'s
    module global, `shared_records._read_bound`), so rebinding covers all of them.
    """
    if Binding.active is not None:
        raise A0Error('A0 is already bound in this process')
    for name, expected in pinned.items():
        if _sha256(FROZEN_FOLDER / name) != expected:
            raise A0Error('frozen file differs from the reviewed bytes: ' + name)
    common = importlib.import_module(FROZEN + '.common')
    shared_records = importlib.import_module(FROZEN + '.shared_records')
    for module in (common, shared_records):
        if Path(module.__file__).resolve() != (FROZEN_FOLDER / Path(module.__file__).name).resolve():
            raise A0Error('frozen module imported from an unexpected file: ' + module.__file__)
    original = dict(read=common.read, _read_bound=shared_records._read_bound)
    for name, fn in original.items():
        owner = common if name == 'read' else shared_records
        if getattr(fn, '__module__', None) != owner.__name__ or fn.__qualname__ != name:
            raise A0Error('frozen helper is not the original: ' + name)
    if common.MiB != MiB or shared_records.MAX_JSON != CAP:
        raise A0Error('frozen cap differs')

    def a0_read(path):
        """A0 replacement for the frozen common.read (see reads.read)."""
        return read(common, path)

    def a0_read_bound(item, boundary):
        """A0 replacement for the frozen shared_records._read_bound (see reads.read_bound_record)."""
        return read_bound_record(common, shared_records, item, boundary)

    common.read = a0_read
    shared_records._read_bound = a0_read_bound
    Binding.active = Binding(common, shared_records, original)
    return Binding.active
