"""In-process fault views for end-to-end counterexamples on saved evidence (test harness only).

Saved evidence is never modified. A fault view makes one chosen file look different to
this process only:
- disk_flip: every open of the file for reading (hashing and parsing alike) sees a copy
  with one byte changed, as if the byte were flipped on disk;
- parse_flip: only the A0 read sees the changed byte; hashing sees the original, as if
  the file changed between hash and parse;
- swap: every open sees another file's bytes (two moves swapped);
- missing: every open of the file for reading fails with FileNotFoundError;
- extra: the file's folder lists one more, nonexistent entry.
The changed copy is written inside the run's own output folder.
"""
import builtins
import io
import os
import pathlib
from pathlib import Path

KINDS = ('disk_flip', 'parse_flip', 'swap', 'missing', 'extra')


def _key(value):
    try:
        return os.path.normcase(os.path.abspath(os.fsdecode(value)))
    except (TypeError, ValueError):
        return None


def _flip(data):
    if not data:
        raise ValueError('cannot flip an empty file')
    position = len(data) // 2
    # Change a digit or letter to another of the same kind where possible, so the fault
    # is not trivially a JSON syntax error; otherwise flip the lowest bit.
    byte = data[position]
    if 0x30 <= byte <= 0x39:
        new = 0x30 + (byte - 0x30 + 1) % 10
    elif 0x61 <= byte <= 0x7a:
        new = 0x61 + (byte - 0x61 + 1) % 26
    else:
        new = byte ^ 0x01
    return data[:position] + bytes([new]) + data[position + 1:], dict(position=position, old=byte, new=new)


class FaultView:
    def __init__(self, kind, target, folder, other=None):
        if kind not in KINDS:
            raise ValueError('unknown fault kind ' + kind)
        self.kind, self.target, self.other = kind, Path(target).absolute(), other
        self.detail = dict(kind=kind, target=str(self.target))
        self.hits = dict(open=0, iterdir=0, a0_read=0)
        self._open = builtins.open
        self._iterdir = pathlib.Path.iterdir
        self.copy = None
        if kind in ('disk_flip', 'parse_flip'):
            with self._open(self.target, 'rb') as stream:
                data = stream.read()
            if data.startswith(b'\x1f\x8b'):
                import gzip
                changed, where = _flip(gzip.decompress(data))
                changed = gzip.compress(changed, mtime=0)
            else:
                changed, where = _flip(data)
            self.detail.update(where)
            self.copy = Path(folder) / 'fault_copy.bin'
            with self._open(self.copy, 'xb') as stream:
                stream.write(changed)
        elif kind == 'swap':
            self.copy = Path(other).absolute()
            self.detail['other'] = str(self.copy)

    # ------------------------------------------------------------ installation
    def install(self, reads_module):
        view = self
        target_key = _key(self.target)

        def faulty_open(file, mode='r', *args, **kwargs):
            if isinstance(file, (str, bytes, os.PathLike)) and _key(file) == target_key and 'r' in mode \
                    and not any(ch in mode for ch in 'wax+'):
                view.hits['open'] += 1
                if view.kind == 'missing':
                    raise FileNotFoundError(2, 'fault view: missing file', str(file))
                if view.kind in ('disk_flip', 'swap'):
                    return view._open(view.copy, mode, *args, **kwargs)
            return view._open(file, mode, *args, **kwargs)

        def faulty_iterdir(path):
            entries = list(view._iterdir(path))
            if view.kind == 'extra' and _key(path) == _key(view.target.parent):
                view.hits['iterdir'] += 1
                entries.append(path / ('9' * len(view.target.stem) + view.target.suffix))
            return iter(entries)

        builtins.open = faulty_open
        io.open = faulty_open
        pathlib.Path.iterdir = faulty_iterdir
        if self.kind == 'parse_flip':
            original_read_capped = reads_module.read_capped

            def faulty_read_capped(stream, limit, size_hint=None):
                name = getattr(stream, 'name', None)
                if isinstance(name, (str, bytes, os.PathLike)) and _key(name) == target_key:
                    view.hits['a0_read'] += 1
                    import gzip
                    with view._open(view.copy, 'rb') as changed:
                        if isinstance(stream, gzip.GzipFile):
                            with gzip.GzipFile(fileobj=changed, mode='rb') as inner:
                                return original_read_capped(inner, limit, None)
                        return original_read_capped(changed, limit, os.fstat(changed.fileno()).st_size)
                return original_read_capped(stream, limit, size_hint)

            reads_module.read_capped = faulty_read_capped
        return self
