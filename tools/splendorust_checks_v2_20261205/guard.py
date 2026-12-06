"""Read-only guard for qualification processes (audit hook; adapted from the Step 0 probe).

Once installed in a process:
- any write, create, rename, delete or link under the repository outside the run's new
  output root raises (saved evidence and frozen packages are only read);
- opening any coordinator.sqlite, or any sqlite access at all, raises.
The null device is allowed (subprocess uses it for stdin).
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_OUT = None
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
_MUTATING = ('os.remove', 'os.rmdir', 'os.mkdir', 'os.truncate', 'os.chmod', 'os.utime', 'os.link', 'os.symlink',
             'shutil.rmtree', 'shutil.copyfile', 'shutil.copytree', 'shutil.move', 'shutil.chown')


class GuardError(PermissionError):
    pass


def _path_of(value):
    if isinstance(value, (str, bytes, os.PathLike)):
        try:
            return Path(os.fsdecode(value)).absolute()
        except (TypeError, ValueError):
            return None
    return None


def _guard_write(value, event):
    if isinstance(value, (str, bytes)) and os.fsdecode(value).lower() in (os.devnull.lower(), 'nul'):
        return
    path = _path_of(value)
    if path is None:
        return
    if path.is_relative_to(ROOT) and not (_OUT is not None and path.is_relative_to(_OUT)):
        raise GuardError(f'read-only guard: {event} {path}')


def _hook(event, args):
    if event == 'open':
        path = _path_of(args[0])
        if path is not None and 'coordinator.sqlite' in path.name.lower():
            raise GuardError(f'guard: coordinator.sqlite is never opened ({path})')
        mode, flags = args[1], args[2]
        writing = (isinstance(mode, str) and any(ch in mode for ch in 'wax+')) or \
                  (mode is None and isinstance(flags, int) and flags & _WRITE_FLAGS)
        if writing:
            _guard_write(args[0], event)
    elif event.startswith('sqlite3'):
        raise GuardError('guard: no sqlite access')
    elif event in _MUTATING:
        _guard_write(args[0], event)
    elif event == 'os.rename' or event == 'os.replace':
        _guard_write(args[0], event); _guard_write(args[1], event)


def install(out):
    """Install the guard for this process; `out` must be a folder under outputs/."""
    global _OUT
    out = Path(out).absolute()
    if not out.is_relative_to(ROOT / 'outputs') or out == ROOT / 'outputs':
        raise GuardError('output root must be a folder under outputs/')
    if _OUT is not None:
        if _OUT != out:
            raise GuardError('guard already installed for another root')
        return
    _OUT = out
    sys.addaudithook(_hook)


def save_json(path, value):
    """Exclusive JSON write inside the guarded output root."""
    path = Path(path).absolute()
    if _OUT is None or not path.is_relative_to(_OUT):
        raise GuardError('writes only inside the guarded output root')
    with open(path, 'x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=1, sort_keys=True, default=str)
        stream.flush(); os.fsync(stream.fileno())
    return path
