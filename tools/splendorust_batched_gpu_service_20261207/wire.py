"""Small binary pipe messages between game hosts and the GPU service. Strict decoding.

host -> service   R: rows ready  [(slot, seq), ...]     B: host finished
service -> host   Y: ready (route identity JSON)        D: batch done [(slot, seq, position), ...]
                  F: service failed (reason text)
"""
from __future__ import annotations

import json
import struct

from .common import require, canonical

_COUNT = struct.Struct("<H")
_REQ = struct.Struct("<IQ")
_DONE_HEAD = struct.Struct("<QH")
_DONE = struct.Struct("<IQH")
MAX_ENTRIES = 4096


def _entries(payload, head, item, name):
    require(len(payload) >= head.size, name + " header")
    values = head.unpack_from(payload, 0)
    count = values[-1]
    require(0 < count <= MAX_ENTRIES and len(payload) == head.size + count * item.size, name + " length")
    return values[:-1], [item.unpack_from(payload, head.size + i * item.size) for i in range(count)]


def encode_requests(items):
    require(0 < len(items) <= MAX_ENTRIES, "request count")
    return b"R" + _COUNT.pack(len(items)) + b"".join(_REQ.pack(slot, seq) for slot, seq in items)


def encode_bye():
    return b"B"


def encode_ready(identity):
    return b"Y" + canonical(identity).encode()


def encode_done(batch_id, entries):
    require(0 < len(entries) <= MAX_ENTRIES, "reply count")
    return b"D" + _DONE_HEAD.pack(batch_id, len(entries)) + b"".join(_DONE.pack(*e) for e in entries)


def encode_failure(reason):
    return b"F" + str(reason)[:2000].encode("utf-8", "replace")


def decode(message):
    """-> (kind, value). Raises ValueError on anything malformed."""
    require(type(message) is bytes and message, "empty message")
    tag, payload = message[:1], message[1:]
    if tag == b"R":
        _, items = _entries(payload, _COUNT, _REQ, "request")
        return "requests", items
    if tag == b"B":
        require(not payload, "bye length")
        return "bye", None
    if tag == b"Y":
        identity = json.loads(payload.decode("utf-8"))
        require(type(identity) is dict, "ready identity")
        return "ready", identity
    if tag == b"D":
        (batch_id,), entries = _entries(payload, _DONE_HEAD, _DONE, "reply")
        return "done", (batch_id, entries)
    if tag == b"F":
        return "failure", payload.decode("utf-8", "replace")
    raise ValueError("BATCHED_GPU_SERVICE: unknown message tag")
