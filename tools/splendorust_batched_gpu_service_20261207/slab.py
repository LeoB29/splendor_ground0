"""Shared memory: one input row (1,488 float32) and one output row (83 float32) per game slot.

A slot belongs to one game at a time and that game has at most one outstanding row, so the
pipe messages (request, then reply) order every read and write; there is no other locking.
"""
from __future__ import annotations

from multiprocessing import shared_memory

from .common import TOKENS, OUTPUTS, require

ROW_BYTES = TOKENS * 4
OUT_BYTES = OUTPUTS * 4


def slab_bytes(slots):
    return slots * (ROW_BYTES + OUT_BYTES)


class Slab:
    def __init__(self, shm, slots, owner):
        import numpy
        require(type(slots) is int and 0 < slots <= 4096, "slot count")
        require(shm.size >= slab_bytes(slots), "shared memory size")
        self.shm, self.slots, self.owner, self.name = shm, slots, owner, shm.name
        self.inputs = numpy.ndarray((slots, TOKENS), dtype="<f4", buffer=shm.buf, offset=0)
        self.outputs = numpy.ndarray((slots, OUTPUTS), dtype="<f4", buffer=shm.buf, offset=slots * ROW_BYTES)

    @classmethod
    def create(cls, slots):
        shm = shared_memory.SharedMemory(create=True, size=slab_bytes(slots))
        try:
            slab = cls(shm, slots, owner=True)
            slab.inputs[:] = 0.0
            slab.outputs[:] = 0.0
            return slab
        except BaseException:
            shm.close(); shm.unlink(); raise

    @classmethod
    def attach(cls, name, slots):
        shm = shared_memory.SharedMemory(name=name, create=False)
        try:
            return cls(shm, slots, owner=False)
        except BaseException:
            shm.close(); raise

    def close(self):
        if self.shm is None:
            return
        self.inputs = self.outputs = None      # views must go before the mapping closes
        shm, self.shm = self.shm, None
        shm.close()
        if self.owner:
            shm.unlink()
