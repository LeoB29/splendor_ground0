"""Durable append-only journal: JSON lines, each chained to the hash of the previous line.

Batch records are hashed and written on a separate thread so the GPU loop never waits on
disk; the loop checks the writer's health before every batch. One batch record is about
400 bytes (no per-row lists: each game keeps its own (batch, position) receipts).
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import queue
import threading

from .common import canonical, bytes_sha256, require

GENESIS = "0" * 64
QUEUE_SECONDS = 60.0         # the GPU loop fails rather than wait longer on a stalled disk
FINAL_KINDS = ("end", "failure")


class Journal:
    def __init__(self, path, *, fsync_every=64, fsync=os.fsync):
        require(type(fsync_every) is int and fsync_every > 0, "fsync interval")
        self.path = Path(path)
        self.stream = self.path.open("xb")          # never overwrite an existing journal
        self.prev, self.count, self.unsynced = GENESIS, 0, 0
        self.fsync_every, self._fsync = fsync_every, fsync
        self.lock = threading.RLock()            # game threads share one host results file

    def write(self, record):
        with self.lock:
            self._write(record)

    def _write(self, record):
        require(self.stream is not None, "journal open")
        require(type(record) is dict and "kind" in record and not {"n", "prev"} & set(record), "journal record")
        line = (canonical(dict(record, n=self.count, prev=self.prev)) + "\n").encode()
        self.stream.write(line)
        self.stream.flush()
        self.prev = hashlib.sha256(line).hexdigest()
        self.count += 1
        self.unsynced += 1
        if self.unsynced >= self.fsync_every:
            self.sync()

    def sync(self):
        with self.lock:
            if self.stream is not None and self.unsynced:
                self.stream.flush()
                self._fsync(self.stream.fileno())
                self.unsynced = 0

    def close(self):
        with self.lock:
            if self.stream is not None:
                try:
                    self.unsynced = max(self.unsynced, 1)
                    self.sync()
                finally:
                    self.stream.close()
                    self.stream = None


def read_journal(path, *, finished=False):
    """Every record, with the chain checked. A torn last line or any edit raises ValueError.
    finished=True also requires a closing end or failure record (catches cut-off whole lines)."""
    import json
    data = Path(path).read_bytes()
    require(data.endswith(b"\n") or not data, "journal ends with a complete line")
    records, prev = [], GENESIS
    for index, line in enumerate(data.splitlines(keepends=True)):
        record = json.loads(line)
        require(record.get("n") == index and record.get("prev") == prev, "journal chain at line %d" % index)
        prev = hashlib.sha256(line).hexdigest()
        records.append(record)
    if finished:
        require(records and records[-1].get("kind") in FINAL_KINDS, "journal closed with an end or failure record")
    return records


def seal(path):
    """Line count, last-line hash and file hash, written into run.json after the run."""
    lines, last, whole, size = 0, GENESIS, hashlib.sha256(), 0
    with Path(path).open("rb") as stream:
        for line in stream:
            lines += 1
            size += len(line)
            whole.update(line)
            last = hashlib.sha256(line).hexdigest()
    return dict(lines=lines, last_line_sha256=last, file_sha256=whole.hexdigest(), bytes=size)


class BatchWriter:
    """Hashes each batch's full padded input and full output, then journals it, off the GPU loop."""
    def __init__(self, journal, *, depth=256):
        self.journal, self.error = journal, None
        self.queue = queue.Queue(maxsize=depth)
        self.thread = threading.Thread(target=self._run, name="batch-journal", daemon=True)
        self.thread.start()

    def submit(self, record, inputs, outputs):
        self.check()
        try:
            self.queue.put((record, inputs, outputs), timeout=QUEUE_SECONDS)
        except queue.Full:
            raise RuntimeError("BATCHED_GPU_SERVICE: journal writer stalled") from None

    def check(self):
        if self.error is not None:
            raise RuntimeError("BATCHED_GPU_SERVICE: journal writer failed") from self.error

    def _run(self):
        while True:
            item = self.queue.get()
            if item is None:
                return
            if self.error is not None:
                continue
            try:
                record, inputs, outputs = item
                if inputs is not None:
                    record = dict(record, input_sha256=bytes_sha256(inputs), output_sha256=bytes_sha256(outputs))
                self.journal.write(record)
            except BaseException as error:      # reported to the GPU loop; never swallowed
                self.error = error

    def drain(self):
        """Stop after every submitted batch is written; raise if any write failed."""
        try:
            self.queue.put(None, timeout=QUEUE_SECONDS)
        except queue.Full:
            raise RuntimeError("BATCHED_GPU_SERVICE: journal writer stalled") from None
        self.thread.join(timeout=2 * QUEUE_SECONDS)
        require(not self.thread.is_alive(), "journal writer stopped")
        self.check()
