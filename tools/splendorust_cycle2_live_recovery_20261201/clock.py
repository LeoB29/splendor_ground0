"""Original complete-line receipt clock with explicit prospective admission.

No active clock is reset. The parent-supplied Coordinator token supplies the
absolute deadline; an earlier integer-nanosecond start retains the exact120s
receipt contract. The receive loop, statuses, lock and framing remain qualified
original code. Extra UTC receipt evidence is captured before any logging.
"""
from copy import deepcopy
import json
import math
import threading
import time

from . import common as c
from tools.local_player_qualification_128.clock import PersistentWorker,_new_json
from tools.splendorust_future_pause_20261122.coordinator import boot_id

# Clock-domain recovery (1 Dec 2026): tokens, deadlines and receipts all use perf_counter.
MOVE_CLOCK='perf_counter'
MOVE_CLOCK_IMPLEMENTATION='QueryPerformanceCounter()'


def admitted_start(token,timeout):
    c.require(type(token) is dict and token.get('granted') is True and token.get('status')=='ACTIVE'
        and type(token.get('token_id')) is str and token['token_id'] and token['clock_domain']==boot_id(),
        'Only a current original active dispatch token')
    c.require(type(timeout) in (int,float) and timeout==120. and token['decision_seconds']==120.
        and token['internal_seconds']==119.,'Unchanged admitted120/119second clocks')
    info=time.get_clock_info('perf_counter')
    c.require(token.get('move_clock')==MOVE_CLOCK and info.implementation==MOVE_CLOCK_IMPLEMENTATION
        and info.monotonic is True and info.adjustable is False,
        'Token, deadline and receipt share the qualified perf_counter hardware clock domain')
    for key in ('dispatch_monotonic','deadline_monotonic','dispatch_utc','deadline_utc','model_deadline_utc'):
        c.require(type(token[key]) in (int,float) and math.isfinite(token[key]),'Finite original admission clock')
    c.require(type(token['dispatch_monotonic_ns']) is int and
        token['deadline_monotonic']==token['dispatch_monotonic']+120.
        and token['deadline_utc']==token['dispatch_utc']+120.
        and time.perf_counter()<token['deadline_monotonic'] and time.time()<token['deadline_utc']<=token['model_deadline_utc'],
        'A full original allowance remains valid; original cutoff cannot be relabelled a move loss')
    end=int(token['deadline_monotonic']*1e9);start=end-120_000_000_000
    c.require(start<=token['dispatch_monotonic_ns'] and abs(start/1e9-token['dispatch_monotonic'])<1e-6,
        'Integer origin never grants time beyond the original admitted deadline')
    c.require(start<=time.perf_counter_ns()<end,'Admission origin is in this process clock domain')
    return start


class AdmittedPersistentWorker(PersistentWorker):
    def __init__(self,*args,**kwargs):
        self._arrival_utc={};self._admitted_token=None
        super().__init__(*args,**kwargs)

    def _receive(self,started,timeout,expected_type,request_id,validate,before_cpu=None):
        receipt=super()._receive(started,timeout,expected_type,request_id,validate,before_cpu)
        elapsed=receipt['receipt_elapsed_seconds']
        stamp=None if elapsed is None else started+round(elapsed*1e9)
        receipt['received_perf_counter_ns']=stamp
        receipt['received_utc']=self._arrival_utc.pop(stamp,None)
        if self._admitted_token is not None:
            receipt['admission']=deepcopy(self._admitted_token)
            receipt['admitted_start_perf_counter_ns']=started
            c.require(receipt['deadline_seconds']==120.,'No shortened or replaced original receipt allowance')
            if receipt['status']=='ok':
                c.require(type(stamp) is int and type(receipt['received_utc']) in (int,float)
                    and stamp/1e9<=self._admitted_token['deadline_monotonic']
                    and receipt['received_utc']<=self._admitted_token['deadline_utc'],
                    'Both actual complete-receipt clocks precede original admission deadlines')
        return receipt

    def _stdout_reader(self):
            try:
                while True:
                    raw = self.process.stdout.readline(self.max_message_bytes + 1)
                    received = time.perf_counter_ns()  # Trusted receipt, before decoding or validation.
                    received_utc = time.time()
                    if len(self._arrival_utc) >= 128:
                        self._failure = "message_flood"
                        return
                    self._arrival_utc[received] = received_utc
                    if not raw:
                        self._put(("eof", received, None))
                        return
                    if len(raw) > self.max_message_bytes or not raw.endswith(b"\n"):
                        self._log("stdout.log", raw[:4096])
                        self._put(("malformed", received, "oversized or unterminated message"))
                        return
                    self._log("stdout.log", raw)
                    self._put(("line", received, raw))
            except (OSError, ValueError) as error:
                self._put(("reader_error", time.perf_counter_ns(), str(error)))

    def request(self, payload, timeout_seconds, validate=None, *, admission=None):
            if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
                raise ValueError("Request timeout must be positive")
            if not self._lock.acquire(blocking=False):
                raise RuntimeError("Concurrent requests are forbidden")
            try:
                if self._closed or self.process.poll() is not None:
                    raise RuntimeError("Worker is closed; no automatic restart")
                self._counter += 1
                request_id = f"request-{self._counter:08d}"
                self._admitted_token = deepcopy(admission)
                started = time.perf_counter_ns() if admission is None else admitted_start(admission, timeout_seconds)
                if not self._queue.empty():
                    self._failure = "unsolicited"
                before_cpu = self._sample().get("cpu_seconds", 0.)
                try:
                    encoded = (json.dumps({"type": "request", "request_id": request_id, "payload": payload, **({"admission": admission} if admission is not None else {})},
                                          separators=(",", ":"), allow_nan=False) + "\n").encode()
                    if len(encoded) > self.max_request_bytes:
                        raise ValueError("Request message ceiling")
                except (ValueError, TypeError, OverflowError) as error:
                    self._failure = "invalid_request"
                    receipt = self._receive(started, timeout_seconds, "response", request_id, None, before_cpu)
                    receipt["detail"] = str(error)[:4096]
                    _new_json(self.output_dir / f"{request_id}.json", receipt)
                    self.close()
                    return receipt

                def send():
                    try:
                        remaining = memoryview(encoded)
                        while remaining:
                            written = self.process.stdin.write(remaining)
                            if written is None or written <= 0:
                                raise OSError("Worker input pipe made no progress")
                            remaining = remaining[written:]
                        self.process.stdin.flush()
                    except (OSError, ValueError) as error:
                        self._put(("write_error", time.perf_counter_ns(), str(error)))

                writer = threading.Thread(target=send, daemon=True)
                writer.start()
                self._threads.append(writer)
                receipt = self._receive(started, timeout_seconds, "response", request_id, validate, before_cpu)
                event = {key: value for key, value in receipt.items() if key != "result"}
                self._log("events.jsonl", (json.dumps(event, allow_nan=False) + "\n").encode())
                if receipt["status"] == "ok" and self._failure:
                    receipt.update(status=self._failure, accepted=False,
                                   detail="Worker resource or message bound reached")
                _new_json(self.output_dir / f"{request_id}.json", receipt)
                if receipt["status"] != "ok" or self._failure:
                    self.close()
                return receipt
            finally:
                self._admitted_token = None
                self._lock.release()
