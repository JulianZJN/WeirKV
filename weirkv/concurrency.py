"""Concurrency-control primitives for WeirKV (Section V, Algorithm 1).

Provides both thread-safe (stream-per-request runtime) and asyncio-native (vLLM
request-boundary) implementations of:
  1. CopyPermitPool(m): bounds concurrent host-to-GPU copy buffers and selection passes.
  2. FIFODecodeGate(k): enforces strict FIFO decode admission up to concurrency limit k.
  3. ReadWriteRecoveryLock: writer-priority reader-writer lock for lock-first / copy-first baselines.
  4. WeirKVController: combines (1) + (2) in deadlock-free acquisition order (Algorithm 1):
         copy permit -> private GPU buffer -> no-lock selection -> release permit -> FIFO decode(k).
"""

from __future__ import annotations

import asyncio
from collections import deque
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
import threading
import time
from typing import Any, AsyncIterator, Callable, Iterator


@dataclass
class ConcurrencyStats:
    """Lightweight runtime counters for auditing concurrency bounds and FIFO fairness."""

    active: int = 0
    peak_active: int = 0
    total_admitted: int = 0
    total_wait_s: float = 0.0
    admit_order: list[str] = field(default_factory=list)


class CopyPermitPool:
    """Bounded permit pool capping concurrent recovery copies and selection buffers (m)."""

    def __init__(self, max_permits: int | None = None) -> None:
        if max_permits is not None and max_permits <= 0:
            raise ValueError(f"max_permits must be positive or None, got {max_permits}")
        self.max_permits = max_permits
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._queue: deque[int] = deque()
        self._next_ticket = 0
        self.stats = ConcurrencyStats()

    @contextmanager
    def acquire(self, request_id: str = "") -> Iterator[float]:
        """Acquire a copy permit in FIFO order and yield the wait duration in seconds."""
        t0 = time.perf_counter()
        with self._cond:
            if self.max_permits is not None:
                ticket = self._next_ticket
                self._next_ticket += 1
                self._queue.append(ticket)
                while self._queue[0] != ticket or self.stats.active >= self.max_permits:
                    self._cond.wait()
                self._queue.popleft()
            self.stats.active += 1
            if self.stats.active > self.stats.peak_active:
                self.stats.peak_active = self.stats.active
            self.stats.total_admitted += 1
            wait_s = time.perf_counter() - t0
            self.stats.total_wait_s += wait_s
            if request_id:
                self.stats.admit_order.append(request_id)
            self._cond.notify_all()
        try:
            yield wait_s
        finally:
            with self._cond:
                self.stats.active -= 1
                self._cond.notify_all()


class AsyncCopyPermitPool:
    """Asyncio counterpart of CopyPermitPool for vLLM request-boundary integration."""

    def __init__(self, max_permits: int | None = None) -> None:
        if max_permits is not None and max_permits <= 0:
            raise ValueError(f"max_permits must be positive or None, got {max_permits}")
        self.max_permits = max_permits
        self._sem = asyncio.Semaphore(max_permits) if max_permits is not None else None
        self.stats = ConcurrencyStats()

    @asynccontextmanager
    async def acquire(self, request_id: str = "") -> AsyncIterator[float]:
        t0 = time.perf_counter()
        if self._sem is not None:
            await self._sem.acquire()
        wait_s = time.perf_counter() - t0
        self.stats.active += 1
        if self.stats.active > self.stats.peak_active:
            self.stats.peak_active = self.stats.active
        self.stats.total_admitted += 1
        self.stats.total_wait_s += wait_s
        if request_id:
            self.stats.admit_order.append(request_id)
        try:
            yield wait_s
        finally:
            self.stats.active -= 1
            if self._sem is not None:
                self._sem.release()


class FIFODecodeGate:
    """Strict FIFO decode admission gate enforcing active decoding concurrency b <= k.

    When limit is None, requests enter immediately without queueing (k = infinity).
    """

    def __init__(self, limit: int | None = None) -> None:
        if limit is not None and limit <= 0:
            raise ValueError(f"Concurrency limit k must be positive or None, got {limit}")
        self.limit = limit
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._queue: deque[int] = deque()
        self._next_ticket = 0
        self.stats = ConcurrencyStats()
        self._trace: list[tuple[float, int, str, str]] = []

    @property
    def trace(self) -> list[tuple[float, int, str, str]]:
        """List of (timestamp_s, active_after, event, request_id) transitions."""
        with self._lock:
            return list(self._trace)

    @contextmanager
    def admit(self, request_id: str = "") -> Iterator[float]:
        """Join the FIFO queue, wait until head-of-line and active < k, and yield wait time."""
        t0 = time.perf_counter()
        with self._cond:
            if self.limit is not None:
                ticket = self._next_ticket
                self._next_ticket += 1
                self._queue.append(ticket)
                while self._queue[0] != ticket or self.stats.active >= self.limit:
                    self._cond.wait()
                self._queue.popleft()
            self.stats.active += 1
            if self.stats.active > self.stats.peak_active:
                self.stats.peak_active = self.stats.active
            self.stats.total_admitted += 1
            now = time.perf_counter()
            wait_s = now - t0
            self.stats.total_wait_s += wait_s
            if request_id:
                self.stats.admit_order.append(request_id)
            self._trace.append((now, self.stats.active, "admit", request_id))
            self._cond.notify_all()
        try:
            yield wait_s
        finally:
            with self._cond:
                self.stats.active -= 1
                self._trace.append((time.perf_counter(), self.stats.active, "release", request_id))
                self._cond.notify_all()


class AsyncFIFODecodeGate:
    """Strict FIFO asyncio decode gate for vLLM request-boundary concurrency control."""

    def __init__(self, limit: int | None = None) -> None:
        if limit is not None and limit <= 0:
            raise ValueError(f"Concurrency limit k must be positive or None, got {limit}")
        self.limit = limit
        self._cond = asyncio.Condition()
        self._queue: deque[int] = deque()
        self._next_ticket = 0
        self.stats = ConcurrencyStats()

    @asynccontextmanager
    async def admit(self, request_id: str = "") -> AsyncIterator[float]:
        t0 = time.perf_counter()
        async with self._cond:
            if self.limit is not None:
                ticket = self._next_ticket
                self._next_ticket += 1
                self._queue.append(ticket)
                while self._queue[0] != ticket or self.stats.active >= self.limit:
                    await self._cond.wait()
                self._queue.popleft()
            self.stats.active += 1
            if self.stats.active > self.stats.peak_active:
                self.stats.peak_active = self.stats.active
            self.stats.total_admitted += 1
            wait_s = time.perf_counter() - t0
            self.stats.total_wait_s += wait_s
            if request_id:
                self.stats.admit_order.append(request_id)
            self._cond.notify_all()
        try:
            yield wait_s
        finally:
            async with self._cond:
                self.stats.active -= 1
                self._cond.notify_all()


class ReadWriteRecoveryLock:
    """Writer-priority reader-writer lock modeling lock-first and copy-first baselines.

    Multiple decoding requests hold the read side concurrently; an exclusive selection
    pass holds the write side. Once a writer waits, new readers pause behind the barrier
    until all waiting writers finish, forming the closed decoding group analyzed in §IV-A.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._readers = 0
        self._writer = False
        self._waiting_writers = 0
        self.reader_peak = 0

    @contextmanager
    def read(self) -> Iterator[float]:
        t0 = time.perf_counter()
        with self._cond:
            while self._writer or self._waiting_writers > 0:
                self._cond.wait()
            self._readers += 1
            if self._readers > self.reader_peak:
                self.reader_peak = self._readers
        wait_s = time.perf_counter() - t0
        try:
            yield wait_s
        finally:
            with self._cond:
                self._readers -= 1
                if self._readers == 0:
                    self._cond.notify_all()

    @contextmanager
    def write(self) -> Iterator[float]:
        t0 = time.perf_counter()
        with self._cond:
            self._waiting_writers += 1
            try:
                while self._writer or self._readers > 0:
                    self._cond.wait()
                self._writer = True
            finally:
                self._waiting_writers -= 1
        wait_s = time.perf_counter() - t0
        try:
            yield wait_s
        finally:
            with self._cond:
                self._writer = False
                self._cond.notify_all()


class WeirKVController:
    """Implements Algorithm 1: deadlock-free recovery and FIFO decode admission.

    Resource acquisition order is strictly acyclic:
      Recover(i): acquire copy permit -> copy & no-lock select -> free buffer & return permit.
      Decode(i, C): enter FIFO decode gate(k) -> decode -> leave gate.
    No request holding decode admission ever acquires a copy permit, preventing circular waits.
    """

    def __init__(
        self,
        copy_permits: int | None = 2,
        concurrency_limit: int | None = None,
    ) -> None:
        self.permits = CopyPermitPool(copy_permits)
        self.decode_gate = FIFODecodeGate(concurrency_limit)

    def run_request(
        self,
        request_id: str,
        *,
        recover_on_arrival: bool,
        recover_fn: Callable[[], Any],
        decode_fn: Callable[[Any], Any],
        check_fn: Callable[[Any], bool] | None = None,
        retained_cache: Any = None,
    ) -> tuple[Any, dict[str, float]]:
        """Execute Algorithm 1 for one request under immediate or check-triggered recovery."""
        timings: dict[str, float] = {
            "permit_wait_s": 0.0,
            "recover_s": 0.0,
            "decode_wait_s": 0.0,
            "decode_s": 0.0,
            "recovered": 0.0,
        }

        def do_recover() -> Any:
            with self.permits.acquire(request_id) as p_wait:
                timings["permit_wait_s"] += p_wait
                t0 = time.perf_counter()
                restored_cache = recover_fn()
                timings["recover_s"] += time.perf_counter() - t0
                timings["recovered"] = 1.0
                return restored_cache

        def do_decode(cache: Any) -> Any:
            with self.decode_gate.admit(request_id) as d_wait:
                timings["decode_wait_s"] += d_wait
                t0 = time.perf_counter()
                out = decode_fn(cache)
                timings["decode_s"] += time.perf_counter() - t0
                return out

        if recover_on_arrival:
            cache = do_recover()
            return do_decode(cache), timings

        first_out = do_decode(retained_cache)
        if check_fn is not None and not check_fn(first_out):
            cache = do_recover()
            return do_decode(cache), timings
        return first_out, timings
