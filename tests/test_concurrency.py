"""Unit tests for WeirKV concurrency primitives, FIFO fairness, and deadlock freedom."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import threading
import time
import unittest

from weirkv.concurrency import (
    CopyPermitPool,
    FIFODecodeGate,
    ReadWriteRecoveryLock,
    WeirKVController,
)
from weirkv.runtime.bench_stream import run_paired_trial_with_background
from weirkv.runtime.bench_service import SERVICE_CONFIGS
from weirkv.runtime.decode_engine import RecoveryDesign
from weirkv.runtime.service import OpenArrivalServiceRunner, SessionSpec
from weirkv.vllm.boundary import RecoveryError, VLLMRecoveryConfig, VLLMRecoveryController


class TestConcurrencyPrimitives(unittest.TestCase):
    def test_copy_permit_pool_bounds_active_count(self) -> None:
        pool = CopyPermitPool(max_permits=2)
        def worker(i: int) -> None:
            with pool.acquire(f"r{i}"):
                time.sleep(0.015)

        with ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(worker, range(8)))

        self.assertLessEqual(pool.stats.peak_active, 2)
        self.assertEqual(pool.stats.total_admitted, 8)
        self.assertEqual(pool.stats.active, 0)

    def test_fifo_decode_gate_strict_cap_and_order(self) -> None:
        gate = FIFODecodeGate(limit=3)
        started = threading.Event()
        release = threading.Event()

        def holder(idx: int) -> None:
            with gate.admit(f"hold-{idx}"):
                if idx == 2:
                    started.set()
                release.wait(timeout=2.0)

        with ThreadPoolExecutor(max_workers=8) as ex:
            hold_futs = [ex.submit(holder, i) for i in range(3)]
            self.assertTrue(started.wait(timeout=2.0))
            time.sleep(0.02)

            # Enqueue 4 waiters sequentially so arrival order is strictly deterministic.
            wait_futs = []
            for j in range(4):
                fut = ex.submit(lambda jj=j: gate.admit(f"wait-{jj}").__enter__() or None)
                # Use context manager properly
                wait_futs.append(fut)
                time.sleep(0.015)

            release.set()
            for f in hold_futs:
                f.result(timeout=2.0)

        # Re-run clean FIFO verification with proper context manager release
        gate2 = FIFODecodeGate(limit=2)
        admitted: list[int] = []
        hold_ev = threading.Event()

        def run_req(idx: int, hold: bool) -> None:
            with gate2.admit(f"q{idx}"):
                admitted.append(idx)
                if hold:
                    hold_ev.wait(timeout=2.0)
                else:
                    time.sleep(0.005)

        threads = [threading.Thread(target=run_req, args=(0, True)), threading.Thread(target=run_req, args=(1, True))]
        for t in threads:
            t.start()
        time.sleep(0.03)
        for idx in (2, 3, 4, 5):
            t = threading.Thread(target=run_req, args=(idx, False))
            t.start()
            threads.append(t)
            time.sleep(0.012)
        hold_ev.set()
        for t in threads:
            t.join(timeout=2.0)

        self.assertLessEqual(gate2.stats.peak_active, 2)
        self.assertEqual(admitted[2:], [2, 3, 4, 5])

    def test_weirkv_controller_algorithm1_deadlock_free(self) -> None:
        ctrl = WeirKVController(copy_permits=2, concurrency_limit=3)

        def task(i: int) -> tuple[str, dict[str, float]]:
            immediate = (i % 2 == 0)
            return ctrl.run_request(
                f"req-{i}",
                recover_on_arrival=immediate,
                recover_fn=lambda: (time.sleep(0.008), f"restored-{i}")[1],
                decode_fn=lambda cache: (time.sleep(0.008), f"out-{cache}")[1],
                check_fn=lambda out: (i % 4 != 1) or ("restored" in out),
                retained_cache=f"retained-{i}",
            )

        with ThreadPoolExecutor(max_workers=12) as ex:
            results = list(ex.map(task, range(16)))

        self.assertEqual(len(results), 16)
        self.assertLessEqual(ctrl.permits.stats.peak_active, 2)
        self.assertLessEqual(ctrl.decode_gate.stats.peak_active, 3)
        # Immediate (even) and failed check-triggered (i % 4 == 1) recovered; others stayed on retained cache
        for i, (out, timings) in enumerate(results):
            if i % 2 == 0 or i % 4 == 1:
                self.assertEqual(timings["recovered"], 1.0)
                self.assertIn("restored-", out)
            else:
                self.assertEqual(timings["recovered"], 0.0)
                self.assertIn("retained-", out)

    def test_rw_lock_excludes_readers_during_write(self) -> None:
        rw = ReadWriteRecoveryLock()
        in_write = False
        overlap = False

        def reader() -> None:
            nonlocal overlap
            with rw.read():
                if in_write:
                    overlap = True
                time.sleep(0.005)

        def writer() -> None:
            nonlocal in_write
            with rw.write():
                in_write = True
                time.sleep(0.01)
                in_write = False

        with ThreadPoolExecutor(max_workers=6) as ex:
            futs = [ex.submit(reader if i % 3 else writer) for i in range(9)]
            for f in futs:
                f.result(timeout=2.0)
        self.assertFalse(overlap)

    def test_async_vllm_controller_and_config(self) -> None:
        cfg_weir = VLLMRecoveryConfig(context_tokens=16634, copy_mode="omitted_slice")
        cfg_full = VLLMRecoveryConfig(context_tokens=16634, copy_mode="full_prefix")
        ratio = cfg_weir.copy_bytes_per_gpu() / cfg_full.copy_bytes_per_gpu()
        self.assertAlmostEqual(ratio, 0.30, places=2)

        async def _run() -> None:
            ctrl = VLLMRecoveryController(copy_permits=2, concurrency_limit=4)
            async def one(i: int) -> dict:
                async def rec() -> dict:
                    await asyncio.sleep(0.005)
                    return {"h2d_ms": 2.0, "score_ms": 1.0}
                async def dec() -> dict:
                    await asyncio.sleep(0.005)
                    return {"tokens": 32}
                return await ctrl.run_request(f"v{i}", needs_recovery=(i % 2 == 0), recover_coro=rec, decode_coro_factory=dec)
            rows = await asyncio.gather(*[one(i) for i in range(8)])
            self.assertEqual(len(rows), 8)
            self.assertLessEqual(ctrl.permits.stats.peak_active, 2)
            self.assertLessEqual(ctrl.decode_gate.stats.peak_active, 4)

        asyncio.run(_run())

    def test_open_arrival_service_runner(self) -> None:
        runner = OpenArrivalServiceRunner(design="weirkv_k3", session_slots=3, slo_s=5.0)
        specs = [
            SessionSpec(session_id=f"s{i}", arrival_offset_s=i * 0.005, recover_on_arrival=(i % 2 == 0), turns=(0, 1, 2, 3))
            for i in range(6)
        ]
        summary = runner.run_block(
            specs,
            archive_fn=lambda s: (time.sleep(0.004), {"sid": s.session_id})[1],
            turn_fn=lambda s, t, p, st: (time.sleep(0.003), (True, st))[1],
        )
        self.assertEqual(summary.n_sessions, 6)
        self.assertEqual(summary.n_turns, 24)
        self.assertLessEqual(runner.slot_gate.stats.peak_active, 3)
        self.assertGreater(summary.goodput_per_s, 0.0)

    def test_vllm_recovery_failure_skips_decode_and_reports_explicitly(self) -> None:
        async def _run() -> None:
            decoded: list[int] = []
            ctrl = VLLMRecoveryController(copy_permits=2, concurrency_limit=4)

            async def fail_recover() -> dict:
                return {"ok": False, "error": "injected failure"}

            async def decode() -> dict:
                decoded.append(1)
                return {"itl_p99_ms": 0.1}

            with self.assertRaises(RecoveryError) as ctx:
                await ctrl.run_request(
                    "req-fail-raise",
                    needs_recovery=True,
                    recover_coro=fail_recover,
                    decode_coro_factory=decode,
                )
            self.assertEqual(len(decoded), 0)
            self.assertFalse(ctx.exception.record["ok"])
            self.assertIsNone(ctx.exception.record["decode"])
            self.assertEqual(ctx.exception.record["error"], "injected failure")

            rec = await ctrl.run_request(
                "req-fail-return",
                needs_recovery=True,
                recover_coro=fail_recover,
                decode_coro_factory=decode,
                raise_on_recovery_error=False,
            )
            self.assertEqual(len(decoded), 0)
            self.assertFalse(rec["ok"])
            self.assertIsNone(rec["decode"])
            self.assertEqual(ctrl.permits.stats.active, 0)
            self.assertEqual(ctrl.decode_gate.stats.total_admitted, 0)

        asyncio.run(_run())

    def test_bench_stream_target_exception_stops_background_without_hang(self) -> None:
        stopped = threading.Event()

        def bg(idx: int, stop_ev: threading.Event) -> None:
            while not stop_ev.is_set():
                time.sleep(0.005)
            stopped.set()

        def boom() -> None:
            time.sleep(0.02)
            raise RuntimeError("simulated target failure")

        with self.assertRaisesRegex(RuntimeError, "simulated target failure"):
            run_paired_trial_with_background(num_background=3, bg_fn=bg, target_fn=boom)
        self.assertTrue(stopped.is_set())

    def test_service_3_vs_8_shares_same_lock_free_recovery_design(self) -> None:
        d3, s3 = SERVICE_CONFIGS["weirkv_k3"]
        d8, s8 = SERVICE_CONFIGS["no_lock_8"]
        self.assertEqual(d3, RecoveryDesign.WEIRKV)
        self.assertEqual(d8, RecoveryDesign.WEIRKV)
        self.assertEqual(s3, 3)
        self.assertEqual(s8, 8)


if __name__ == "__main__":
    unittest.main()
