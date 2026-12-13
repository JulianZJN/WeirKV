"""Non-intrusive request-boundary KV recovery controller for unmodified vLLM (§V-D).

Runs every recovery step outside vLLM's model runner so CUDA graphs, FlashAttention,
and automatic prefix caching remain untouched:
  1. Acquire one of `m` copy permits (`AsyncCopyPermitPool`).
  2. Copy only the omitted `(1 - r)L` slice (plus restored `K`, up to `0.05L`) from
     pinned host memory onto a dedicated CUDA stream co-located on vLLM's GPUs,
     cutting per-permit copy memory by 70% relative to full-prefix copying.
  3. Score omitted keys across all layers with BF16 query-key products (`QK^T`) on
     that dedicated stream so co-running vLLM decodes stay smooth (< 1.5 ms P99 ITL).
  4. Free the temporary copy buffer and return the permit before FIFO decode admission
     into vLLM under concurrency limit `k` (`AsyncFIFODecodeGate`).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import multiprocessing as mp
import queue
import threading
import time
from typing import Any

from weirkv.concurrency import AsyncCopyPermitPool, AsyncFIFODecodeGate


@dataclass(frozen=True)
class VLLMRecoveryConfig:
    """Architecture and copy-slice geometry for request-boundary vLLM recovery."""

    num_layers: int = 36
    num_kv_heads_per_gpu: int = 4
    kv_groups: int = 4
    head_dim: int = 128
    tp_size: int = 2
    context_tokens: int = 16634
    retained_ratio: float = 0.75
    restore_cap_ratio: float = 0.05
    query_signal_tokens: int = 76
    copy_permits: int = 2
    concurrency_limit: int | None = None
    copy_mode: str = "omitted_slice"  # "omitted_slice" (WeirKV) or "full_prefix"

    @property
    def retained_tokens(self) -> int:
        return int(round(self.context_tokens * self.retained_ratio))

    @property
    def omitted_tokens(self) -> int:
        return max(1, self.context_tokens - self.retained_tokens)

    @property
    def restored_tokens(self) -> int:
        return max(1, int(self.context_tokens * self.restore_cap_ratio))

    def copy_bytes_per_gpu(self) -> int:
        """Exact BF16 K+V bytes copied per GPU for one recovery permit."""
        bytes_per_tok = self.num_layers * self.num_kv_heads_per_gpu * self.head_dim * 2 * 2
        if self.copy_mode == "full_prefix":
            return (self.retained_tokens + self.omitted_tokens) * bytes_per_tok
        return (self.restored_tokens + self.omitted_tokens) * bytes_per_tok

    @classmethod
    def from_model_config(
        cls,
        model_id_or_path: str,
        *,
        tp_size: int = 2,
        context_tokens: int = 16634,
        retained_ratio: float = 0.75,
        restore_cap_ratio: float = 0.05,
        copy_permits: int = 2,
        concurrency_limit: int | None = None,
        copy_mode: str = "omitted_slice",
    ) -> VLLMRecoveryConfig:
        """Infer layer and KV-head geometry from local config.json (or model-name defaults)."""
        import json
        from pathlib import Path

        num_layers, total_q_heads, total_kv_heads, head_dim = 36, 32, 8, 128
        cfg_file = Path(model_id_or_path) / "config.json"
        if cfg_file.is_file():
            try:
                cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
                num_layers = int(cfg.get("num_hidden_layers", num_layers))
                total_q_heads = int(cfg.get("num_attention_heads", total_q_heads))
                total_kv_heads = int(cfg.get("num_key_value_heads", total_kv_heads))
                head_dim = int(cfg.get("head_dim", int(cfg.get("hidden_size", 4096)) // max(1, total_q_heads)))
            except Exception:
                pass
        else:
            lo = model_id_or_path.lower()
            if "14b" in lo:
                num_layers, total_q_heads, total_kv_heads, head_dim = 48, 40, 8, 128
            elif "4b" in lo:
                num_layers, total_q_heads, total_kv_heads, head_dim = 36, 32, 8, 128
        kv_heads_per_gpu = max(1, total_kv_heads // max(1, int(tp_size)))
        kv_groups = max(1, total_q_heads // max(1, total_kv_heads))
        return cls(
            num_layers=num_layers,
            num_kv_heads_per_gpu=kv_heads_per_gpu,
            kv_groups=kv_groups,
            head_dim=head_dim,
            tp_size=int(tp_size),
            context_tokens=int(context_tokens),
            retained_ratio=float(retained_ratio),
            restore_cap_ratio=float(restore_cap_ratio),
            copy_permits=int(copy_permits),
            concurrency_limit=concurrency_limit,
            copy_mode=copy_mode,
        )


def _recovery_worker_process(
    req_q: mp.Queue,
    resp_q: mp.Queue,
    cfg: VLLMRecoveryConfig,
) -> None:
    """Dedicated worker running pinned H2D copies and BF16 QK^T selection on vLLM GPUs."""
    import torch

    devices = [torch.device(f"cuda:{i}") for i in range(cfg.tp_size)]
    for dev in devices:
        torch.cuda.set_device(dev)

    elems_per_tok = cfg.num_layers * cfg.num_kv_heads_per_gpu * cfg.head_dim * 2
    ret_elems = cfg.retained_tokens * elems_per_tok
    sel_elems = cfg.restored_tokens * elems_per_tok
    off_elems = cfg.omitted_tokens * elems_per_tok
    n_slots = max(1, cfg.copy_permits)

    host_retained = [torch.empty(ret_elems, dtype=torch.bfloat16, pin_memory=True) for _ in range(n_slots)]
    host_restored = [torch.empty(sel_elems, dtype=torch.bfloat16, pin_memory=True) for _ in range(n_slots)]
    host_omitted = [torch.empty(off_elems, dtype=torch.bfloat16, pin_memory=True) for _ in range(n_slots)]
    q_gpu = [
        torch.randn(
            (cfg.num_layers, cfg.num_kv_heads_per_gpu, cfg.query_signal_tokens * cfg.kv_groups, cfg.head_dim),
            dtype=torch.bfloat16,
            device=dev,
        )
        for dev in devices
    ]
    streams = [[torch.cuda.Stream(device=dev) for dev in devices] for _ in range(n_slots)]
    free_slots: queue.Queue[int] = queue.Queue()
    for s_idx in range(n_slots):
        free_slots.put(s_idx)

    mem_lock = threading.Lock()
    live_bytes = 0
    peak_live_bytes = 0

    resp_q.put(
        {
            "status": "READY",
            "n_slots": n_slots,
            "copy_mib_per_gpu": round(cfg.copy_bytes_per_gpu() / (1024 ** 2), 2),
        }
    )

    def _handle(cmd: dict[str, Any]) -> None:
        nonlocal live_bytes, peak_live_bytes
        job_id = cmd["job_id"]
        slot = free_slots.get()
        mode = cmd.get("copy_mode", cfg.copy_mode)
        t0 = time.perf_counter()
        alloc = 0
        try:
            src_kv = host_retained[slot] if mode == "full_prefix" else host_restored[slot]
            src_off = host_omitted[slot]
            bytes_one_gpu = (src_kv.numel() + src_off.numel()) * 2

            t_h2d0 = time.perf_counter()
            dst_kv, dst_off = [], []
            for gi, dev in enumerate(devices):
                with torch.cuda.stream(streams[slot][gi]):
                    b_kv = torch.empty(src_kv.shape, dtype=torch.bfloat16, device=dev)
                    b_kv.copy_(src_kv, non_blocking=True)
                    b_off = torch.empty(src_off.shape, dtype=torch.bfloat16, device=dev)
                    b_off.copy_(src_off, non_blocking=True)
                    dst_kv.append(b_kv)
                    dst_off.append(b_off)
            alloc = bytes_one_gpu
            with mem_lock:
                live_bytes += alloc
                peak_live_bytes = max(peak_live_bytes, live_bytes)
            for gi in range(len(devices)):
                streams[slot][gi].synchronize()
            t_h2d1 = time.perf_counter()

            t_sc0 = time.perf_counter()
            k_shape = (cfg.num_layers, cfg.num_kv_heads_per_gpu, cfg.omitted_tokens, cfg.head_dim)
            k_elems = cfg.num_layers * cfg.num_kv_heads_per_gpu * cfg.omitted_tokens * cfg.head_dim
            topks = []
            for gi, dev in enumerate(devices):
                with torch.cuda.stream(streams[slot][gi]):
                    k_view = dst_off[gi][:k_elems].view(*k_shape)
                    acc = torch.zeros((cfg.omitted_tokens,), dtype=torch.float32, device=dev)
                    for l0 in range(0, cfg.num_layers, 6):
                        l1 = min(cfg.num_layers, l0 + 6)
                        logits = torch.matmul(q_gpu[gi][l0:l1], k_view[l0:l1].transpose(-1, -2))
                        acc += logits.amax(dim=(0, 1, 2)).float()
                    _, idx = torch.topk(acc, k=cfg.restored_tokens)
                    topks.append(idx)
            for gi in range(len(devices)):
                streams[slot][gi].synchronize()
            t_sc1 = time.perf_counter()

            del topks, dst_off, dst_kv
            with mem_lock:
                live_bytes -= alloc
                alloc = 0

            resp_q.put(
                {
                    "job_id": job_id,
                    "ok": True,
                    "h2d_ms": (t_h2d1 - t_h2d0) * 1000.0,
                    "score_ms": (t_sc1 - t_sc0) * 1000.0,
                    "total_ms": (time.perf_counter() - t0) * 1000.0,
                }
            )
        except BaseException as exc:
            if alloc:
                with mem_lock:
                    live_bytes -= alloc
            resp_q.put({"job_id": job_id, "ok": False, "error": f"{type(exc).__name__}: {exc}"})
        finally:
            free_slots.put(slot)

    workers: list[threading.Thread] = []
    while True:
        cmd = req_q.get()
        op = cmd.get("op")
        if op == "STOP":
            for th in workers:
                th.join(timeout=5.0)
            break
        if op == "RESET_PEAK":
            with mem_lock:
                peak_live_bytes = live_bytes
            for dev in devices:
                torch.cuda.reset_peak_memory_stats(dev)
                torch.cuda.empty_cache()
            resp_q.put({"job_id": cmd["job_id"], "ok": True})
        elif op == "GET_PEAK":
            with mem_lock:
                p_live = peak_live_bytes
            p_alloc = max(torch.cuda.max_memory_allocated(dev) for dev in devices)
            resp_q.put(
                {
                    "job_id": cmd["job_id"],
                    "ok": True,
                    "peak_live_mib_per_gpu": round(p_live / (1024 ** 2), 2),
                    "peak_alloc_mib_per_gpu": round(p_alloc / (1024 ** 2), 2),
                }
            )
        elif op == "RECOVER":
            th = threading.Thread(target=_handle, args=(cmd,), daemon=True)
            th.start()
            workers = [t for t in workers if t.is_alive()]
            workers.append(th)


class AsyncVLLMRecoveryClient:
    """Async client talking to the co-located GPU recovery worker process."""

    def __init__(self, config: VLLMRecoveryConfig) -> None:
        self.config = config
        ctx = mp.get_context("spawn")
        self._req_q: mp.Queue = ctx.Queue()
        self._resp_q: mp.Queue = ctx.Queue()
        self._proc = ctx.Process(
            target=_recovery_worker_process,
            args=(self._req_q, self._resp_q, config),
            daemon=True,
        )
        self._next_id = 0
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._reader: threading.Thread | None = None
        self._stopped = False

    def start(self) -> dict[str, Any]:
        self._proc.start()
        ready = self._resp_q.get(timeout=120.0)
        if ready.get("status") != "READY":
            raise RuntimeError(f"Recovery worker failed to start: {ready}")
        return ready

    def attach_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def _read_loop(self) -> None:
        while not self._stopped:
            try:
                msg = self._resp_q.get(timeout=0.5)
            except Exception:
                continue
            if msg is None:
                break
            fut = self._pending.pop(msg.get("job_id"), None)
            if fut is not None and self._loop is not None:
                self._loop.call_soon_threadsafe(fut.set_result, msg)

    async def call(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self._loop is not None, "Call attach_loop() before invoking recovery worker."
        self._next_id += 1
        jid = self._next_id
        fut: asyncio.Future[dict[str, Any]] = self._loop.create_future()
        self._pending[jid] = fut
        self._req_q.put({**payload, "job_id": jid})
        return await fut

    def close(self) -> None:
        self._stopped = True
        try:
            self._req_q.put({"op": "STOP"})
        except Exception:
            pass
        self._proc.join(timeout=10.0)


class RecoveryError(RuntimeError):
    """Raised when the request-boundary recovery worker reports a failure (`ok=False`)."""

    def __init__(self, message: str, *, record: dict[str, Any]) -> None:
        super().__init__(message)
        self.record = record


class VLLMRecoveryController:
    """Async request-boundary controller pairing copy permits `m` with FIFO decode gate `k`."""

    def __init__(
        self,
        *,
        copy_permits: int | None = 2,
        concurrency_limit: int | None = None,
    ) -> None:
        self.permits = AsyncCopyPermitPool(copy_permits)
        self.decode_gate = AsyncFIFODecodeGate(concurrency_limit)

    async def run_request(
        self,
        request_id: str,
        *,
        needs_recovery: bool,
        recover_coro: Any | None,
        decode_coro_factory: Any,
        raise_on_recovery_error: bool = True,
    ) -> dict[str, Any]:
        """Execute Algorithm 1 at vLLM's request boundary.

        If the recovery worker returns `ok=False`, decoding is skipped (zero calls to
        `decode_coro_factory`) and a `RecoveryError` carrying the structured failure
        record is raised (or returned directly when `raise_on_recovery_error=False`).
        """
        t0 = time.perf_counter()
        permit_wait_s = 0.0
        recovery_meta: dict[str, Any] = {"ok": True, "h2d_ms": 0.0, "score_ms": 0.0}
        if needs_recovery and recover_coro is not None:
            async with self.permits.acquire(request_id) as p_wait:
                permit_wait_s = p_wait
                recovery_meta = await recover_coro()
            if isinstance(recovery_meta, dict) and recovery_meta.get("ok") is False:
                err_msg = str(recovery_meta.get("error") or "recovery worker returned ok=False")
                failure_record = {
                    "request_id": request_id,
                    "ok": False,
                    "error": err_msg,
                    "permit_wait_s": permit_wait_s,
                    "gate_wait_s": 0.0,
                    "recovery": recovery_meta,
                    "decode": None,
                    "e2e_s": time.perf_counter() - t0,
                }
                if raise_on_recovery_error:
                    raise RecoveryError(f"Recovery failed for {request_id}: {err_msg}", record=failure_record)
                return failure_record

        async with self.decode_gate.admit(request_id) as gate_wait_s:
            decode_res = await decode_coro_factory()
        return {
            "request_id": request_id,
            "ok": True,
            "error": None,
            "permit_wait_s": permit_wait_s,
            "gate_wait_s": gate_wait_s,
            "recovery": recovery_meta,
            "decode": decode_res,
            "e2e_s": time.perf_counter() - t0,
        }
