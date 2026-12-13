"""Stream-per-request serving engine supporting all four recovery designs (§V-A, §VI-C).

Implements:
  - Lock-first (`lock_first`): acquires exclusive write lock before copying A and selecting K.
  - Copy-first (`copy_first`): copies A outside the lock, then acquires write lock for selection.
  - No-lock (`no_lock`): permanent hooks + thread-local scoring, unlimited concurrency.
  - WeirKV (`weirkv`): no-lock selection + m copy permits + FIFO concurrency limit k (Algorithm 1).
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from enum import Enum
import threading
import time
from typing import Any, Callable, Iterator, Sequence

from weirkv.concurrency import CopyPermitPool, FIFODecodeGate, ReadWriteRecoveryLock
from weirkv.runtime.attention_scorer import (
    PermanentHookRegistry,
    score_query_request_local,
    select_topk_positions,
)
from weirkv.runtime.cache_archive import (
    PositionedCache,
    copy_subset_to_gpu,
    move_cache_to_pinned_host,
    restore_entries,
)


class RecoveryDesign(str, Enum):
    LOCK_FIRST = "lock_first"
    COPY_FIRST = "copy_first"
    NO_LOCK = "no_lock"
    WEIRKV = "weirkv"


@dataclass(frozen=True)
class RequestRunResult:
    """End-to-end timing and output verification record for one request."""

    request_id: str
    design: str
    recovered: bool
    lock_or_queue_wait_s: float
    copy_s: float
    select_s: float
    decode_s: float
    total_s: float
    generated_tokens: tuple[int, ...]
    restored_positions: tuple[int, ...]
    passed_first_check: bool


def _even_layer_device_map(num_layers: int, num_gpus: int) -> dict[str, int]:
    """Split transformer layers evenly across `num_gpus` (matching Section VI-A setup)."""
    if num_gpus <= 1:
        return {"": 0}
    per_gpu = num_layers // num_gpus
    dev_map: dict[str, int] = {"model.embed_tokens": 0}
    for i in range(num_layers):
        dev_map[f"model.layers.{i}"] = min(num_gpus - 1, i // max(1, per_gpu))
    dev_map["model.norm"] = num_gpus - 1
    dev_map["lm_head"] = num_gpus - 1
    return dev_map


class StreamDecodeEngine:
    """Layer-split BF16 PyTorch/Transformers runtime with per-request CUDA streams."""

    def __init__(self, model: Any, tokenizer: Any, num_gpus: int) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.num_gpus = num_gpus
        self._tls = threading.local()

    @classmethod
    def from_pretrained(
        cls,
        model_id_or_path: str,
        *,
        dtype: Any = None,
        attn_implementation: str = "sdpa",
    ) -> StreamDecodeEngine:
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        if dtype is None:
            dtype = torch.bfloat16
        num_gpus = torch.cuda.device_count()
        cfg = AutoConfig.from_pretrained(model_id_or_path)
        dev_map = _even_layer_device_map(int(cfg.num_hidden_layers), max(1, num_gpus))
        tokenizer = AutoTokenizer.from_pretrained(model_id_or_path)
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_id_or_path,
                dtype=dtype,
                device_map=dev_map,
                attn_implementation=attn_implementation,
            )
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(
                model_id_or_path,
                torch_dtype=dtype,
                device_map=dev_map,
                attn_implementation=attn_implementation,
            )
        model.eval()
        return cls(model=model, tokenizer=tokenizer, num_gpus=max(1, num_gpus))

    def get_thread_streams(self) -> list[Any]:
        import torch

        streams = getattr(self._tls, "streams", None)
        if streams is None:
            streams = [torch.cuda.Stream(device=i) for i in range(self.num_gpus)]
            self._tls.streams = streams
        return streams

    @contextmanager
    def stream_scope(self, streams: Sequence[Any]) -> Iterator[None]:
        import torch

        with ExitStack() as stack:
            for stream in streams:
                stack.enter_context(torch.cuda.stream(stream))
            yield

    def sync_streams(self, streams: Sequence[Any] | None = None) -> None:
        targets = streams if streams is not None else self.get_thread_streams()
        for stream in targets:
            stream.synchronize()

    def prefill_to_pinned_archive(
        self,
        prefix_ids: Sequence[int],
        *,
        chunk_tokens: int = 2048,
        clear_cuda_cache: bool = True,
    ) -> tuple[PositionedCache, tuple[Any, ...]]:
        """Prefill `prefix_ids` in chunks and archive the full KV cache in pinned host RAM."""
        import torch
        from transformers.cache_utils import DynamicCache

        streams = self.get_thread_streams()
        input_dev = next(self.model.parameters()).device
        cache = DynamicCache()
        pos = 0
        with self.stream_scope(streams), torch.inference_mode():
            while pos < len(prefix_ids):
                chunk = list(prefix_ids[pos : pos + chunk_tokens])
                inp = torch.tensor([chunk], dtype=torch.long, device=input_dev)
                pos_ids = torch.arange(pos, pos + len(chunk), dtype=torch.long, device=input_dev).unsqueeze(0)
                mask = torch.ones((1, pos + len(chunk)), dtype=torch.long, device=input_dev)
                out = self.model(
                    input_ids=inp,
                    attention_mask=mask,
                    position_ids=pos_ids,
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                    return_dict=True,
                )
                cache = out.past_key_values
                pos += len(chunk)
            self.sync_streams(streams)
            layer_devices = tuple(layer.keys.device for layer in cache.layers)
            full_gpu = PositionedCache(
                cache=cache,
                original_positions=tuple(range(len(prefix_ids))),
                original_prefix_length=len(prefix_ids),
            )
            cpu_full = move_cache_to_pinned_host(full_gpu, pin_memory=True)
            cpu_full.validate()
        del full_gpu, cache
        if clear_cuda_cache:
            torch.cuda.empty_cache()
        return cpu_full, layer_devices

    def copy_archive_to_gpu(
        self,
        cpu_archive: PositionedCache,
        layer_devices: Sequence[Any],
        positions: Sequence[int] | None = None,
    ) -> PositionedCache:
        selected = cpu_archive.original_positions if positions is None else positions
        return copy_subset_to_gpu(cpu_archive, selected, layer_devices)

    def prefill_suffix(
        self,
        gpu_cache: PositionedCache,
        suffix_ids: Sequence[int],
        *,
        logical_offset: int,
    ) -> tuple[Any, Any]:
        import torch

        input_dev = next(self.model.parameters()).device
        physical_prefix = int(gpu_cache.cache.get_seq_length())
        inp = torch.tensor([list(suffix_ids)], dtype=torch.long, device=input_dev)
        pos_ids = torch.arange(
            logical_offset, logical_offset + len(suffix_ids), dtype=torch.long, device=input_dev
        ).unsqueeze(0)
        mask = torch.ones((1, physical_prefix + len(suffix_ids)), dtype=torch.long, device=input_dev)
        out = self.model(
            input_ids=inp,
            attention_mask=mask,
            position_ids=pos_ids,
            past_key_values=gpu_cache.cache,
            use_cache=True,
            logits_to_keep=1,
            return_dict=True,
        )
        return out.logits, out.past_key_values

    def greedy_decode(
        self,
        live_cache: Any,
        first_logits: Any,
        *,
        next_logical_pos: int,
        max_new_tokens: int = 128,
        ignore_eos: bool = False,
        step_callback: Callable[[int], None] | None = None,
    ) -> tuple[int, ...]:
        """Deterministic greedy decoding loop preserving exact logical position IDs."""
        import torch

        input_dev = next(self.model.parameters()).device
        eos_id = None if ignore_eos else getattr(self.tokenizer, "eos_token_id", None)
        generated: list[int] = []
        logits = first_logits
        logical_pos = int(next_logical_pos)

        for step in range(max_new_tokens):
            tok = int(torch.argmax(logits[:, -1, :], dim=-1).item())
            generated.append(tok)
            if step_callback is not None:
                step_callback(step)
            if eos_id is not None and tok == int(eos_id):
                break
            if step + 1 >= max_new_tokens:
                break
            next_inp = torch.tensor([[tok]], dtype=torch.long, device=input_dev)
            pos_ids = torch.tensor([[logical_pos]], dtype=torch.long, device=input_dev)
            mask = torch.ones((1, int(live_cache.get_seq_length()) + 1), dtype=torch.long, device=input_dev)
            out = self.model(
                input_ids=next_inp,
                attention_mask=mask,
                position_ids=pos_ids,
                past_key_values=live_cache,
                use_cache=True,
                logits_to_keep=1,
                return_dict=True,
            )
            live_cache = out.past_key_values
            logits = out.logits
            logical_pos += 1

        return tuple(generated)

    def serve_request(
        self,
        *,
        request_id: str,
        design: RecoveryDesign,
        host_full: PositionedCache,
        retained_positions: Sequence[int],
        layer_devices: Sequence[Any],
        suffix_ids: Sequence[int],
        recover_on_arrival: bool,
        hook_registry: PermanentHookRegistry,
        rw_lock: ReadWriteRecoveryLock | None = None,
        permit_pool: CopyPermitPool | None = None,
        decode_gate: FIFODecodeGate | None = None,
        check_fn: Callable[[tuple[int, ...]], bool] | None = None,
        max_new_tokens: int = 128,
        max_restore_ratio: float = 0.05,
    ) -> RequestRunResult:
        """Execute one request under `lock_first`, `copy_first`, `no_lock`, or `weirkv`."""
        import torch

        t_start = time.perf_counter()
        streams = self.get_thread_streams()
        wait_s = 0.0
        copy_s = 0.0
        select_s = 0.0
        decode_s = 0.0
        restored_pos: tuple[int, ...] = ()
        recovered = False
        passed_first = True

        def _do_copy_and_select() -> tuple[PositionedCache, tuple[int, ...]]:
            nonlocal copy_s, select_s, wait_s
            max_restore = int(host_full.original_prefix_length * max_restore_ratio)

            if design is RecoveryDesign.LOCK_FIRST:
                assert rw_lock is not None
                with rw_lock.write() as w_s:
                    wait_s += w_s
                    t0 = time.perf_counter()
                    retained_gpu = copy_subset_to_gpu(host_full, retained_positions, layer_devices)
                    self.sync_streams(streams)
                    copy_s += time.perf_counter() - t0
                    t1 = time.perf_counter()
                    scored = score_query_request_local(
                        registry=hook_registry,
                        model=self.model,
                        suffix_ids=suffix_ids,
                        active_state=retained_gpu,
                        full_cpu_state=host_full,
                        sync_streams=lambda: self.sync_streams(streams),
                    )
                    select_s += time.perf_counter() - t1
                selected = select_topk_positions(scored["row_scores"], scored["offloaded_positions"], max_restore)
                del retained_gpu
                restored_gpu = restore_entries(
                    host_full, retained_positions, selected, layer_devices, max_restore_ratio=max_restore_ratio
                )
                self.sync_streams(streams)
                return restored_gpu, selected

            if design is RecoveryDesign.COPY_FIRST:
                assert rw_lock is not None
                t0 = time.perf_counter()
                retained_gpu = copy_subset_to_gpu(host_full, retained_positions, layer_devices)
                self.sync_streams(streams)
                copy_s += time.perf_counter() - t0
                with rw_lock.write() as w_s:
                    wait_s += w_s
                    t1 = time.perf_counter()
                    scored = score_query_request_local(
                        registry=hook_registry,
                        model=self.model,
                        suffix_ids=suffix_ids,
                        active_state=retained_gpu,
                        full_cpu_state=host_full,
                        sync_streams=lambda: self.sync_streams(streams),
                    )
                    select_s += time.perf_counter() - t1
                selected = select_topk_positions(scored["row_scores"], scored["offloaded_positions"], max_restore)
                del retained_gpu
                restored_gpu = restore_entries(
                    host_full, retained_positions, selected, layer_devices, max_restore_ratio=max_restore_ratio
                )
                self.sync_streams(streams)
                return restored_gpu, selected

            # NO_LOCK or WEIRKV: optional copy permit pool m, zero exclusive lock.
            cm = permit_pool.acquire(request_id) if (design is RecoveryDesign.WEIRKV and permit_pool is not None) else ExitStack()
            with cm as p_wait:
                if isinstance(p_wait, float):
                    wait_s += p_wait
                t0 = time.perf_counter()
                retained_gpu = copy_subset_to_gpu(host_full, retained_positions, layer_devices)
                self.sync_streams(streams)
                copy_s += time.perf_counter() - t0
                t1 = time.perf_counter()
                scored = score_query_request_local(
                    registry=hook_registry,
                    model=self.model,
                    suffix_ids=suffix_ids,
                    active_state=retained_gpu,
                    full_cpu_state=host_full,
                    sync_streams=lambda: self.sync_streams(streams),
                )
                select_s += time.perf_counter() - t1
                selected = select_topk_positions(scored["row_scores"], scored["offloaded_positions"], max_restore)
                restored_gpu = restore_entries(
                    host_full, retained_positions, selected, layer_devices, max_restore_ratio=max_restore_ratio
                )
                self.sync_streams(streams)
                del retained_gpu
                return restored_gpu, selected

        def _do_decode(cache_gpu: PositionedCache) -> tuple[int, ...]:
            nonlocal decode_s, wait_s
            if design in (RecoveryDesign.LOCK_FIRST, RecoveryDesign.COPY_FIRST):
                assert rw_lock is not None
                with rw_lock.read() as r_wait:
                    wait_s += r_wait
                    t0 = time.perf_counter()
                    logits, live = self.prefill_suffix(cache_gpu, suffix_ids, logical_offset=host_full.original_prefix_length)
                    toks = self.greedy_decode(
                        live, logits,
                        next_logical_pos=host_full.original_prefix_length + len(suffix_ids),
                        max_new_tokens=max_new_tokens,
                    )
                    self.sync_streams(streams)
                    decode_s += time.perf_counter() - t0
                    return toks
            gate_cm = decode_gate.admit(request_id) if (design is RecoveryDesign.WEIRKV and decode_gate is not None) else ExitStack()
            with gate_cm as g_wait:
                if isinstance(g_wait, float):
                    wait_s += g_wait
                t0 = time.perf_counter()
                logits, live = self.prefill_suffix(cache_gpu, suffix_ids, logical_offset=host_full.original_prefix_length)
                toks = self.greedy_decode(
                    live, logits,
                    next_logical_pos=host_full.original_prefix_length + len(suffix_ids),
                    max_new_tokens=max_new_tokens,
                )
                self.sync_streams(streams)
                decode_s += time.perf_counter() - t0
                return toks

        with self.stream_scope(streams), torch.inference_mode():
            if recover_on_arrival:
                cache_gpu, restored_pos = _do_copy_and_select()
                recovered = True
                tokens = _do_decode(cache_gpu)
            else:
                t0 = time.perf_counter()
                retained_gpu = copy_subset_to_gpu(host_full, retained_positions, layer_devices)
                self.sync_streams(streams)
                copy_s += time.perf_counter() - t0
                tokens = _do_decode(retained_gpu)
                del retained_gpu
                if check_fn is not None and not check_fn(tokens):
                    passed_first = False
                    recovered = True
                    cache_gpu, restored_pos = _do_copy_and_select()
                    tokens = _do_decode(cache_gpu)
                    del cache_gpu

        return RequestRunResult(
            request_id=request_id,
            design=design.value,
            recovered=recovered,
            lock_or_queue_wait_s=wait_s,
            copy_s=copy_s,
            select_s=select_s,
            decode_s=decode_s,
            total_s=time.perf_counter() - t_start,
            generated_tokens=tokens,
            restored_positions=restored_pos,
            passed_first_check=passed_first,
        )
