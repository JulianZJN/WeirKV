"""Host KV archive, partial retention planning, and direct-row restoration (§II-A).

Represents a positioned KV cache `PositionedCache` tracking the original logical prefix
indices retained on GPU (`A`) and supports deterministic top-k restoration of omitted
entries (`A union K`) in sorted logical position order.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence


@dataclass(frozen=True)
class PositionedCache:
    """KV cache paired with the original logical prefix positions of its physical rows."""

    cache: Any
    original_positions: tuple[int, ...]
    original_prefix_length: int

    def validate(self) -> None:
        seq_len = int(self.cache.get_seq_length())
        if len(self.original_positions) != seq_len:
            raise ValueError(
                f"PositionedCache mismatch: {len(self.original_positions)} positions vs {seq_len} physical rows."
            )
        if any(self.original_positions[i] >= self.original_positions[i + 1] for i in range(seq_len - 1)):
            raise ValueError("PositionedCache.original_positions must be strictly increasing.")
        if seq_len > 0 and self.original_positions[-1] >= self.original_prefix_length:
            raise ValueError("PositionedCache contains position >= original_prefix_length.")


@dataclass(frozen=True)
class RetentionPlan:
    """Partition of [0, L) into retained GPU positions A and omitted host positions."""

    prefix_length: int
    retained_ratio: float
    retained_positions: tuple[int, ...]
    omitted_positions: tuple[int, ...]


def build_retention_plan(
    scores: Sequence[float],
    *,
    retained_ratio: float = 0.75,
    protected_positions: Sequence[int] = (),
) -> RetentionPlan:
    """Build deterministic partial-retention plan A (protected anchors + top-scored tokens)."""
    prefix_len = len(scores)
    target_keep = max(len(set(protected_positions)), int(round(prefix_len * retained_ratio)))
    target_keep = min(prefix_len, max(1, target_keep))

    protected = sorted({int(p) for p in protected_positions if 0 <= int(p) < prefix_len})
    protected_set = set(protected)
    remaining_budget = max(0, target_keep - len(protected))

    candidates = [p for p in range(prefix_len) if p not in protected_set]
    ranked = sorted(candidates, key=lambda p: (-float(scores[p]), p))
    kept = tuple(sorted(protected + ranked[:remaining_budget]))
    kept_set = set(kept)
    omitted = tuple(p for p in range(prefix_len) if p not in kept_set)
    return RetentionPlan(
        prefix_length=prefix_len,
        retained_ratio=len(kept) / float(prefix_len) if prefix_len else 0.0,
        retained_positions=kept,
        omitted_positions=omitted,
    )


def move_cache_to_pinned_host(positioned: PositionedCache, *, pin_memory: bool = True) -> PositionedCache:
    """Copy a GPU `PositionedCache` into pinned host memory for asynchronous H2D recovery."""
    from transformers.cache_utils import DynamicCache

    cpu_cache = DynamicCache()
    for layer_idx, layer in enumerate(positioned.cache.layers):
        k = layer.keys.detach().to("cpu", copy=True)
        v = layer.values.detach().to("cpu", copy=True)
        if pin_memory:
            k = k.pin_memory()
            v = v.pin_memory()
        cpu_cache.update(k, v, layer_idx)
    return PositionedCache(
        cache=cpu_cache,
        original_positions=positioned.original_positions,
        original_prefix_length=positioned.original_prefix_length,
    )


def copy_subset_to_gpu(
    host_full: PositionedCache,
    positions: Sequence[int],
    layer_devices: Sequence[Any],
    *,
    non_blocking: bool = True,
) -> PositionedCache:
    """Gather `positions` from the pinned host archive onto each layer's target GPU."""
    import torch
    from transformers.cache_utils import DynamicCache

    sorted_pos = tuple(sorted(int(p) for p in positions))
    idx_cpu = torch.tensor(sorted_pos, dtype=torch.long, device="cpu")
    gpu_cache = DynamicCache()
    for layer_idx, (layer, dev) in enumerate(zip(host_full.cache.layers, layer_devices)):
        k_sub = layer.keys.index_select(2, idx_cpu).to(device=dev, non_blocking=non_blocking)
        v_sub = layer.values.index_select(2, idx_cpu).to(device=dev, non_blocking=non_blocking)
        gpu_cache.update(k_sub, v_sub, layer_idx)
    return PositionedCache(
        cache=gpu_cache,
        original_positions=sorted_pos,
        original_prefix_length=host_full.original_prefix_length,
    )


def restore_entries(
    host_full: PositionedCache,
    retained_positions: Sequence[int],
    selected_positions: Sequence[int],
    layer_devices: Sequence[Any],
    *,
    max_restore_ratio: float = 0.05,
) -> PositionedCache:
    """Assemble A union K in sorted logical position order (capping |K| <= max_restore_ratio * L)."""
    cap = int(math.floor(host_full.original_prefix_length * max_restore_ratio))
    restored = tuple(sorted(set(int(p) for p in selected_positions))[:cap])
    combined = tuple(sorted(set(int(p) for p in retained_positions) | set(restored)))
    return copy_subset_to_gpu(host_full, combined, layer_devices, non_blocking=True)
