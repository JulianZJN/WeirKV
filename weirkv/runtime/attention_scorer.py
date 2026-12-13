"""No-lock, request-local query capture and omitted-key scoring (§V-A).

Design:
  - Installs one lightweight forward pre-hook per attention layer once at startup.
  - Non-scoring (decoding) threads perform a single thread-local lookup
    (`getattr(tls, "scoring_ctx", None) is None`) and return immediately without
    mutating any model attribute or acquiring a global lock.
  - Selecting threads bind a private `ThreadScoringContext` into `threading.local`,
    project query vectors with RoPE, score omitted keys read in chunks from the host
    archive, and synchronize only their own per-thread CUDA streams.
  - Works on both live PyTorch/Transformers models (Qwen3, Qwen2.5, Llama-like
    attention modules exposing `layer_idx`) and pure-Python CPU test doubles.
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
import math
import threading
import time
from typing import Any, Callable, Iterator, Mapping, Sequence


SUPPORTED_ATTENTION_CLASSES = frozenset(
    {
        "Qwen3Attention",
        "Qwen2Attention",
        "LlamaAttention",
        "MistralAttention",
    }
)


def discover_attention_modules(
    model: Any,
    *,
    allowed_classes: frozenset[str] = SUPPORTED_ATTENTION_CLASSES,
) -> dict[int, Any]:
    """Return {layer_idx: module} for every transformer attention layer in `model`."""
    found: dict[int, Any] = {}
    for module in model.modules():
        layer_idx = getattr(module, "layer_idx", None)
        if layer_idx is None:
            continue
        cls_name = module.__class__.__name__
        if cls_name in allowed_classes or cls_name.endswith("Attention"):
            found[int(layer_idx)] = module
    if not found:
        raise RuntimeError("Model exposes no transformer Attention modules with `layer_idx`.")
    return found


def _rotate_half(x: Any) -> Any:
    half = x.shape[-1] // 2
    return x.new_empty(x.shape).copy_(
        __import__("torch").cat((-x[..., half:], x[..., :half]), dim=-1)
    )


def project_query_states(module: Any, hidden_states: Any, position_embeddings: Any) -> Any:
    """Project hidden states into RoPE-applied query tensor `[batch, num_heads, q_len, head_dim]`."""
    import torch

    bsz, q_len, _ = hidden_states.shape
    head_dim = getattr(module, "head_dim", None)
    if head_dim is None:
        num_heads = int(module.config.num_attention_heads)
        head_dim = hidden_states.shape[-1] // num_heads
    else:
        head_dim = int(head_dim)

    q = module.q_proj(hidden_states).view(bsz, q_len, -1, head_dim)
    q_norm = getattr(module, "q_norm", None)
    if q_norm is not None:
        q = q_norm(q)
    q = q.transpose(1, 2)  # [B, H, Q, D]

    cos, sin = position_embeddings
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    half = q.shape[-1] // 2
    q_rot = torch.cat((-q[..., half:], q[..., :half]), dim=-1)
    return (q * cos) + (q_rot * sin)


@dataclass(frozen=True)
class LayerScoreResult:
    """Per-layer attention scores over omitted prefix positions."""

    row_scores: Any
    offloaded_key_transfer_bytes: int


def score_offloaded_keys(
    query: Any,
    retained_keys: Any,
    host_full_keys: Any,
    offloaded_positions: Sequence[int],
    *,
    scaling: float,
    chunk_positions: int = 1024,
) -> LayerScoreResult:
    """Streaming two-pass exact attention mass over omitted keys (O(chunk) GPU memory).

    Matches the paper's exact GQA scoring algorithm across lock-first, copy-first,
    no-lock, and WeirKV:
      - Pass 1: streams retained GPU keys and omitted host keys in chunks of
        `chunk_positions` to accumulate the exact float32 log-sum-exp normalizer.
      - Pass 2: re-streams omitted host keys in chunks, computes exact normalized
        attention probabilities, and reduces via `amax` over query tokens followed
        by `mean` over batch and attention heads.
    """
    import torch

    if query.ndim != 4 or retained_keys.ndim != 4 or host_full_keys.ndim != 4:
        raise ValueError("query, retained_keys, and host_full_keys must be 4D tensors.")
    batch, num_q_heads, query_tokens, head_dim = query.shape
    _, num_kv_heads, active_tokens, _ = retained_keys.shape
    total_len = int(host_full_keys.shape[2])
    if num_q_heads % num_kv_heads != 0:
        raise ValueError(f"query heads ({num_q_heads}) must be a multiple of KV heads ({num_kv_heads}).")

    offloaded = tuple(sorted(int(p) for p in offloaded_positions))
    kv_groups = num_q_heads // num_kv_heads
    device = query.device
    chunk_sz = max(1, int(chunk_positions))
    q_grouped = query.float().reshape(batch, num_kv_heads, kv_groups, query_tokens, head_dim)

    log_normalizer = torch.full(
        (batch, num_kv_heads, kv_groups, query_tokens),
        float("-inf"),
        dtype=torch.float32,
        device=device,
    )

    def _logits_for(keys: Any) -> Any:
        if keys.device != device:
            keys = keys.to(device=device, non_blocking=True)
        return torch.einsum("bhgtd,bhnd->bhgtn", q_grouped, keys.float()) * float(scaling)

    off_idx_cpu = torch.tensor(offloaded, dtype=torch.long, device="cpu")

    def _offloaded_chunk(start: int, stop: int) -> Any:
        pos = off_idx_cpu[start:stop].to(host_full_keys.device)
        return host_full_keys.index_select(-2, pos)

    with torch.inference_mode():
        # Pass 1: exact streaming log-sum-exp over retained GPU keys + omitted host keys.
        for start in range(0, active_tokens, chunk_sz):
            stop = min(active_tokens, start + chunk_sz)
            chunk_lse = torch.logsumexp(_logits_for(retained_keys[..., start:stop, :]), dim=-1)
            log_normalizer = torch.logaddexp(log_normalizer, chunk_lse)

        for start in range(0, len(offloaded), chunk_sz):
            stop = min(len(offloaded), start + chunk_sz)
            chunk_lse = torch.logsumexp(_logits_for(_offloaded_chunk(start, stop)), dim=-1)
            log_normalizer = torch.logaddexp(log_normalizer, chunk_lse)

        # Pass 2: exact normalized probability mass over omitted keys (max over query tokens, mean over heads).
        scores = torch.zeros(total_len, dtype=torch.float64, device="cpu")
        for start in range(0, len(offloaded), chunk_sz):
            stop = min(len(offloaded), start + chunk_sz)
            probs = torch.exp(_logits_for(_offloaded_chunk(start, stop)) - log_normalizer.unsqueeze(-1))
            values = probs.amax(dim=3).mean(dim=(0, 1, 2))
            scores[off_idx_cpu[start:stop]] = values.detach().to(device="cpu", dtype=torch.float64)

    transfer_bytes = 2 * batch * num_kv_heads * len(offloaded) * head_dim * int(host_full_keys.element_size())
    return LayerScoreResult(
        row_scores=scores,
        offloaded_key_transfer_bytes=transfer_bytes,
    )


@dataclass
class ThreadScoringContext:
    """Private per-request selection state stored exclusively in `threading.local`."""

    active_state: Any
    full_cpu_state: Any
    offloaded_positions: tuple[int, ...]
    chunk_positions: int
    project_query: Callable[[Any, Any, Any], Any] = project_query_states
    score_attention: Callable[..., Any] = score_offloaded_keys
    layer_scores: dict[int, Any] = field(default_factory=dict)
    layer_transfers: dict[int, int] = field(default_factory=dict)

    def on_attention_pre_forward(
        self,
        layer_index: int,
        module: Any,
        args: tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> None:
        if layer_index in self.layer_scores:
            raise RuntimeError(f"Layer {layer_index} captured more than once in request-local pass.")
        hidden = kwargs.get("hidden_states")
        if hidden is None and args:
            hidden = args[0]
        position_embeddings = kwargs.get("position_embeddings")
        if position_embeddings is None and len(args) > 1:
            position_embeddings = args[1]
        if hidden is None or position_embeddings is None:
            raise RuntimeError("Attention pre-hook missing hidden_states or position_embeddings.")
        query = self.project_query(module, hidden, position_embeddings)
        scaling = float(getattr(module, "scaling", 1.0 / math.sqrt(query.shape[-1] if hasattr(query, "shape") else 128)))
        scored = self.score_attention(
            query,
            self.active_state.cache.layers[layer_index].keys,
            self.full_cpu_state.cache.layers[layer_index].keys,
            self.offloaded_positions,
            scaling=scaling,
            chunk_positions=self.chunk_positions,
        )
        self.layer_scores[layer_index] = scored.row_scores
        self.layer_transfers[layer_index] = int(scored.offloaded_key_transfer_bytes)


class PermanentHookRegistry:
    """Installs one read-only set of permanent forward pre-hooks across attention layers.

    After `install()` runs at server startup, `module._forward_pre_hooks` is never modified
    during serving. Decoding threads hit a single fast-path `getattr(tls, 'scoring_ctx', None)`
    check and return immediately.
    """

    def __init__(self, model: Any) -> None:
        self.model = model
        self.attention_modules = discover_attention_modules(model)
        self._tls = threading.local()
        self._handles: list[Any] = []
        self._installed = False
        self._counter_lock = threading.Lock()
        self.noop_hook_calls = 0
        self.active_hook_calls = 0

    @property
    def installed(self) -> bool:
        return self._installed

    @property
    def layer_count(self) -> int:
        return len(self.attention_modules)

    def install(self, *, count_calls: bool = False) -> None:
        if self._installed:
            return
        tls = self._tls
        handles: list[Any] = []
        try:
            for layer_index, module in sorted(self.attention_modules.items()):
                if count_calls:
                    def _make_counted(idx: int):
                        def _hook(mod: Any, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> None:
                            ctx: ThreadScoringContext | None = getattr(tls, "scoring_ctx", None)
                            if ctx is None:
                                with self._counter_lock:
                                    self.noop_hook_calls += 1
                                return None
                            with self._counter_lock:
                                self.active_hook_calls += 1
                            ctx.on_attention_pre_forward(idx, mod, args, kwargs)
                            return None
                        return _hook
                    hook_fn = _make_counted(layer_index)
                else:
                    def _make_fast(idx: int):
                        def _hook(mod: Any, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> None:
                            ctx: ThreadScoringContext | None = getattr(tls, "scoring_ctx", None)
                            if ctx is None:
                                return None
                            ctx.on_attention_pre_forward(idx, mod, args, kwargs)
                            return None
                        return _hook
                    hook_fn = _make_fast(layer_index)
                handles.append(module.register_forward_pre_hook(hook_fn, with_kwargs=True))
        except BaseException:
            for handle in handles:
                handle.remove()
            raise
        self._handles = handles
        self._installed = True

    def uninstall(self) -> None:
        if not self._installed:
            return
        for handle in self._handles:
            handle.remove()
        self._handles = []
        self._installed = False

    @contextmanager
    def bind_scoring_context(self, ctx: ThreadScoringContext) -> Iterator[ThreadScoringContext]:
        if not self._installed:
            raise RuntimeError("PermanentHookRegistry must be installed before binding a scoring context.")
        if getattr(self._tls, "scoring_ctx", None) is not None:
            raise RuntimeError("Nested request-local scoring context on the same thread is forbidden.")
        self._tls.scoring_ctx = ctx
        try:
            yield ctx
        finally:
            self._tls.scoring_ctx = None


def score_query_request_local(
    *,
    registry: PermanentHookRegistry,
    model: Any,
    suffix_ids: Sequence[int],
    active_state: Any,
    full_cpu_state: Any,
    chunk_positions: int = 1024,
    project_query: Callable[[Any, Any, Any], Any] = project_query_states,
    score_attention: Callable[..., Any] = score_offloaded_keys,
    sync_streams: Callable[[], None] | None = None,
    input_device: Any | None = None,
    torch_module: Any | None = None,
) -> dict[str, Any]:
    """Run no-lock selection over omitted host keys using `registry`'s permanent hooks."""
    active_state.validate()
    full_cpu_state.validate()
    full_length = int(full_cpu_state.original_prefix_length)
    active_positions = frozenset(int(p) for p in active_state.original_positions)
    offloaded_positions = tuple(p for p in range(full_length) if p not in active_positions)
    if len(active_positions) + len(offloaded_positions) != full_length:
        raise AssertionError("Active and omitted prefix positions do not partition [0, L).")
    if registry.layer_count != len(full_cpu_state.cache.layers):
        raise RuntimeError("Model attention layer count does not match KV cache layer count.")

    ctx = ThreadScoringContext(
        active_state=active_state,
        full_cpu_state=full_cpu_state,
        offloaded_positions=offloaded_positions,
        chunk_positions=int(chunk_positions),
        project_query=project_query,
        score_attention=score_attention,
    )

    if torch_module is None:
        try:
            import torch as torch_module  # type: ignore[no-redef]
        except ImportError:
            torch_module = None

    first_keys = active_state.cache.layers[0].keys
    use_torch = torch_module is not None and torch_module is not False and hasattr(first_keys, "shape")

    if use_torch:
        dev = input_device if input_device is not None else next(model.parameters()).device
        suffix = torch_module.tensor([list(suffix_ids)], dtype=torch_module.long, device=dev)
        physical_prefix = int(active_state.cache.get_seq_length())
        positions = torch_module.arange(
            full_length, full_length + len(suffix_ids), dtype=torch_module.long, device=dev
        ).unsqueeze(0)
        attention_mask = torch_module.ones(
            (1, physical_prefix + len(suffix_ids)), dtype=torch_module.long, device=dev
        )
        inference_cm = torch_module.inference_mode()
    else:
        suffix = [list(suffix_ids)]
        physical_prefix = int(active_state.cache.get_seq_length())
        positions = [list(range(full_length, full_length + len(suffix_ids)))]
        attention_mask = [[1] * (physical_prefix + len(suffix_ids))]
        inference_cm = ExitStack()

    t0 = time.perf_counter()
    with registry.bind_scoring_context(ctx), inference_cm:
        out = model(
            input_ids=suffix,
            attention_mask=attention_mask,
            position_ids=positions,
            past_key_values=active_state.cache,
            use_cache=True,
            logits_to_keep=1,
            return_dict=True,
        )
        del out
        if sync_streams is not None:
            sync_streams()
        elif use_torch and torch_module.cuda.is_available():
            for dev_idx in range(torch_module.cuda.device_count()):
                torch_module.cuda.current_stream(dev_idx).synchronize()
    elapsed_s = time.perf_counter() - t0

    if set(ctx.layer_scores) != set(registry.attention_modules):
        raise RuntimeError("Request-local selector did not capture every attention layer.")

    layer_values = list(ctx.layer_scores.values())
    if isinstance(layer_values[0], (list, tuple)):
        n_layers = float(len(layer_values))
        aggregate: Any = [
            sum(float(v[pos]) for v in layer_values) / n_layers
            for pos in range(len(layer_values[0]))
        ]
    else:
        aggregate = sum(layer_values) / len(layer_values)

    if offloaded_positions:
        off_vals = [float(aggregate[pos]) for pos in offloaded_positions]
        if any((not math.isfinite(v)) or v < 0.0 for v in off_vals) or max(off_vals) <= 0.0:
            raise RuntimeError("Request-local selector produced invalid scores for omitted positions.")

    return {
        "row_scores": aggregate,
        "offloaded_positions": offloaded_positions,
        "offloaded_key_transfer_bytes": sum(ctx.layer_transfers.values()),
        "scoring_s": elapsed_s,
    }


def select_topk_positions(
    row_scores: Sequence[float],
    offloaded_positions: Sequence[int],
    max_restore_tokens: int,
) -> tuple[int, ...]:
    """Deterministically pick the top-k omitted positions (ties broken by position index)."""
    if max_restore_tokens <= 0 or not offloaded_positions:
        return ()
    ranked = sorted(
        offloaded_positions,
        key=lambda pos: (-float(row_scores[pos]), int(pos)),
    )
    return tuple(sorted(ranked[:max_restore_tokens]))
