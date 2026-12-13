"""Pure-CPU tests for no-lock permanent hooks, thread-local isolation, and stateful workloads."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import time
import unittest

from weirkv.runtime.attention_scorer import (
    LayerScoreResult,
    PermanentHookRegistry,
    score_query_request_local,
    select_topk_positions,
)
from weirkv.runtime.cache_archive import PositionedCache, build_retention_plan
from workloads.stateful_toolcall import (
    generate_stateful_context,
    verify_context_integrity,
    verify_tool_call,
)


class _FakeHandle:
    def __init__(self, hooks_list: list, fn) -> None:
        self._hooks_list = hooks_list
        self._fn = fn

    def remove(self) -> None:
        if self._fn in self._hooks_list:
            self._hooks_list.remove(self._fn)


class _FakeQwen3Attention:
    def __init__(self, layer_idx: int) -> None:
        self.layer_idx = layer_idx
        self.scaling = 0.125
        self._forward_pre_hooks: list = []

    def register_forward_pre_hook(self, fn, with_kwargs: bool = False) -> _FakeHandle:
        self._forward_pre_hooks.append(fn)
        return _FakeHandle(self._forward_pre_hooks, fn)

    def forward(self, hidden_states, position_embeddings) -> None:
        # Snapshot hook list to emulate PyTorch module dispatch
        for fn in list(self._forward_pre_hooks):
            fn(self, (), {"hidden_states": hidden_states, "position_embeddings": position_embeddings})


_FakeQwen3Attention.__name__ = "Qwen3Attention"


class _FakeModel:
    def __init__(self, n_layers: int = 4) -> None:
        self.layers = [_FakeQwen3Attention(i) for i in range(n_layers)]

    def modules(self):
        return list(self.layers)

    def __call__(self, *, input_ids, attention_mask, position_ids, past_key_values, **kwargs):
        for layer in self.layers:
            layer.forward(hidden_states=input_ids, position_embeddings=position_ids)
        return {"ok": True}


@dataclass
class _FakeLayerKV:
    keys: list[float]


class _FakeCache:
    def __init__(self, n_layers: int, seq_len: int, seed_offset: float) -> None:
        self.layers = [
            _FakeLayerKV(keys=[seed_offset + 0.01 * (l + 1) * (p + 1) for p in range(seq_len)])
            for l in range(n_layers)
        ]
        self._seq_len = seq_len

    def get_seq_length(self) -> int:
        return self._seq_len


class TestRequestLocalAndWorkloads(unittest.TestCase):
    def test_permanent_hooks_isolated_under_concurrent_decoders(self) -> None:
        model = _FakeModel(n_layers=4)
        registry = PermanentHookRegistry(model)
        registry.install(count_calls=True)
        hook_ids_before = [[id(h) for h in l._forward_pre_hooks] for l in model.layers]

        def fake_project(mod, hidden, pos_emb):
            return float(hidden[0][0]) + 0.1 * mod.layer_idx

        def fake_score(query, ret_k, full_k, off_pos, *, scaling, chunk_positions):
            # Deterministic score per position depending strictly on caller's query & cache
            scores = [0.0] * len(full_k)
            for p in off_pos:
                scores[p] = query * (p + 1) * scaling + full_k[p]
            return LayerScoreResult(row_scores=scores, offloaded_key_transfer_bytes=len(off_pos) * 4)

        def run_selector(req_val: int) -> tuple[int, ...]:
            full_cache = PositionedCache(_FakeCache(4, 20, seed_offset=float(req_val)), tuple(range(20)), 20)
            retained_pos = tuple(range(0, 20, 2))
            active_cache = PositionedCache(_FakeCache(4, len(retained_pos), seed_offset=0.5), retained_pos, 20)
            res = score_query_request_local(
                registry=registry,
                model=model,
                suffix_ids=[req_val, req_val + 1],
                active_state=active_cache,
                full_cpu_state=full_cache,
                chunk_positions=4,
                project_query=fake_project,
                score_attention=fake_score,
                torch_module=False,
            )
            return select_topk_positions(res["row_scores"], res["offloaded_positions"], max_restore_tokens=3)

        def run_decoder() -> None:
            for _ in range(15):
                model(input_ids=[[999]], attention_mask=[[1]], position_ids=[[20]], past_key_values=None)
                time.sleep(0.001)

        ref_a = run_selector(5)
        ref_b = run_selector(11)

        with ThreadPoolExecutor(max_workers=6) as ex:
            dec_futs = [ex.submit(run_decoder) for _ in range(3)]
            sel_a = [ex.submit(run_selector, 5) for _ in range(4)]
            sel_b = [ex.submit(run_selector, 11) for _ in range(4)]
            for f in dec_futs:
                f.result()
            for f in sel_a:
                self.assertEqual(f.result(), ref_a)
            for f in sel_b:
                self.assertEqual(f.result(), ref_b)

        hook_ids_after = [[id(h) for h in l._forward_pre_hooks] for l in model.layers]
        self.assertEqual(hook_ids_before, hook_ids_after)
        self.assertGreater(registry.noop_hook_calls, 0)
        self.assertGreater(registry.active_hook_calls, 0)
        registry.uninstall()

    def test_retention_plan_and_stateful_verifier(self) -> None:
        scores = [float(i % 7) for i in range(40)]
        plan = build_retention_plan(scores, retained_ratio=0.75, protected_positions=[0, 1, 39])
        self.assertEqual(len(plan.retained_positions), 30)
        self.assertEqual(len(plan.omitted_positions), 10)
        for p in (0, 1, 39):
            self.assertIn(p, plan.retained_positions)

        ctx = generate_stateful_context(0, seed=42, num_distractors=40)
        self.assertEqual(len(ctx.queries), 4)
        q0 = ctx.queries[0]
        good = json.dumps({"name": q0.expected_tool, "arguments": q0.expected_arguments})
        bad = json.dumps({"name": q0.expected_tool, "arguments": {**q0.expected_arguments, "record_id": "RID-000000"}})
        self.assertTrue(verify_tool_call(f"<tool_call>\n{good}\n</tool_call>", q0))
        self.assertTrue(verify_tool_call(f"{good}\nTrailing note {{not_json}}", q0))
        self.assertFalse(verify_tool_call(bad, q0))

    def test_stateful_context_integrity_and_omitted_updates(self) -> None:
        class _WordTok:
            """Deterministic reversible mock tokenizer (1 token per whitespace-separated piece)."""

            def __init__(self) -> None:
                self._vocab: dict[str, int] = {}
                self._rev: list[str] = []

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                ids: list[int] = []
                for piece in text.split(" "):
                    if piece not in self._vocab:
                        self._vocab[piece] = len(self._rev)
                        self._rev.append(piece)
                    ids.append(self._vocab[piece])
                return ids

            def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
                return " ".join(self._rev[i] for i in ids)

        tok = _WordTok()
        ctx = generate_stateful_context(0, seed=20261212, target_tokens=800, tokenizer=tok, retained_ratio=0.75)
        rep = verify_context_integrity(ctx, tokenizer=tok, max_tokens=800, retained_ratio=0.75)
        self.assertLessEqual(rep["token_count"], 800)
        self.assertEqual(rep["intact_in_full"], 4)
        self.assertGreaterEqual(rep["omitted_updates"], 1)
        self.assertLess(rep["intact_in_retained"], 4)


if __name__ == "__main__":
    unittest.main()
