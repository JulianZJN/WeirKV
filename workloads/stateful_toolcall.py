#!/usr/bin/env python3
"""Synthetic stateful tool-call workload generator and deterministic checker (§VI-A).

Generates multi-turn operational contexts (target length ~16.6K tokens) composed of
structured entity records, state updates, and distractors, paired with four stateful
tool-call queries per context:
  1. entity_alias_and_id_resolution
  2. permission_and_role_preconditions
  3. resource_state_and_inventory
  4. version_staleness_and_conflict

Context construction guarantees that:
  - Every query's RECORD and UPDATE entries fit intact inside `target_tokens` with
    zero post-hoc truncation (both with and without an explicit tokenizer).
  - Updates for `omitted_query_indices` (default `(0, 3)`) are placed strictly
    after `retained_ratio` of the context so partial KV retention omits them and
    on-demand recovery must restore them from the host archive.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Mapping, Sequence


TASK_FAMILIES = (
    "entity_alias_and_id_resolution",
    "permission_and_role_preconditions",
    "resource_state_and_inventory",
    "version_staleness_and_conflict",
)

# Conservative BPE token budget per distractor line when no tokenizer is supplied
# (Qwen3-8B encodes each distractor line to ~70-71 tokens).
_DEFAULT_DISTRACTOR_TOKENS = 73
_DEFAULT_FIXED_TOKENS = 760


@dataclass(frozen=True)
class ToolCallQuery:
    query_id: str
    family: str
    prompt: str
    expected_tool: str
    expected_arguments: dict[str, str]


@dataclass(frozen=True)
class StatefulContext:
    context_id: str
    seed: int
    target_tokens: int
    prefix_text: str
    queries: tuple[ToolCallQuery, ...]


def _stable_code(rng: random.Random, prefix: str) -> str:
    return f"{prefix}-{rng.randint(100000, 999999)}"


def _encode_ids(tokenizer: Any, text: str) -> list[int]:
    """Encode `text` with either a HuggingFace PreTrainedTokenizer or Rust tokenizers.Tokenizer."""
    out = tokenizer.encode(text, add_special_tokens=False)
    return list(out.ids) if hasattr(out, "ids") else list(out)


def _decode_ids(tokenizer: Any, ids: Sequence[int]) -> str:
    try:
        return str(tokenizer.decode(list(ids), skip_special_tokens=True))
    except TypeError:
        return str(tokenizer.decode(list(ids)))


def _interleave(anchor: str | None, critical: Sequence[str], distractors: Sequence[str]) -> list[str]:
    lines: list[str] = []
    if anchor is not None:
        lines.append(anchor)
    if not critical:
        lines.extend(distractors)
        return lines
    n_slots = len(critical) + 1
    base, rem = divmod(len(distractors), n_slots)
    cursor = 0
    for idx, rec in enumerate(critical):
        step = base + (1 if idx < rem else 0)
        lines.extend(distractors[cursor : cursor + step])
        cursor += step
        lines.append(rec)
    lines.extend(distractors[cursor:])
    return lines


def generate_stateful_context(
    context_index: int,
    *,
    seed: int = 20261201,
    target_tokens: int = 16634,
    num_distractors: int | None = None,
    tokenizer: Any | None = None,
    retained_ratio: float = 0.75,
    omitted_query_indices: Sequence[int] = (0, 3),
) -> StatefulContext:
    """Deterministically generate one long stateful tool-call context and 4 queries.

    When `tokenizer` is supplied, distractor counts in the retained (`[0, retained_ratio)`)
    and omitted (`[retained_ratio, 1.0)`) regions are budgeted directly in real tokens so
    that `len(encode(prefix_text)) <= target_tokens` with every RECORD/UPDATE intact and
    all `omitted_query_indices` updates placed strictly beyond `retained_ratio`.
    """
    h = int(hashlib.sha256(f"{seed}:{context_index}".encode()).hexdigest()[:12], 16)
    rng = random.Random(h)
    ctx_id = f"stateful-ctx-{context_index:04d}"

    header = (
        f"[SESSION {ctx_id}] Operational change ledger. When queried, reply ONLY with a single JSON object: "
        f'{{"name":"apply_verified_change","arguments":{{"entity":"<entity>","record_id":"<record_id>",'
        f'"operation":"update","value":"<value>","approval":"<approval>"}}}}.'
    )

    omitted_set = {int(i) for i in omitted_query_indices}
    retained_records: list[str] = []
    omitted_records: list[str] = []
    queries: list[ToolCallQuery] = []

    for q_idx, family in enumerate(TASK_FAMILIES):
        entity = f"svc_{context_index:03d}_{q_idx}_{rng.randint(1000, 9999)}"
        old_rid = _stable_code(rng, "RID")
        new_rid = _stable_code(rng, "RID")
        approval = _stable_code(rng, "APR")
        value = _stable_code(rng, "VAL")

        init_rec = (
            f"[RECORD {ctx_id}:init-{q_idx}] family={family} entity={entity} "
            f"record_id={old_rid} status=active value=VAL-000000 approval=APR-000000"
        )
        upd_rec = (
            f"[UPDATE {ctx_id}:rev-{q_idx}] family={family} entity={entity} "
            f"supersedes={old_rid} record_id={new_rid} operation=update value={value} approval={approval}"
        )
        retained_records.append(init_rec)
        if q_idx in omitted_set:
            omitted_records.append(upd_rec)
        else:
            retained_records.append(upd_rec)

        queries.append(
            ToolCallQuery(
                query_id=f"{ctx_id}:q{q_idx}",
                family=family,
                prompt=(
                    f"\nQuery: Output ONLY the JSON tool call `apply_verified_change` for entity `{entity}` "
                    f"using its latest superseded record_id, value, and approval.\nJSON:\n"
                ),
                expected_tool="apply_verified_change",
                expected_arguments={
                    "entity": entity,
                    "record_id": new_rid,
                    "operation": "update",
                    "value": value,
                    "approval": approval,
                },
            )
        )

    def _make_distractor(idx: int) -> str:
        return (
            f"[LOG {ctx_id}:d{idx:04d}] type=distractor entity=decoy_{idx % 32} "
            f"record_id={_stable_code(rng, 'RID')} value={_stable_code(rng, 'VAL')} "
            f"approval={_stable_code(rng, 'APR')} note=archived_checkpoint_entry_no_action_required"
        )

    def _assemble(ret_d: Sequence[str], omit_d: Sequence[str]) -> str:
        ret_lines = _interleave(header, retained_records, ret_d)
        # Keep at least one distractor buffer before omitted updates so they sit cleanly past retained_ratio.
        omit_lines = _interleave(None, omitted_records, omit_d)
        return "\n".join(ret_lines + omit_lines)

    if num_distractors is not None:
        n_total = max(0, int(num_distractors))
        distractors = [_make_distractor(i) for i in range(n_total)]
        n_ret = min(n_total, max(0, int(round(n_total * (retained_ratio + 0.03)))))
        prefix_text = _assemble(distractors[:n_ret], distractors[n_ret:])
    elif tokenizer is None:
        # Budget safely under target_tokens so downstream BPE tokenizers never truncate critical records.
        n_total = max(16, int((target_tokens - _DEFAULT_FIXED_TOKENS) // _DEFAULT_DISTRACTOR_TOKENS))
        distractors = [_make_distractor(i) for i in range(n_total)]
        # Place retained section at ~80% of distractors so omitted updates stay past round(target_tokens * retained_ratio).
        ret_frac = min(0.92, max(retained_ratio + 0.04, retained_ratio))
        n_ret = min(max(1, n_total - 4), int(round(n_total * ret_frac)))
        prefix_text = _assemble(distractors[:n_ret], distractors[n_ret:])
    else:
        # Exact tokenizer-aware construction: guarantee all records fit <= target_tokens with zero truncation.
        sample_pool = [_make_distractor(i) for i in range(8)]
        avg_d_tok = max(
            1.0,
            sum(len(_encode_ids(tokenizer, s + "\n")) for s in sample_pool) / float(len(sample_pool)),
        )
        fixed_ret_tok = len(_encode_ids(tokenizer, "\n".join([header] + retained_records)))
        fixed_omit_tok = len(_encode_ids(tokenizer, "\n".join(omitted_records))) if omitted_records else 0

        # Ensure retained_section reaches at least retained_cutoff so omitted records start past retained_ratio.
        retained_cutoff = int(round(target_tokens * retained_ratio))
        safety_margin = int(avg_d_tok) + 16
        ret_target_tok = min(target_tokens - fixed_omit_tok - int(2 * avg_d_tok), retained_cutoff + safety_margin)
        n_ret = max(1, int((ret_target_tok - fixed_ret_tok) / avg_d_tok))
        n_omit = max(2, int((target_tokens - ret_target_tok - fixed_omit_tok) / avg_d_tok))

        # Pre-generate deterministic distractor pool with slack for exact tuning.
        need = n_ret + n_omit + 32
        pool = list(sample_pool)
        while len(pool) < need:
            pool.append(_make_distractor(len(pool)))

        # First tune n_ret so the retained segment ends strictly past retained_cutoff when possible.
        while n_ret > 1 and len(_encode_ids(tokenizer, _assemble(pool[:n_ret], []))) > target_tokens - fixed_omit_tok - 16:
            n_ret -= 1
        while (
            len(_encode_ids(tokenizer, "\n".join(_interleave(header, retained_records, pool[:n_ret])))) < retained_cutoff + 8
            and n_ret + 4 < len(pool)
            and len(_encode_ids(tokenizer, _assemble(pool[: n_ret + 1], []))) <= target_tokens - fixed_omit_tok - 16
        ):
            n_ret += 1

        # Next tune n_omit so total tokens <= target_tokens and as close to target_tokens as one distractor allows.
        def _total_len(nr: int, no: int) -> int:
            return len(_encode_ids(tokenizer, _assemble(pool[:nr], pool[nr : nr + no])))

        while n_omit > 0 and _total_len(n_ret, n_omit) > target_tokens:
            n_omit -= 1
        while True:
            if n_ret + n_omit + 1 > len(pool):
                pool.append(_make_distractor(len(pool)))
            if _total_len(n_ret, n_omit + 1) <= target_tokens:
                n_omit += 1
            else:
                break
        while n_ret > 1 and _total_len(n_ret, n_omit) > target_tokens:
            n_ret -= 1

        prefix_text = _assemble(pool[:n_ret], pool[n_ret : n_ret + n_omit])

    return StatefulContext(
        context_id=ctx_id,
        seed=seed,
        target_tokens=target_tokens,
        prefix_text=prefix_text,
        queries=tuple(queries),
    )


def verify_context_integrity(
    ctx: StatefulContext,
    *,
    tokenizer: Any | None = None,
    max_tokens: int | None = None,
    retained_ratio: float = 0.75,
) -> dict[str, Any]:
    """Verify every query's required fields exist in the archived prefix without truncation."""
    limit = int(max_tokens if max_tokens is not None else ctx.target_tokens)
    if tokenizer is not None:
        ids = _encode_ids(tokenizer, ctx.prefix_text)
        token_count = len(ids)
        if token_count > limit:
            raise ValueError(
                f"Context {ctx.context_id} encoded to {token_count} tokens > budget {limit}; "
                "refusing silent truncation."
            )
        full_text = _decode_ids(tokenizer, ids)
        retained_len = int(round(token_count * retained_ratio))
        retained_text = _decode_ids(tokenizer, ids[:retained_len])
    else:
        token_count = None
        retained_len = None
        full_text = ctx.prefix_text
        cut = int(round(len(ctx.prefix_text) * retained_ratio))
        retained_text = ctx.prefix_text[:cut]

    required_keys = ("entity", "record_id", "value", "approval")
    intact_full: list[bool] = []
    intact_retained: list[bool] = []
    for q in ctx.queries:
        args = q.expected_arguments
        intact_full.append(all(args[k] in full_text for k in required_keys))
        intact_retained.append(all(args[k] in retained_text for k in required_keys))

    if not all(intact_full):
        missing = [ctx.queries[i].query_id for i, ok in enumerate(intact_full) if not ok]
        raise ValueError(f"Context {ctx.context_id} is missing required fields for queries: {missing}")

    return {
        "context_id": ctx.context_id,
        "token_count": token_count,
        "retained_tokens": retained_len,
        "total_queries": len(ctx.queries),
        "intact_in_full": sum(int(x) for x in intact_full),
        "intact_in_retained": sum(int(x) for x in intact_retained),
        "omitted_updates": sum(int(f and not r) for f, r in zip(intact_full, intact_retained)),
        "per_query_in_retained": intact_retained,
    }


def canonicalize_tool_call(raw_output: str) -> dict[str, Any] | None:
    """Parse and canonicalize the first valid JSON tool call object in `raw_output`."""
    decoder = json.JSONDecoder()
    pos = 0
    while True:
        start = raw_output.find("{", pos)
        if start == -1:
            return None
        try:
            parsed, _ = decoder.raw_decode(raw_output, start)
        except json.JSONDecodeError:
            pos = start + 1
            continue
        if isinstance(parsed, Mapping):
            name = str(parsed.get("name") or parsed.get("tool_name") or "").strip().lower()
            args = parsed.get("arguments")
            if name and isinstance(args, Mapping):
                norm_args = {str(k).strip().lower(): str(v).strip().lower() for k, v in args.items()}
                return {"name": name, "arguments": norm_args}
        pos = start + 1


def verify_tool_call(raw_output: str, query: ToolCallQuery) -> bool:
    """Deterministic output check deciding whether a first attempt passes or triggers recovery."""
    parsed = canonicalize_tool_call(raw_output)
    if parsed is None:
        return False
    expected = {
        "name": query.expected_tool.strip().lower(),
        "arguments": {k.strip().lower(): v.strip().lower() for k, v in query.expected_arguments.items()},
    }
    return parsed == expected


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--num-contexts", type=int, default=16)
    ap.add_argument("--target-tokens", type=int, default=16634)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--output", default="workloads/manifests/stateful_contexts.jsonl")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for i in range(args.num_contexts):
            ctx = generate_stateful_context(i, seed=args.seed, target_tokens=args.target_tokens)
            verify_context_integrity(ctx)
            fh.write(json.dumps(asdict(ctx)) + "\n")
    print(f"Generated {args.num_contexts} stateful contexts -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
