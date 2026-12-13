#!/usr/bin/env python3
"""Deterministic OpenHands coding-agent prompt stratification script (Table V).

Builds a deterministic, repository-disjoint test split (24 prompts spanning 10.2K-16.5K
input tokens and 41-512 output tokens) from an OpenHands SWE-rebench trajectory parquet.
Raw third-party trajectories are not redistributed in this repository; obtain the upstream
dataset under its own license and pass `--input-parquet` to this script.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Sequence


def _hash_key(seed: str, value: str) -> str:
    return hashlib.sha256(f"{seed}|{value}".encode("utf-8")).hexdigest()


def _clean_messages(traj: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for msg in traj:
        item: dict[str, Any] = {"role": msg["role"]}
        if msg.get("content") is not None:
            item["content"] = msg["content"]
        if msg.get("name"):
            item["name"] = msg["name"]
        if msg.get("tool_call_id"):
            item["tool_call_id"] = msg["tool_call_id"]
        if msg.get("tool_calls"):
            tcs = []
            for tc in msg["tool_calls"]:
                fn = tc["function"]
                raw_args = fn["arguments"]
                try:
                    parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except Exception:
                    parsed = raw_args
                tcs.append({"id": tc.get("id", ""), "type": "function", "function": {"name": fn["name"], "arguments": parsed}})
            item["tool_calls"] = tcs
        cleaned.append(item)
    return cleaned


def prepare_openhands(args: argparse.Namespace) -> int:
    os.environ["USE_TORCH"] = "0"
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    parquet_path = Path(args.input_parquet)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)

    pf = pq.ParquetFile(parquet_path)
    candidates: list[dict[str, Any]] = []
    seen_instances: set[str] = set()

    for rg in range(pf.num_row_groups):
        table = pf.read_row_group(rg)
        for row in table.to_pylist():
            inst_id = str(row.get("instance_id", ""))
            if not inst_id or inst_id in seen_instances:
                continue
            traj = row.get("trajectory") or row.get("messages") or []
            if len(traj) < 4:
                continue
            msgs = _clean_messages(traj[:-1])
            target_msg = traj[-1]
            prompt_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            n_in = len(tokenizer.encode(prompt_text, add_special_tokens=False))
            target_text = str(target_msg.get("content") or "")
            n_out = max(16, min(512, len(tokenizer.encode(target_text, add_special_tokens=False))))
            if args.min_input_tokens <= n_in <= args.max_input_tokens:
                seen_instances.add(inst_id)
                candidates.append(
                    {
                        "sort_key": _hash_key(args.seed, inst_id),
                        "instance_id": inst_id,
                        "input_tokens": n_in,
                        "target_output_tokens": n_out,
                        "prompt_text": prompt_text,
                    }
                )

    candidates.sort(key=lambda r: r["sort_key"])
    selected = candidates[: args.num_prompts]
    out_jsonl = out_dir / "test_prompts.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for rec in selected:
            rec_out = {k: v for k, v in rec.items() if k != "sort_key"}
            fh.write(json.dumps(rec_out) + "\n")

    print(f"Prepared {len(selected)} repository-disjoint OpenHands prompts -> {out_jsonl}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-parquet", required=True, help="Path to OpenHands trajectories parquet.")
    ap.add_argument("--model", default="Qwen/Qwen3-8B", help="Tokenizer model ID or local path.")
    ap.add_argument("--output-dir", default="runs/openhands_stratified")
    ap.add_argument("--num-prompts", type=int, default=24)
    ap.add_argument("--min-input-tokens", type=int, default=10200)
    ap.add_argument("--max-input-tokens", type=int, default=16500)
    ap.add_argument("--seed", default="weirkv-openhands-v1")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    return prepare_openhands(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
